import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.cli import app
from cellscreen.schemas import PerturbationSpec, RunManifest, ScreenResultRecord
from cellscreen.store import RunStore

runner = CliRunner()


def make_run(
    path: Path, *, dataset: str = "tahoe", line: str = "A549", drug: str = "Vorinostat",
    line_id: str = "CVCL_0023",
) -> RunStore:
    spec = PerturbationSpec(
        label=drug, modality="small_molecule", drug_name=drug,
        smiles="CCCC", concentration="0.1 uM", metadata={"exposure_hours": 24},
    )
    store = RunStore(path)
    store.init(RunManifest(schema_version="1.0", run_id="example", dataset=dataset, asset_repo_id="mock/test",
                           perturbations=[spec]))
    control = np.array([2, 2, 2], np.float32)
    prediction = np.array([3, 1, 2], np.float32)
    rel = store.save_vectors(spec.item_id, ["A", "B", "C"], control, control,
                             prediction, prediction - control)
    store.append_result(ScreenResultRecord(
        item_id=spec.item_id, label=spec.label, modality="small_molecule", status="ok",
        dataset=dataset, cell_idx=0, cell_line=line, cell_line_id=line_id,
        expression_scale="ln_cp1543" if dataset == "tahoe" else "ln_cp1063", vector_file=rel,
    ))
    return store


def test_compare_alias_units_exposure_and_scale(tmp_path: Path) -> None:
    store = make_run(tmp_path / "run")
    source = tmp_path / "source.json"
    profile = {
        "id": "exact", "compound": "SAHA", "cell_line": "A549", "dose": 100,
        "dose_unit": "nM", "exposure_hours": 24, "replicates": 2,
        "genes": ["C", "B", "A", "UNMEASURED"], "delta": [0, -1, 1, 42],
    }
    source.write_text(json.dumps({
        "profiles": [
            profile,
            {**profile, "id": "nearby", "dose": 50},
            {**profile, "id": "time", "exposure_hours": None},
            {**profile, "id": "wrong-line", "cell_line": "MCF7"},
        ],
    }))
    pack = tmp_path / "sciplex.json"
    imported = runner.invoke(app, [
        "evidence", "import", str(source), "--source", "sciplex", "--release", "GSE139944",
        "--output", str(pack),
    ])
    assert imported.exit_code == 0, imported.output
    result = runner.invoke(app, ["evidence", "compare", str(store.run_dir), "--evidence", str(pack)])
    assert result.exit_code == 0, result.output
    payload = json.loads((store.run_dir / "measured_evidence.json").read_text())
    rows = {row["profile_id"]: row for row in payload["items"][0]["matches"]}
    assert set(rows) == {"exact", "nearby", "time"}
    assert rows["exact"]["match"] == "exact_condition"
    assert rows["exact"]["shared_genes"] == 3
    assert rows["exact"]["metrics"]["cellgemma"]["direction_agreement"] == 1.0
    assert rows["exact"]["metrics"]["cellgemma"]["rmse"] is None
    assert rows["exact"]["training_overlap"] == "unknown"
    assert rows["nearby"]["match"] == "nearby_dose"
    assert rows["nearby"]["metrics"] is None
    assert rows["time"]["match"] == "unknown_exposure"
    assert "Measured evidence" in store.report_path.read_text()


def test_eval_h5ad_pairs_measurements_with_their_own_controls(tmp_path: Path) -> None:
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    store = make_run(tmp_path / "run")
    record_rows = pd.DataFrame(
        {
            "drug": ["DMSO", "SAHA", "DMSO", "SAHA"],
            "line": ["A549"] * 4, "dose": [0, 100, 0, 100],
            "hours": [24] * 4, "batch": ["a", "a", "b", "b"],
        },
        index=["c1", "p1", "c2", "p2"],
    )
    # A increases by +1 and B decreases by -1 relative to each paired control.
    adata = ad.AnnData(
        X=np.array([[2, 2, 2], [3, 1, 2], [3, 3, 2], [4, 2, 2]], np.float32),
        obs=record_rows, var=pd.DataFrame(index=["A", "B", "C"]),
    )
    source = tmp_path / "measured.h5ad"
    adata.write_h5ad(source)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({
        "dataset": "tahoe", "matrix": "X", "input_scale": "ln_cp1543",
        "columns": {"treatment": "drug", "cell_line": "line", "dose": "dose",
                    "exposure_hours": "hours", "replicate": "batch"},
        "dose_unit": "nM", "vehicle": "DMSO",
    }))
    result = runner.invoke(app, [
        "eval", str(store.run_dir), "--measured-h5ad", str(source), "--mapping", str(mapping),
        "--json",
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    match = payload["items"][0]["matches"][0]
    assert match["replicates"] == 2
    assert match["metrics"]["cellgemma"]["rmse"] == 0
    assert match["metrics"]["identity"]["rmse"] > 0


def test_import_public_tahoe_parquet(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    source = tmp_path / "CVCL_0023.parquet"
    pq.write_table(pa.table({
        "target": ["[('Panobinostat', 0.05, 'uM')]", "[('Other', 0.05, 'uM')]"],
        "feature": ["MYC", "A"],
        "log2_fold_change": [1.0, -0.4],
    }), source)
    pack = tmp_path / "tahoe.json"
    result = runner.invoke(app, [
        "evidence", "import", str(source), "--source", "tahoe", "--release", "pinned-revision",
        "--cell-line", "A549", "--compound", "Panobinostat", "--output", str(pack),
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads(pack.read_bytes())
    assert payload["expression_scale"] == "log2_fold_change_cp10k"
    assert len(payload["profiles"]) == 1
    assert payload["profiles"][0]["delta"] == [1.0]
    assert payload["profiles"][0]["replicates"] is None


def test_lab_ridge_rejects_compound_alias_in_training(tmp_path: Path) -> None:
    from cellscreen.evidence import load_ridge_training

    train = tmp_path / "ridge.json"
    train.write_text(json.dumps({
        "expression_scale": "ln_cp1543", "genes": ["A"],
        "units": [{"unit_id": "test-leak", "compound_id": "SAHA", "dataset": "tahoe",
                   "ctrl_expr": [2], "measured_expr": [3]}],
    }))
    with pytest.raises(ValueError, match="overlap"):
        load_ridge_training(
            train, dataset="tahoe", scale="ln_cp1543", evaluated_compounds={"vorinostat"},
        )



@pytest.mark.parametrize(("dataset", "line", "line_id", "drug"), [
    ("tahoe", "HT-29", "CVCL_0320", "Panobinostat"),
    ("tahoe", "SK-MEL-2", "CVCL_0069", "Trametinib"),
    ("sciplex", "MCF7", "CVCL_0031", "Dasatinib"),
    ("sciplex", "K562", "CVCL_0004", "Bosutinib"),
])
def test_exact_reference_comparisons_by_cell_line(
    tmp_path: Path, dataset: str, line: str, line_id: str, drug: str,
) -> None:
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence

    store = make_run(tmp_path / "run", dataset=dataset, line=line, line_id=line_id, drug=drug)
    scale = "ln_cp1543" if dataset == "tahoe" else "ln_cp1063"
    pack = EvidencePack(
        source=dataset, release="offline fixture", input_sha256="0" * 64, expression_scale=scale,
        profiles=[
            MeasuredProfile(
                id="right", compound=drug, cell_line=line_id, dose=0.1, dose_unit="µM",
                exposure_hours=24, genes=["B", "A", "C"], delta=[-1, 1, None], replicates=2,
            ),
            MeasuredProfile(
                id="wrong", compound=drug, cell_line="A549", dose=0.1, dose_unit="µM",
                exposure_hours=24, genes=["B", "A"], delta=[1, -1], replicates=2,
            ),
        ],
    )
    matches = compare_evidence(store, [pack])["items"][0]["matches"]
    assert [match["profile_id"] for match in matches] == ["right"]
    assert matches[0]["shared_genes"] == 2
    assert matches[0]["metrics"]["cellgemma"]["rmse"] == 0
    assert matches[0]["metrics"]["identity"]["rmse"] == 1

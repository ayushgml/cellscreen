import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.cli import app
from cellscreen.evidence import validate_evidence_destination
from cellscreen.schemas import PerturbationSpec, RunManifest, ScreenResultRecord
from cellscreen.store import RunStore

runner = CliRunner()


def test_evidence_output_rejects_filesystem_aliases(tmp_path: Path) -> None:
    store = make_run(tmp_path / "run")
    input_path = tmp_path / "data.json"
    input_path.write_text("{}")
    alias = tmp_path / "data-copy.json"
    alias.hardlink_to(input_path)
    with pytest.raises(ValueError, match="protected input"):
        validate_evidence_destination(alias, inputs=(input_path,))
    manifest_alias = store.run_dir / "MANIFEST.JSON"
    if manifest_alias.exists() and manifest_alias.samefile(store.manifest_path):
        with pytest.raises(ValueError, match="protected run file"):
            validate_evidence_destination(manifest_alias)
        with pytest.raises(ValueError, match="protected run file"):
            validate_evidence_destination(store.run_dir / "VECTORS" / "replacement.npz")
        with pytest.raises(ValueError, match="protected run file"):
            validate_evidence_destination(store.run_dir / "REPORT.HTML")


def make_run(
    path: Path, *, dataset: str = "tahoe", line: str = "A549", drug: str = "Vorinostat",
    line_id: str = "CVCL_0023", metadata: dict | None = None,
) -> RunStore:
    spec = PerturbationSpec(
        label=drug, modality="small_molecule", drug_name=drug,
        smiles="CCCC", concentration="0.1 uM", metadata=metadata or {"exposure_hours": 24},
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
    manifest_before = store.manifest_path.read_bytes()
    result = runner.invoke(app, [
        "eval", str(store.run_dir), "--measured-h5ad", str(source), "--mapping", str(mapping),
        "--output", str(store.manifest_path),
    ])
    assert result.exit_code != 0
    assert "protected" in result.output
    assert store.manifest_path.read_bytes() == manifest_before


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



def test_evidence_never_compares_conflicting_prompted_and_typed_doses(tmp_path: Path) -> None:
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence

    store = make_run(tmp_path / "run", metadata={
        "exposure_hours": 24, "dose_value": 1, "dose_unit": "uM",
    })
    pack = EvidencePack(
        source="tahoe", release="fixture", input_sha256="0" * 64, expression_scale="ln_cp1543",
        profiles=[MeasuredProfile(
            id="different-dose", compound="Vorinostat", cell_line="A549", dose=1, dose_unit="uM",
            exposure_hours=24, genes=["A", "B"], delta=[1, -1],
        )],
    )
    item = compare_evidence(store, [pack])["items"][0]
    assert item["status"] == "invalid_condition"
    assert "Dose metadata conflict" in item["error"]
    assert item["matches"] == []


def test_evidence_sidecar_does_not_follow_symlinks(tmp_path: Path) -> None:
    from cellscreen.evidence import write_evidence_json

    outside = tmp_path / "unrelated.json"
    outside.write_text('{"preserve": true}')
    link = tmp_path / "copy.json"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        write_evidence_json(link, {"preserve": False})
    assert outside.read_text() == '{"preserve": true}'


def test_explicit_cellosaurus_ids_cannot_disagree() -> None:
    from cellscreen.evidence import MeasuredProfile

    with pytest.raises(ValueError, match="disagrees"):
        MeasuredProfile(
            id="wrong", compound="Vorinostat", cell_line="CVCL_0023", cell_line_id="CVCL_0031",
            dose=100, dose_unit="nM", genes=["A"], delta=[1],
        )


def test_unknown_scale_and_unbound_model_split_are_descriptive(tmp_path: Path) -> None:
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence

    store = make_run(tmp_path / "legacy")
    last = store.load_results_raw()[-1]
    store.append_result(last.model_copy(update={"expression_scale": "unknown", "server_backend": "mock"}))
    pack = EvidencePack(
        source="tahoe", release="fixture", input_sha256="0" * 64, expression_scale="unknown",
        profiles=[MeasuredProfile(
            id="declared", compound="SAHA", cell_line="A549", dose=0.1, dose_unit="uM",
            exposure_hours=24, genes=["A", "B"], delta=[1, -1],
            training_overlap="held_out", training_reference="example split",
        )],
    )
    match = compare_evidence(store, [pack])["items"][0]["matches"][0]
    assert match["metrics"]["cellgemma"]["rmse"] is None
    assert match["metrics"]["cellgemma"]["direction_agreement"] == 1
    assert match["training_overlap"] == "unknown"


def test_evidence_respects_control_measured_mask_and_case_insensitive_symbols(tmp_path: Path) -> None:
    from cellscreen.controls import import_controls_file
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence

    pack_src = tmp_path / "ctrl.json"
    pack_src.write_text(json.dumps({
        "genes": ["A", "C1orf112", "B"],
        "cells": [{
            "cell_idx": 0, "cell_id": "c0", "control_type": "DMSO", "cell_line": "A549",
            "cell_line_id": "CVCL_0023", "expression": [2.0, 2.0, 2.0],
            "measured_mask": [True, True, False],
        }],
    }), encoding="utf-8")
    staged = tmp_path / "staged.json"
    p_info = import_controls_file(pack_src, dataset="tahoe", output_pack_path=staged)

    spec = PerturbationSpec(
        label="Vorinostat", modality="small_molecule", drug_name="Vorinostat",
        smiles="CCCC", concentration="0.1 uM", metadata={"exposure_hours": 24},
    )
    store = RunStore(tmp_path / "run")
    manifest = RunManifest(
        schema_version="1.0", run_id="mask-order", dataset="tahoe", asset_repo_id="mock/test",
        controls_pack_file="controls_pack.json", control_pack_sha256=p_info["pack_sha256"],
        allow_unvalidated_reference=True, perturbations=[spec],
    )
    store.init(manifest, staged_controls_pack=staged)
    control = np.array([2, 2, 2], np.float32)
    prediction = np.array([3, 1, 0], np.float32)
    rel = store.save_vectors(
        spec.item_id, ["A", "C1ORF112", "B"], control, control, prediction, prediction - control,
    )
    store.append_result(ScreenResultRecord(
        item_id=spec.item_id, label=spec.label, modality="small_molecule", status="ok",
        dataset="tahoe", cell_idx=0, cell_line="A549", cell_line_id="CVCL_0023",
        expression_scale="ln_cp1543", vector_file=rel,
    ))
    evidence = EvidencePack(
        source="tahoe", release="fixture", input_sha256="0" * 64, expression_scale="ln_cp1543",
        profiles=[MeasuredProfile(
            id="p1", compound="Vorinostat", cell_line="A549", dose=0.1, dose_unit="uM",
            exposure_hours=24, genes=["A", "C1orf112", "B"], delta=[1.0, -1.0, -2.0],
        )],
    )
    match = compare_evidence(store, [evidence])["items"][0]["matches"][0]
    assert match["shared_genes"] == 2
    assert match["gene_deltas"]["gene"] == ["A", "C1ORF112"]
    assert match["metrics"]["cellgemma"]["rmse"] == 0.0

    # Mixed-case vector genes (without a controls pack) must also match uppercased MeasuredProfile genes.
    mixed_store = RunStore(tmp_path / "run-mixed")
    mixed_store.init(RunManifest(
        schema_version="1.0", run_id="mixed", dataset="tahoe", asset_repo_id="mock/test",
        perturbations=[spec],
    ))
    rel2 = mixed_store.save_vectors(
        spec.item_id, ["A", "C1orf112", "B"], control, control, prediction, prediction - control,
    )
    mixed_store.append_result(ScreenResultRecord(
        item_id=spec.item_id, label=spec.label, modality="small_molecule", status="ok",
        dataset="tahoe", cell_idx=0, cell_line="A549", cell_line_id="CVCL_0023",
        expression_scale="ln_cp1543", vector_file=rel2,
    ))
    match_mixed = compare_evidence(mixed_store, [evidence])["items"][0]["matches"][0]
    assert match_mixed["shared_genes"] == 3
    assert match_mixed["gene_deltas"]["gene"] == ["A", "C1ORF112", "B"]

    # Direct _summarize_profile check for un-normalized mixed-case vector genes.
    from cellscreen.evidence import _summarize_profile

    rec = mixed_store.load_results_raw()[0]
    direct = _summarize_profile(
        evidence, evidence.profiles[0], "exact_condition", model_id="google/cellgemma-e4b",
        record=rec, expression_scale="ln_cp1543", genes=["A", "C1orf112", "B"],
        measured_genes={"A", "C1orf112"}, prediction=np.array([1.0, -1.0, -2.0]),
        mean_shift=np.zeros(3),
    )
    assert direct["shared_genes"] == 2
    assert direct["gene_deltas"]["gene"] == ["A", "C1orf112"]


def test_render_evidence_handles_stale_and_missing_vectors_cleanly(tmp_path: Path) -> None:
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence, render_evidence
    from cellscreen.store import compute_file_sha256

    spec1 = PerturbationSpec(
        label="Vorinostat", modality="small_molecule", drug_name="Vorinostat",
        smiles="CCCC", concentration="0.1 uM", metadata={"exposure_hours": 24},
    )
    spec2 = PerturbationSpec(
        label="Trametinib", modality="small_molecule", drug_name="Trametinib",
        smiles="CCN", concentration="0.1 uM", metadata={"exposure_hours": 24},
    )
    store = RunStore(tmp_path / "run")
    store.init(RunManifest(
        schema_version="1.0", run_id="stale", dataset="tahoe", asset_repo_id="mock/test",
        perturbations=[spec1, spec2],
    ))
    ctrl = np.array([2, 2, 2], np.float32)
    pred = np.array([3, 1, 2], np.float32)
    for spec in (spec1, spec2):
        rel = store.save_vectors(spec.item_id, ["A", "B", "C"], ctrl, ctrl, pred, pred - ctrl)
        store.append_result(ScreenResultRecord(
            item_id=spec.item_id, label=spec.label, modality="small_molecule", status="ok",
            dataset="tahoe", cell_idx=0, cell_line="A549", cell_line_id="CVCL_0023",
            expression_scale="ln_cp1543", vector_file=rel,
        ))
    pack = EvidencePack(
        source="tahoe", release="fixture", input_sha256="0" * 64, expression_scale="ln_cp1543",
        profiles=[
            MeasuredProfile(
                id="p1", compound="Vorinostat", cell_line="A549", dose=0.1, dose_unit="uM",
                exposure_hours=24, genes=["A", "B"], delta=[1, -1],
            ),
            MeasuredProfile(
                id="p2", compound="Trametinib", cell_line="A549", dose=0.1, dose_unit="uM",
                exposure_hours=24, genes=["A", "B"], delta=[1, -1],
            ),
        ],
    )
    # Four scored matches for the second condition, three of them in the preview.
    profile = pack.profiles[-1]
    pack.profiles.extend(profile.model_copy(update={"id": f"extra-{i}"}) for i in range(3))
    assert compare_evidence(store, [pack])["comparisons_scored"] == 5
    records = store.load_results_raw()
    manifest_sha = compute_file_sha256(store.manifest_path)

    complete = render_evidence(store, records, manifest_sha)
    assert "This preview shows 4 scored comparisons." in complete
    for current in (records[1:], [records[0].model_copy(update={"status": "error"}), records[1]]):
        missing = render_evidence(store, current, manifest_sha)
        assert "This preview shows 3 scored comparisons." in missing
        assert "1 condition(s) changed" in missing
        assert "Vorinostat" not in missing

    # Delete first vector: second item must remain visible with accurate surviving count + stale warning.
    (store.run_dir / records[0].vector_file).unlink()
    partial_html = render_evidence(store, records, manifest_sha)
    assert "Trametinib" in partial_html
    assert "Vorinostat" not in partial_html
    assert "This preview shows 3 scored comparisons." in partial_html
    assert "1 condition(s) changed" in partial_html

    # Delete second vector too: must show refresh warning rather than stale count over empty table.
    (store.run_dir / records[1].vector_file).unlink()
    empty_html = render_evidence(store, records, manifest_sha)
    assert "Measured evidence needs refreshing for this run." in empty_html
    assert "2 scored comparisons" not in empty_html


def test_large_evidence_report_counts_only_the_verified_preview(tmp_path: Path) -> None:
    from cellscreen.evidence import EvidencePack, MeasuredProfile, compare_evidence, render_evidence
    from cellscreen.store import compute_file_sha256

    specs = [
        PerturbationSpec(
            item_id=f"condition-{i}", label=f"Condition {i}", modality="small_molecule",
            drug_name="Vorinostat", smiles="CCCC", concentration="0.1 uM",
            metadata={"exposure_hours": 24},
        )
        for i in range(101)
    ]
    store = RunStore(tmp_path / "run")
    store.init(RunManifest(
        schema_version="1.0", run_id="large", dataset="tahoe", asset_repo_id="mock/test",
        perturbations=specs,
    ))
    ctrl = np.array([2, 2], np.float32)
    pred = np.array([3, 1], np.float32)
    for spec in specs:
        rel = store.save_vectors(spec.item_id, ["A", "B"], ctrl, ctrl, pred, pred - ctrl)
        store.append_result(ScreenResultRecord(
            item_id=spec.item_id, label=spec.label, modality=spec.modality, status="ok",
            dataset="tahoe", cell_idx=0, cell_line="A549", vector_file=rel, expression_scale="ln_cp1543",
        ))
    pack = EvidencePack(
        source="tahoe", release="fixture", input_sha256="0" * 64, expression_scale="ln_cp1543",
        profiles=[MeasuredProfile(
            id=f"p{i}", compound="Vorinostat", cell_line="A549", dose=0.1, dose_unit="uM",
            exposure_hours=24, genes=["A", "B"], delta=[1, -1],
        ) for i in range(4)],
    )
    assert compare_evidence(store, [pack])["comparisons_scored"] == 404
    records = store.load_results_raw()
    manifest_sha = compute_file_sha256(store.manifest_path)
    report = render_evidence(store, records, manifest_sha)
    assert "This preview shows 300 scored comparisons." in report
    assert "<th>Condition 100</th>" not in report
    partial = render_evidence(store, records[1:], manifest_sha)
    assert "This preview shows 297 scored comparisons." in partial
    assert "1 condition(s) changed or went missing" in partial

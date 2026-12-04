import json
from pathlib import Path

import pytest
from test_measured_evidence import make_run
from typer.testing import CliRunner

from cellscreen.cli import app
from cellscreen.lincs import import_sigcom, rank_lincs


def _sigcom_collection(tmp_path: Path):
    signatures = tmp_path / "profiles"
    signatures.mkdir()
    genes = tmp_path / "genes.tsv"
    genes.write_text(
        "pr_gene_symbol\tpr_is_lm\nA\t1\nB\t1\nC\t1\nD\t1\nINFERRED\t0\n",
        encoding="utf-8",
    )
    metadata = []
    samples = [
        ("same", "vorinostat", "A549", [1, 2, 3, 4]),
        ("similar", "panobinostat", "A549", [2, 4, 8, 9]),
        ("different", "paclitaxel", "MCF7", [9, 8, 4, 2]),
        ("flat", "trametinib", "A549", [0, 0, 0, 0]),
    ]
    for name, drug, line, values in samples:
        filename = f"{name}.tsv"
        (signatures / filename).write_text(
            "symbol\tCD-coefficient\n"
            + "".join(f"{gene}\t{value}\n" for gene, value in zip("ABCD", values, strict=True))
            + "INFERRED\t999\n",
            encoding="utf-8",
        )
        metadata.append({
            "id": name,
            "meta": {
                "filename": filename, "cmap_id": f"ASG01:{name}",
                "pert_name": drug, "pert_type": "Chemical", "data_level": 5,
                "cell_line": line, "pert_time": "24 h", "pert_dose": "100 nM",
                "sha256": "0" * 64,
            },
        })
    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    return metadata_file, signatures, genes


def test_sigcom_import_keeps_directly_measured_genes_and_actual_provenance(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    reference = import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")

    assert reference.genes == list("ABCD")
    assert reference.profiles[0].signature_id == "ASG01:same"
    assert reference.profiles[0].dose_um == pytest.approx(0.1)
    assert reference.profiles[0].exposure_hours == 24
    assert reference.profiles[0].metadata_hash_matches is False
    assert reference.profiles[0].input_sha256 != "0" * 64


def test_rank_lincs_excludes_query_drug_and_explains_score(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    reference = import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")
    result = rank_lincs(
        reference, {"A": 3, "B": 4, "C": 6, "D": 8, "INFERRED": -100},
        compound="SAHA", cell_line="CVCL_0023", min_genes=3,
    )

    assert result["shared_measured_genes"] == 4
    assert [hit["compound"] for hit in result["hits"]] == ["panobinostat", "paclitaxel"]
    assert result["hits"][0]["spearman"] == pytest.approx(1)
    assert result["hits"][1]["spearman"] == pytest.approx(-1)
    assert sum(gene["contribution"] for gene in result["hits"][0]["genes"]) == pytest.approx(1)
    assert result["hits"][0]["same_cell_line"] is True
    assert result["hits"][1]["same_cell_line"] is False
    same_line = rank_lincs(
        reference, {"A": 3, "B": 4, "C": 6, "D": 8},
        compound="SAHA", cell_line="A549", same_cell_line=True, min_genes=3,
    )
    assert [hit["compound"] for hit in same_line["hits"]] == ["panobinostat"]


def test_lincs_rejects_path_escape_and_unrankable_queries(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    reference = import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")
    with pytest.raises(ValueError, match="shared"):
        rank_lincs(reference, {"A": 8, "B": 7}, min_genes=3)
    with pytest.raises(ValueError, match="constant"):
        rank_lincs(reference, {"A": 1, "B": 1, "C": 1}, min_genes=3)
    rows = json.loads(meta.read_text())
    rows[0]["meta"]["filename"] = "../genes.tsv"
    meta.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="filename"):
        import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")


def test_same_line_matches_a_name_outside_the_bundled_aliases(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    records = json.loads(meta.read_bytes())
    records[1]["meta"]["cell_line"] = "VCAP"
    meta.write_text(json.dumps(records))
    reference = import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")
    result = rank_lincs(
        reference, {"A": 3, "B": 4, "C": 6},
        cell_line="CVCL_2235", cell_line_name="VCaP", same_cell_line=True, min_genes=3,
    )
    assert [hit["compound"] for hit in result["hits"]] == ["panobinostat"]


def test_lincs_excludes_a_query_alias_by_its_pubchem_id(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    rows = json.loads(meta.read_bytes())
    rows[2]["meta"]["pubchem_id"] = 36314
    meta.write_text(json.dumps(rows))
    reference = import_sigcom(meta, directory, annotations, release="SigCom LINCS 2021")
    assert reference.profiles[2].pubchem_id == 36314
    result = rank_lincs(
        reference, {"A": 4, "B": 3, "C": 2, "D": 1},
        compound="Taxol", compound_id="pubchem:36314", min_genes=3,
    )
    assert "paclitaxel" not in {hit["compound"] for hit in result["hits"]}


def test_lincs_cli_matches_a_saved_run_and_protects_the_manifest(tmp_path):
    meta, directory, annotations = _sigcom_collection(tmp_path)
    store = make_run(tmp_path / "run")
    pack = tmp_path / "lincs.json"
    runner = CliRunner()
    imported = runner.invoke(app, [
        "lincs", "import", str(meta), "--profiles", str(directory),
        "--landmarks", str(annotations), "--release", "SigCom LINCS 2021",
        "--output", str(pack),
    ])
    assert imported.exit_code == 0, imported.output
    item = store.load_manifest().perturbations[0].item_id
    cmd = ["match", str(store.run_dir), "--lincs", str(pack), "--item-id", item, "--min-genes", "3"]
    matched = runner.invoke(app, [*cmd, "--json"])
    assert matched.exit_code == 0, matched.output
    result = json.loads(matched.output)
    assert result["query"]["contrast"] == "predicted_minus_control"
    assert result["query"]["item_id"] == item
    assert result["ranked_profiles"] == 2
    original = store.manifest_path.read_bytes()
    rejected = runner.invoke(app, [*cmd, "--output", str(store.manifest_path)])
    assert rejected.exit_code != 0
    assert store.manifest_path.read_bytes() == original

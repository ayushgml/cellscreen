import csv
import io
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cellscreen.cli import app
from cellscreen.response import (
    DepMapInput,
    GdscInput,
    PrismInput,
    compare_responses,
    response_csv,
    response_html,
)


def _csv(root: Path, name: str, text: str) -> Path:
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def test_response_pairs_points_with_depmap_and_keeps_assays_distinct(tmp_path):
    models = _csv(tmp_path, "Model.csv", (
        "ModelID,CellLineName,RRID,SangerModelID,COSMICID,OncotreeLineage\n"
        "ACH-000681,A549,CVCL_0023,SIDM00903,905949,Lung\n"
        "ACH-000019,MCF7,CVCL_0031,SIDM00721,905946,Breast\n"
        "ACH-999999,Other,CVCL_9999,SIDM00903,999001,Lung\n"
    ))
    effects = _csv(tmp_path, "CRISPRGeneEffect.csv", (
        ",EGFR (1956),BRAF (673)\nACH-000681,-0.91,-0.11\nACH-000019,-0.25,NA\n"
    ))
    mutations = _csv(tmp_path, "OmicsSomaticMutations.csv", (
        "ModelID,HugoSymbol,ProteinChange,MolecularConsequence,Hotspot,LikelyLoF\n"
        "ACH-000681,EGFR,p.Example,missense_variant,True,False\n"
    ))
    matrix = _csv(tmp_path, "prism.csv", (
        ",column1,column2\nPR500_ACH-000681_FAILED_STR,4,5\nPR500_ACH-000681,-2,-1\n"
    ))
    treatments = _csv(tmp_path, "prism-treatments.csv", (
        "column_name,broad_id,dose,screen_id,name\n"
        "column1,BRD-1,1,screen-1,trametinib\n"
        "column2,BRD-1,0.1,screen-1,trametinib\n"
    ))
    compound_info = _csv(tmp_path, "compounds.csv", "DRUG_ID,DRUG_NAME\n34,Trametinib\n")
    raw = _csv(tmp_path, "gdsc.csv", (
        "BARCODE,SCAN_ID,SANGER_MODEL_ID,COSMIC_ID,CELL_LINE_NAME,ASSAY,DURATION,"
        "POSITION,TAG,DRUG_ID,CONC,INTENSITY\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,1,NC-1,NA,NA,110\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,2,B,NA,NA,10\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,3,L1-D1-S,34,1,60\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,3,DMSO,NA,NA,60\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,4,L1-D2-S,34,0.1,90\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,5,L1-D2-C,34,0.1,0\n"
        "P2,S2,SIDM00721,905946,MCF7,Glo,3,1,NC-1,NA,NA,90\n"
        "P2,S2,SIDM00721,905946,MCF7,Glo,3,2,B,NA,NA,10\n"
        "P2,S2,SIDM00721,905946,MCF7,Glo,3,3,L1-D1-S,34,1,30\n"
    ))
    result = compare_responses(
        ["trametinib"], depmap=DepMapInput(models, "24Q4", mutations, effects),
        prism=PrismInput(matrix, treatments, "20Q2"), gdsc=GdscInput(raw, compound_info, "8.4"),
        cell_lines=["A549", "CVCL_0031"], genes=["EGFR", "BRAF"],
    )

    assert len(result["curves"]) == 3
    curves = {(curve["source"], curve["cell_line"]): curve for curve in result["curves"]}
    prism = curves["prism", "A549"]
    gdsc = curves["gdsc2", "A549"]
    assert [p["dose_um"] for p in prism["points"]] == [0.1, 1.0]
    assert [p["relative_viability"] for p in prism["points"]] == [0.5, 0.25]
    assert [p["relative_viability"] for p in gdsc["points"]] == [0.8, 0.5]
    assert gdsc["points"][1]["observations"] == 1
    assert gdsc["assay_duration_hours"] == 72
    assert gdsc["exposure_hours"] is None
    assert curves["gdsc2", "MCF7"]["points"][0]["relative_viability"] == 0.25
    context = result["depmap"]["models"]
    assert context["ACH-000681"]["gene_effects"]["EGFR"] == pytest.approx(-0.91)
    assert context["ACH-000681"]["mutations"]["EGFR"][0]["protein_change"] == "p.Example"
    assert context["ACH-000019"]["gene_effects"]["BRAF"] is None
    assert context["ACH-000019"]["mutations"].get("EGFR") is None
    assert "trametinib" in response_html(result)
    assert "p.Example" in response_html(result)
    assert "screen-1" in response_html(result)
    assert len(list(csv.DictReader(io.StringIO(response_csv(result))))) == 5
    result["curves"][0]["compound"] = "=<script>alert(1)</script>"
    assert "<script>" not in response_html(result)
    cells = list(csv.DictReader(io.StringIO(response_csv(result))))
    assert cells[0]["compound"] == "'=<script>alert(1)</script>"

    cmd = [
        "response", "--drug", "Trametinib", "--models", str(models), "--depmap-release", "24Q4",
        "--prism-matrix", str(matrix), "--prism-treatments", str(treatments), "--prism-release", "20Q2",
    ]
    runner = CliRunner()
    original = matrix.read_bytes()
    refused = runner.invoke(app, [*cmd, "--html", str(matrix)])
    assert refused.exit_code != 0
    assert matrix.read_bytes() == original
    output = tmp_path / "response.html"
    completed = runner.invoke(app, [*cmd, "--html", str(output)])
    assert completed.exit_code == 0, completed.output
    assert "1 measured curves with 2 observed dose points" in completed.output
    assert "trametinib" in output.read_text()


def test_gdsc_rejects_conflicting_plate_metadata_and_ambiguous_control_wells(tmp_path):
    models = _csv(tmp_path, "Model.csv", (
        "ModelID,CellLineName,RRID,SangerModelID,COSMICID,OncotreeLineage\n"
        "ACH-000681,A549,CVCL_0023,SIDM00903,905949,Lung\n"
    ))
    compounds = _csv(tmp_path, "compounds.csv", "DRUG_ID,DRUG_NAME\n34,Trametinib\n")
    mixed_meta = _csv(tmp_path, "gdsc_mixed.csv", (
        "BARCODE,SCAN_ID,SANGER_MODEL_ID,COSMIC_ID,CELL_LINE_NAME,ASSAY,DURATION,"
        "POSITION,TAG,DRUG_ID,CONC,INTENSITY\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,1,NC-1,NA,NA,110\n"
        "P1,S1,SIDM00903,905949,A549,Glo,4,2,B,NA,NA,10\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,3,L1-D1-S,34,1,60\n"
    ))
    with pytest.raises(ValueError, match="Conflicting metadata within GDSC plate"):
        compare_responses(
            ["trametinib"], depmap=DepMapInput(models, "24Q4"),
            gdsc=GdscInput(mixed_meta, compounds, "8.4"),
        )

    ambiguous_ctrl = _csv(tmp_path, "gdsc_ambiguous_ctrl.csv", (
        "BARCODE,SCAN_ID,SANGER_MODEL_ID,COSMIC_ID,CELL_LINE_NAME,ASSAY,DURATION,"
        "POSITION,TAG,DRUG_ID,CONC,INTENSITY\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,1,NC-1,NA,NA,110\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,1,NC-1,NA,NA,200\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,2,B,NA,NA,10\n"
        "P1,S1,SIDM00903,905949,A549,Glo,3,3,L1-D1-S,34,1,60\n"
    ))
    res = compare_responses(
        ["trametinib"], depmap=DepMapInput(models, "24Q4"),
        gdsc=GdscInput(ambiguous_ctrl, compounds, "8.4"),
    )
    assert res["curves"] == []
    assert res["gdsc_plates_without_valid_controls"] == 1

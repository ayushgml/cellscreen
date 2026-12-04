import csv
import io
import zipfile

import pytest

from cellscreen.combinations import combinations_csv, combinations_html, compare_combinations


def test_almanac_keeps_same_plate_same_sample_pairs_and_native_units(tmp_path):
    path = tmp_path / "almanac.zip"
    header = (
        "SCREENER,STUDY,TESTDATE,PLATE,PANELNBR,CELLNBR,PANEL,CELLNAME,"
        "NSC1,SAMPLE1,CONCINDEX1,CONC1,CONCUNIT1,NSC2,SAMPLE2,CONCINDEX2,CONC2,CONCUNIT2,"
        "PERCENTGROWTH,EXPECTEDGROWTH,SCORE,VALID\n"
    )
    common = "FF,Trial,07/20/2011,"
    rows = [
        "P1,1,4,Lung,A549/ATCC,200,8,2,.5,u,100,1,1,1e-7,M,5,30,25,Y",
        "P1,1,4,Lung,A549/ATCC,100,1,1,1E-07,M,,,0,,,60,,,Y",
        "P1,1,4,Lung,A549/ATCC,,,0,,,200,8,2,.5,u,50,,,Y",
        "P2,1,4,Lung,A549/ATCC,100,1,1,1e-7,M,200,8,2,.5,u,10,70,60,Y",
        "P2,1,4,Lung,A549/ATCC,100,2,1,1e-7,M,,,0,,,75,,,Y",
        "P2,1,4,Lung,A549/ATCC,200,8,1,.5,u,,,0,,,80,,,Y",
        "P2,1,4,Lung,A549/ATCC,100,1,1,1e-7,M,,,0,,,0,,,N",
    ]
    with zipfile.ZipFile(path, "w") as out:
        out.writestr("ComboDrugGrowth_Nov2017.csv", header + "".join(common + row + "\n" for row in rows))
    result = compare_combinations(path, source="nci-almanac", drugs=("NSC:100", "200"), release="2017")
    assert result["complete_comparisons"] == 1
    first, second = result["comparisons"]
    assert first["context"]["plate"] == "P1"
    assert first["drug_a"] == {"id": "NSC:100", "name": "NSC:100", "dose": 0.1, "unit": "uM", "sample": "1"}
    assert first["drug_b"]["dose"] == 0.5
    assert first["drug_b"]["unit"] == "ug/mL"
    assert first["pair"]["mean"] == 5
    assert first["single_a"]["mean"] == 60
    assert first["single_b"]["mean"] == 50
    assert first["difference_from_best_single"] == -45
    assert first["published_combo_score"] == 25
    assert second["single_a"] is None
    assert second["single_b"]["mean"] == 80
    assert second["difference_from_best_single"] is None
    assert "Missing exact-dose single" in combinations_html(result)
    rows = list(csv.DictReader(io.StringIO(combinations_csv(result))))
    assert rows[0]["single_a"] == "60.0"
    assert rows[1]["single_a"] == ""


def test_emerald_growth_matches_molar_units_without_borrowing_an_arm(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "summary_statistics.parquet"
    rows = [
        {"cell_line": "CVCL_0023", "condition": "[('A', 0.1, 'uM'), ('B', 2.0, 'uM')]", "growth_rate": 0.2},
        {"cell_line": "CVCL_0023", "condition": "[('B', 2, 'uM'), ('A', 100, 'nM')]", "growth_rate": 0.4},
        {"cell_line": "CVCL_0023", "condition": "[('A', 100, 'nM')]", "growth_rate": 0.8},
        {"cell_line": "CVCL_0023", "condition": "[('B', 2.0, 'uM')]", "growth_rate": 0.7},
        {"cell_line": "CVCL_0031", "condition": "[('A', 0.1, 'uM'), ('B', 2.0, 'uM')]", "growth_rate": 0.3},
        {"cell_line": "CVCL_0031", "condition": "[('A', 0.1, 'uM')]", "growth_rate": 0.5},
        {"cell_line": "CVCL_0031", "condition": "[('B', 2.01, 'uM')]", "growth_rate": 0.4},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    result = compare_combinations(path, source="emerald-bay", drugs=("A", "B"), release="snapshot")
    a549, mcf7 = result["comparisons"]
    assert a549["pair"]["n"] == 2 and a549["pair"]["mean"] == pytest.approx(0.3)
    assert a549["difference_from_best_single"] == pytest.approx(-0.4)
    assert mcf7["single_b"] is None
    assert mcf7["difference_from_best_single"] is None

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_measured_evidence import make_run
from typer.testing import CliRunner

from cellscreen.cli import app
from cellscreen.plate import (
    PlateCandidate,
    build_plate_plan,
    validate_plate_plan_for_run,
    write_plate_outputs,
)
from cellscreen.plate_readings import analyze_plate_readings


def _layout(tmp_path: Path):
    store = make_run(tmp_path / "run")
    manifest = store.load_manifest()
    item_id = manifest.perturbations[0].item_id
    record = store.load_results_raw()[0]
    vector = store.run_dir / record.vector_file
    plan = build_plate_plan(
        [PlateCandidate(item_id, "Vorinostat", 1.0, np.array([1.0, 0.0, -1.0]))],
        plate_format="24-well", replicates=2, vehicle_wells=4, positive_control_wells=4,
        run_id=manifest.run_id, manifest_sha256=hashlib.sha256(store.manifest_path.read_bytes()).hexdigest(),
        input_vector_digests={item_id: hashlib.sha256(vector.read_bytes()).hexdigest()},
    )
    write_plate_outputs(plan, store.run_dir)
    return store, plan


def _readings(plan):
    return [
        (well["well"], {
            "candidate": 50.0 * well["block"],
            "vehicle_control": 100.0 * well["block"],
            "positive_control": 5.0 * well["block"],
        }[well["role"]])
        for well in plan["wells"] if well["role"] in {"candidate", "vehicle_control", "positive_control"}
    ]


def test_plate_readings_normalize_by_spatial_block_and_preserve_technical_units(tmp_path):
    store, plan = _layout(tmp_path)
    readings = tmp_path / "reader.csv"
    rows = _readings(plan)
    readings.write_text(
        "Well,RLU\n" + "".join(f"{w[0]}{int(w[1:]):02d},{value}\n" for w, value in rows)
    )
    runner = CliRunner()
    result = runner.invoke(app, [
        "plate-read", str(store.run_dir), str(readings),
        "--well-column", "Well", "--signal-column", "RLU", "--json",
    ])
    assert result.exit_code == 0, result.output
    saved = json.loads((store.run_dir / "plate_results.json").read_bytes())
    candidate = saved["candidates"][0]
    assert saved["controls"]["vehicle"]["n"] == 4
    assert saved["controls"]["positive"]["n"] == 4
    assert candidate["observations"]["n"] == candidate["relative_to_vehicle"]["n"] == 2
    assert candidate["relative_to_vehicle"]["mean"] == pytest.approx(0.5)
    assert candidate["relative_to_vehicle"]["sd"] == 0.0
    assert "Measured plate results" in store.report_path.read_text()
    report_bytes = store.report_path.read_bytes()
    refused = runner.invoke(app, ["plate-read", str(store.run_dir), str(store.report_path)])
    assert refused.exit_code != 0 and "protected reader input" in refused.output
    assert store.report_path.read_bytes() == report_bytes
    (store.run_dir / "plate_map.csv").write_text("bad layout\n")
    assert runner.invoke(app, ["report", str(store.run_dir)]).exit_code == 0
    assert "Plate results unavailable" in store.report_path.read_text()
    assert runner.invoke(app, ["plate-read", str(store.run_dir), str(readings)]).exit_code != 0


def test_matrix_missing_values_and_duplicate_wells(tmp_path):
    _, plan = _layout(tmp_path)
    readings = dict(_readings(plan))
    matrix = ",1,2,3,4,5,6\n" + "".join(
        row + "," + ",".join(str(readings.get(f"{row}{col:02d}", "")) for col in range(1, 7)) + "\n"
        for row in "ABCD"
    )
    result = analyze_plate_readings(plan, matrix.encode(), reader_format="matrix")
    assert not result["missing_wells"]
    assert result["candidates"][0]["relative_to_vehicle"]["mean"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Duplicate well"):
        analyze_plate_readings(plan, b"well,signal\nA01,1\nA1,2\n")
    with pytest.raises(ValueError, match="outside"):
        analyze_plate_readings(plan, b"well,signal\nA7,1\n")
    with pytest.raises(ValueError, match="Malformed reader CSV"):
        analyze_plate_readings(plan, b'well,signal\nA1,"30')
    only_one = analyze_plate_readings(plan, f"well,signal\n{next(iter(readings))},1\n".encode())
    assert only_one["missing_wells"]
    assert only_one["controls"]["z_prime"] is None


def test_plate_validation_checks_live_vector_bytes_even_when_record_has_a_digest(tmp_path):
    store, plan = _layout(tmp_path)
    record = store.load_results_raw()[0]
    record = record.model_copy(update={"vector_sha256": plan["input_vector_digests"][record.item_id]})
    vector = store.run_dir / record.vector_file
    vector.write_bytes(b"corrupt vectors")
    valid, reason = validate_plate_plan_for_run(
        plan, store.load_manifest(), {record.item_id: record}, store=store,
        manifest_sha256=plan["manifest_sha256"], csv_path=store.run_dir / "plate_map.csv",
    )
    assert not valid and "digest" in reason


def test_bad_plate_results_sidecar_leaves_the_rest_of_the_report_readable(tmp_path):
    store, plan = _layout(tmp_path)
    readings = tmp_path / "readings.csv"
    readings.write_text("well,signal\n" + "".join(f"{w},{v}\n" for w, v in _readings(plan)))
    runner = CliRunner()
    assert runner.invoke(app, ["plate-read", str(store.run_dir), str(readings)]).exit_code == 0
    sidecar = store.run_dir / "plate_results.json"
    broken = json.loads(sidecar.read_bytes())
    broken["controls"]["blocks"] = []
    sidecar.write_text(json.dumps(broken))
    assert runner.invoke(app, ["report", str(store.run_dir)]).exit_code == 0
    assert "Plate results unavailable" in store.report_path.read_text()


def test_render_plate_readings_rejects_symlink_sidecar(tmp_path):
    from cellscreen.plate_readings import render_plate_readings

    store, plan = _layout(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (store.run_dir / "plate_results.json").symlink_to(outside)
    rendered = render_plate_readings(store, plan, plan["manifest_sha256"])
    assert "Plate results unavailable" in rendered

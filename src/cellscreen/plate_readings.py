"""Join a reader CSV to a verified, saved CellScreen plate layout."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Literal

from cellscreen.evidence import (
    PLATE_RESULTS_FILE,
    same_evidence_destination,
    validate_evidence_destination,
    write_evidence_json,
)
from cellscreen.plate import PLATE_GEOMETRIES, validate_plate_plan_for_run
from cellscreen.store import RunStore

ReaderFormat = Literal["long", "matrix"]
MEASURED_ROLES = {"candidate", "vehicle_control", "positive_control"}
_WELL = re.compile(r"([A-H])0*([1-9]\d*)")


def _well_label(raw: str) -> str:
    match = _WELL.fullmatch(raw.strip().upper())
    if not match:
        raise ValueError(f"Invalid well label {raw!r}.")
    return f"{match.group(1)}{int(match.group(2)):02d}"


def _read_csv(
    payload: bytes, allowed: set[str], reader_format: ReaderFormat,
    well_column: str, signal_column: str,
) -> dict[str, float | None]:
    records = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = [name.strip() for name in next(records, ())]
    if len(header) < 2 or len(header) != len(set(header)):
        raise ValueError("Reader CSV needs a unique header with at least two columns.")
    if reader_format == "long":
        if well_column == signal_column or {well_column, signal_column} - set(header):
            raise ValueError(f"Reader CSV needs distinct {well_column!r} and {signal_column!r} columns.")
        well_idx, signal_idx = header.index(well_column), header.index(signal_column)
    elif reader_format == "matrix":
        if not all(re.fullmatch(r"0*[1-9]\d*", label) for label in header[1:]):
            raise ValueError("Matrix CSV column headings after the row label must be well numbers.")
        numbers = [int(label) for label in header[1:]]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Duplicate well columns in matrix CSV.")
    else:
        raise ValueError("Reader format must be long or matrix.")
    result = {}
    for row in records:
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) != len(header):
            raise ValueError(f"Wrong number of fields on CSV line {records.line_num}.")
        if reader_format == "long":
            wells = [(row[well_idx], row[signal_idx])]
        else:
            wells = [(f"{row[0].strip()}{col}", value) for col, value in zip(numbers, row[1:], strict=True)]
        for raw, signal in wells:
            key = _well_label(raw)
            if key not in allowed:
                raise ValueError(f"Well {key} is outside the verified plate layout.")
            if key in result:
                raise ValueError(f"Duplicate well {key} in the reader CSV.")
            signal = signal.strip()
            value = None if signal.upper() in {"", "NA", "N/A"} else float(signal)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Non-finite reading for {key}.")
            result[key] = value
    if not any(result[well] is not None for well in result):
        raise ValueError("The reader CSV has no numeric readings.")
    return result


def _stats(values: list[float]) -> dict[str, int | float | None]:
    center = mean(values) if values else None
    deviation = stdev(values) if len(values) >= 2 else None
    cv = deviation / abs(center) if deviation is not None and center else None
    return {"n": len(values), "mean": center, "sd": deviation, "cv": cv}


def _control_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    vehicle, positive = [
        _stats([row["signal"] for row in rows if row["role"] == role and row["signal"] is not None])
        for role in ("vehicle_control", "positive_control")
    ]
    zs = None
    if vehicle["sd"] is not None and positive["sd"] is not None:
        separation = abs(vehicle["mean"] - positive["mean"])
        if separation:
            zs = 1 - 3 * (vehicle["sd"] + positive["sd"]) / separation
    return {"vehicle": vehicle, "positive": positive, "z_prime": zs}


def analyze_plate_readings(
    plan: dict[str, Any], payload: bytes, *, reader_format: ReaderFormat = "long",
    well_column: str = "well", signal_column: str = "signal",
) -> dict[str, Any]:
    """Summarize control separation and technical replicate agreement for one plate."""
    geometry = PLATE_GEOMETRIES[plan["plate_format"]]
    expected = {
        f"{chr(65 + r)}{c:02d}" for r in range(geometry["rows"]) for c in range(1, geometry["cols"] + 1)
    }
    slots = {well["well"]: well for well in plan["wells"]}
    if set(slots) != expected or len(slots) != len(plan["wells"]):
        raise ValueError("The plate map must contain exactly one entry for every physical well.")
    try:
        readings = _read_csv(payload, expected, reader_format, well_column, signal_column)
    except csv.Error as exc:
        raise ValueError(f"Malformed reader CSV: {exc}") from exc
    rows = [
        {
            "well": key, "role": slot["role"], "item_id": slot["item_id"],
            "label": slot["label"], "block": slot["block"], "signal": readings.get(key),
        }
        for key, slot in sorted(slots.items())
    ]
    active = [row for row in rows if row["role"] in MEASURED_ROLES]
    if not any(row["signal"] is not None for row in active):
        raise ValueError("The reader CSV has no numeric readings in candidate or control wells.")
    by_block = {block: _control_summary([row for row in active if row["block"] == block])
                for block in sorted({row["block"] for row in active})}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in active:
        if row["role"] != "candidate":
            continue
        reference = by_block[row["block"]]["vehicle"]["mean"]
        row["relative_to_vehicle"] = (
            row["signal"] / reference if row["signal"] is not None and reference and reference > 0 else None
        )
        grouped[row["item_id"]].append(row)
    candidates = []
    for item_id, group in grouped.items():
        candidates.append({
            "item_id": item_id, "label": group[0]["label"], "planned_wells": len(group),
            "observations": _stats([row["signal"] for row in group if row["signal"] is not None]),
            "relative_to_vehicle": _stats([
                row["relative_to_vehicle"] for row in group if row["relative_to_vehicle"] is not None
            ]),
        })
    return {
        "reader_format": reader_format, "signal_column": signal_column,
        "controls": {**_control_summary(active), "blocks": by_block},
        "missing_wells": [row["well"] for row in active if row["signal"] is None],
        "measured_candidates_without_vehicle": [
            row["well"] for row in active
            if row["role"] == "candidate" and row["signal"] is not None and row["relative_to_vehicle"] is None
        ],
        "candidates": candidates, "wells": rows,
    }


def import_plate_readings(
    store: RunStore, source: Path, *, reader_format: ReaderFormat = "long",
    well_column: str = "well", signal_column: str = "signal",
) -> dict[str, Any]:
    """Validate run and layout integrity before publishing a measured sidecar."""
    with store.acquire_lock():
        if same_evidence_destination(source.resolve(), store.report_path):
            raise ValueError("The report destination is a protected reader input file.")
        plan = json.loads((store.run_dir / "plate_plan.json").read_bytes())
        manifest_sha = hashlib.sha256(store.manifest_path.read_bytes()).hexdigest()
        valid, reason = validate_plate_plan_for_run(
            plan, store.load_manifest(), store.load_latest_results(),
            manifest_sha256=manifest_sha, csv_path=store.run_dir / "plate_map.csv", store=store,
        )
        if not valid:
            raise ValueError(reason)
        payload = source.read_bytes()
        result = analyze_plate_readings(
            plan, payload, reader_format=reader_format, well_column=well_column, signal_column=signal_column,
        )
        result.update({
            "schema_version": "1.0", "mode": "plate_results", "run_id": plan["run_id"],
            "manifest_sha256": manifest_sha, "layout_sha256": plan["layout_sha256"],
            "plate_format": plan["plate_format"], "input_filename": source.name,
            "input_sha256": hashlib.sha256(payload).hexdigest(),
        })
        target = validate_evidence_destination(
            store.run_dir / PLATE_RESULTS_FILE, mode="plate_results", inputs=(source,),
        )
        write_evidence_json(target, result)
    return result


def render_plate_readings(store: RunStore, plan: dict[str, Any] | None, manifest_sha256: str) -> str:
    """Render a compact assay summary only when bound to the active plate layout."""
    path = store.run_dir / PLATE_RESULTS_FILE
    unavailable = (
        '<section class="panel"><h2>Plate results unavailable</h2>'
        '<p>Re-import the reader CSV against the current verified plate layout.</p></section>'
    )
    if path.is_symlink():
        return unavailable
    if not path.is_file():
        return ""
    try:
        result = json.loads(path.read_bytes())
        if (plan is None or result["layout_sha256"] != plan["layout_sha256"]
                or result["manifest_sha256"] != manifest_sha256 or result["run_id"] != plan["run_id"]):
            return unavailable

        def fmt(value: float | None) -> str:
            return f"{value:.3g}" if value is not None else "—"

        rows = []
        for c in result["candidates"]:
            obs, relative = c["observations"], c["relative_to_vehicle"]
            coverage = f'{int(obs["n"])}/{int(c["planned_wells"])}'
            relative_coverage = f'{int(relative["n"])}/{int(c["planned_wells"])}'
            rows.append(
                f'<tr><th scope="row">{escape(str(c["label"]))}</th><td>{coverage}</td>'
                f'<td>{fmt(obs["mean"])}</td><td>{fmt(obs["sd"])}</td>'
                f'<td>{relative_coverage}</td><td>{fmt(relative["mean"])}</td>'
                f'<td>{fmt(relative["sd"])}</td></tr>'
            )
        controls = result["controls"]
        if not isinstance(controls["blocks"], dict):
            return unavailable
        n_veh, n_pos = int(controls["vehicle"]["n"]), int(controls["positive"]["n"])
        veh_mean, pos_mean = fmt(controls["vehicle"]["mean"]), fmt(controls["positive"]["mean"])
        veh_cv, pos_cv = fmt(controls["vehicle"]["cv"]), fmt(controls["positive"]["cv"])
        z_prime, n_missing = fmt(controls["z_prime"]), len(result["missing_wells"])
        blocks = ", ".join(
            f'block {int(block)} {fmt(summary["z_prime"])}'
            for block, summary in controls["blocks"].items()
        )
    except (OSError, KeyError, TypeError, ValueError):
        return unavailable
    return (
        '<section class="panel"><h2>Measured plate results</h2>'
        f'<p>{n_missing} planned readings missing. Plate-level control Z-prime {z_prime}. '
        f'Vehicle (n={n_veh}, mean {veh_mean}, CV {veh_cv}). '
        f'Positive control (n={n_pos}, mean {pos_mean}, CV {pos_cv}).</p>'
        f'<p>Z-prime by block · {blocks}.</p>'
        '<p>Relative signal divides each reading by the mean of its block’s measured '
        'vehicle wells. Replicates are technical wells on one plate.</p>'
        '<div class="table-wrap"><table><thead><tr><th>Candidate</th><th>Wells</th>'
        '<th>Signal mean</th><th>Signal SD</th><th>Relative wells</th><th>Relative mean</th><th>Relative SD</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'
    )

"""Compare observed pairs with their own exact-dose single-drug controls."""

from __future__ import annotations

import ast
import csv
import io
import math
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any, Literal, TextIO

from cellscreen.evidence import cell_key, compound_key
from cellscreen.plate import spreadsheet_csv_cell
from cellscreen.store import compute_file_sha256

CombinationSource = Literal["emerald-bay", "nci-almanac"]
_TO_UM = {"pm": -6, "nm": -3, "um": 0, "mm": 3, "m": 6}
_NSC_ID = re.compile(r"(?:NSC[:\s-]*)?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class _Arm:
    id: str
    name: str = field(compare=False)
    dose: Decimal
    unit: str
    sample: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "dose": float(self.dose),
            "unit": self.unit, "sample": self.sample,
        }


def _arm(identity: str, name: str, dose: str, unit: str, sample: str | None = None) -> _Arm:
    try:
        value = Decimal(str(dose))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid measured dose {dose!r}.") from exc
    if not value.is_finite() or value <= 0:
        raise ValueError(f"Expected a positive, finite dose for {name}.")
    key = unit.strip().casefold().replace("µ", "u").replace("μ", "u")
    if key in {"u", "ug/ml"}:
        return _Arm(identity, name, value, "ug/mL", sample)
    if key not in _TO_UM:
        raise ValueError(f"Unsupported measured dose unit {unit!r}.")
    return _Arm(identity, name, value.scaleb(_TO_UM[key]), "uM", sample)


def _number(raw: str | float | None) -> float | None:
    if raw is None or str(raw).strip().upper() in {"", "NA", "N/A"}:
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite measured response {raw!r}.")
    return value


def _parquet_rows(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Install cellscreen[ingest] to read EmeraldBay Parquet.") from exc
    return pq.read_table(path, columns=columns).to_pylist()


def _summary(values: list[float]) -> dict[str, int | float] | None:
    return {"mean": mean(values), "n": len(values)} if values else None


def _comparison(
    context: dict[str, str], arms: tuple[_Arm, _Arm], pairs: list[float],
    single_a: list[float], single_b: list[float],
    *, published_scores: list[float] | None = None, published_expected: list[float] | None = None,
) -> dict[str, Any]:
    complete = bool(single_a and single_b)
    return {
        "context": context, "drug_a": arms[0].to_dict(), "drug_b": arms[1].to_dict(),
        "pair": _summary(pairs), "single_a": _summary(single_a), "single_b": _summary(single_b),
        "difference_from_best_single": mean(pairs) - min(mean(single_a), mean(single_b)) if complete else None,
        "published_combo_score": mean(published_scores) if published_scores else None,
        "published_expected_growth": mean(published_expected) if published_expected else None,
    }


def _emerald_comparisons(
    path: Path, drugs: tuple[str, str], cell_lines: list[str], metadata: Path | None,
) -> list[dict[str, Any]]:
    keys = tuple(compound_key(drug) for drug in drugs)
    if keys[0] == keys[1]:
        raise ValueError("Choose two different drugs.")
    cells = {}
    if metadata is not None:
        for entry in _parquet_rows(metadata, ["Cell_ID_Cellosaur", "cell_name", "Organ"]):
            line_id = entry["Cell_ID_Cellosaur"].upper()
            row = entry["cell_name"], entry["Organ"]
            if line_id in cells and cells[line_id] != row:
                raise ValueError(f"Conflicting EmeraldBay metadata for {line_id}.")
            cells[line_id] = row
    selected = {cell_key(cell) for cell in cell_lines}
    singles: dict[tuple[str, _Arm], list[float]] = defaultdict(list)
    pairs: dict[tuple[str, _Arm, _Arm], list[float]] = defaultdict(list)
    for row in _parquet_rows(path, ["cell_line", "condition", "growth_rate"]):
        line = row["cell_line"].upper()
        name = cells.get(line, (line, ""))[0]
        if selected and not selected.intersection({line, cell_key(name)}):
            continue
        condition = ast.literal_eval(row["condition"])
        if not isinstance(condition, (list, tuple)) or len(condition) not in (1, 2):
            continue
        identifiers = tuple(compound_key(arm[0]) for arm in condition)
        if any(key not in keys for key in identifiers) or len(set(identifiers)) != len(identifiers):
            continue
        value = _number(row["growth_rate"])
        if value is None:
            continue
        matched = {
            key: _arm(key, arm[0], arm[1], arm[2])
            for key, arm in zip(identifiers, condition, strict=True)
        }
        if len(matched) == 1:
            singles[line, next(iter(matched.values()))].append(value)
        else:
            pairs[line, matched[keys[0]], matched[keys[1]]].append(value)
    result = []
    for (line, a, b), values in sorted(pairs.items(), key=lambda entry: (
        entry[0][0], entry[0][1].unit, entry[0][1].dose, entry[0][2].unit, entry[0][2].dose,
    )):
        name, organ = cells.get(line, (line, ""))
        result.append(_comparison(
            {"cell_line_id": line, "cell_line": name, "cancer_group": organ}, (a, b), values,
            singles.get((line, a), []), singles.get((line, b), []),
        ))
    return result


@contextmanager
def _open_almanac(path: Path) -> Iterator[TextIO]:
    if path.suffix.lower() != ".zip":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            yield fh
        return
    with zipfile.ZipFile(path) as archive:
        members = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("An NCI ALMANAC ZIP must contain exactly one CSV.")
        with archive.open(members[0]) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as fh:
            yield fh


def _almanac_ids(
    drugs: tuple[str, str], names_path: Path | None,
) -> tuple[tuple[str, str], dict[str, str]]:
    aliases: dict[str, set[str]] = defaultdict(set)
    names = {}
    if names_path is not None:
        with names_path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.reader(fh, delimiter="\t"):
                if not row or not any(cell.strip() for cell in row):
                    continue
                if len(row) != 2:
                    raise ValueError(f"Malformed NCI compound names row: {row!r}.")
                nsc, name = row[0].strip(), row[1].strip()
                if not nsc or not name:
                    raise ValueError(f"Malformed NCI compound names row: {row!r}.")
                names.setdefault(nsc, name)
                aliases[compound_key(name)].add(nsc)
    ids = []
    for drug in drugs:
        number = _NSC_ID.fullmatch(drug.strip())
        if number:
            ids.append(str(int(number.group(1))))
            continue
        matching = aliases[compound_key(drug)]
        if len(matching) != 1:
            raise ValueError(f"{drug!r} has no unique NCI name match. Use an explicit NSC number.")
        ids.append(next(iter(matching)))
    if ids[0] == ids[1]:
        raise ValueError("Choose two different NSC identifiers.")
    return (ids[0], ids[1]), names


_NCI_CONTEXT = {
    "SCREENER": "screener", "STUDY": "study", "TESTDATE": "test_date", "PLATE": "plate",
    "PANELNBR": "panel_number", "CELLNBR": "cell_number", "PANEL": "cancer_group", "CELLNAME": "cell_line",
}
_NCI_SCOPE_FIELDS = ("SCREENER", "STUDY", "TESTDATE", "PLATE", "PANELNBR", "CELLNBR")


def _nci_field(value: str | None) -> str | None:
    stripped = (value or "").strip()
    return None if stripped.upper() in {"", "NA", "N/A", "NULL"} else stripped


def _almanac_comparisons(
    path: Path, drugs: tuple[str, str], cell_lines: list[str], names_path: Path | None,
) -> list[dict[str, Any]]:
    ids, names = _almanac_ids(drugs, names_path)
    selected = {name.strip().casefold() for name in cell_lines}
    singles: dict[tuple[tuple[str, ...], _Arm], list[float]] = defaultdict(list)
    pairs: dict[tuple[tuple[str, ...], _Arm, _Arm], list[float]] = defaultdict(list)
    scores: dict[tuple[tuple[str, ...], _Arm, _Arm], list[float]] = defaultdict(list)
    expected: dict[tuple[tuple[str, ...], _Arm, _Arm], list[float]] = defaultdict(list)
    with _open_almanac(path) as file:
        rows = csv.DictReader(file)
        fields = {*_NCI_CONTEXT, "VALID", "PERCENTGROWTH"}
        fields.update(f"{field}{arm}" for field in ("NSC", "CONC", "CONCUNIT", "CONCINDEX", "SAMPLE") for arm in (1, 2))
        if missing := sorted(fields - set(rows.fieldnames or ())):
            raise ValueError(f"NCI ALMANAC CSV is missing columns: {', '.join(missing)}.")
        for row in rows:
            if row["VALID"] != "Y" or (selected and row["CELLNAME"].strip().casefold() not in selected):
                continue
            if row["NSC1"] not in ids and row["NSC2"] not in ids:
                continue
            slots = []
            for arm in (1, 2):
                raw_idx = _nci_field(row[f"CONCINDEX{arm}"])
                if raw_idx is not None and int(raw_idx) > 0:
                    slots.append(arm)
            measured_ids = [row[f"NSC{arm}"] for arm in slots]
            if (not slots or len(set(measured_ids)) != len(slots)
                    or any(nsc not in ids for nsc in measured_ids)):
                continue
            context = tuple(row[key] for key in _NCI_CONTEXT)
            value = _number(row["PERCENTGROWTH"])
            if value is None:
                continue
            matched = {
                nsc: _arm(
                    f"NSC:{nsc}", names.get(nsc, f"NSC:{nsc}"),
                    row[f"CONC{arm}"], row[f"CONCUNIT{arm}"], _nci_field(row[f"SAMPLE{arm}"]),
                )
                for arm, nsc in zip(slots, measured_ids, strict=True)
            }
            if len(slots) == 1:
                single = next(iter(matched.values()))
                if single.sample is not None and all(_nci_field(row[field]) for field in _NCI_SCOPE_FIELDS):
                    singles[context, single].append(value)
            else:
                key = context, matched[ids[0]], matched[ids[1]]
                pairs[key].append(value)
                if (score := _number(row.get("SCORE"))) is not None:
                    scores[key].append(score)
                if (baseline := _number(row.get("EXPECTEDGROWTH"))) is not None:
                    expected[key].append(baseline)
    result = []
    for (context, a, b), values in sorted(pairs.items(), key=lambda entry: (
        entry[0][0], entry[0][1].unit, entry[0][1].dose, entry[0][2].unit, entry[0][2].dose,
    )):
        result.append(_comparison(
            dict(zip(_NCI_CONTEXT.values(), context, strict=True)), (a, b), values,
            singles.get((context, a), []), singles.get((context, b), []),
            published_scores=scores.get((context, a, b)), published_expected=expected.get((context, a, b)),
        ))
    return result


def compare_combinations(
    path: Path, *, source: CombinationSource, drugs: tuple[str, str], release: str,
    cell_lines: list[str] | None = None, cell_metadata: Path | None = None, compound_names: Path | None = None,
) -> dict[str, Any]:
    """Compare a defined drug pair with its observed single-agent arms."""
    if not release.strip() or not all(drug.strip() for drug in drugs):
        raise ValueError("Provide a release label and two nonempty drug names or IDs.")
    files = {key: file for key, file in (
        ("measurements", path), ("cells", cell_metadata), ("names", compound_names),
    ) if file is not None}
    stamps = {key: _file_stamp(file) for key, file in files.items()}
    if source == "emerald-bay" and compound_names is None:
        comparisons = _emerald_comparisons(path, drugs, cell_lines or [], cell_metadata)
        scale = "growth_rate"
    elif source == "nci-almanac" and cell_metadata is None:
        comparisons = _almanac_comparisons(path, drugs, cell_lines or [], compound_names)
        scale = "percent_growth_with_time_zero"
    else:
        raise ValueError("Use EmeraldBay cell metadata or NCI ALMANAC compound names with the matching source.")
    inputs = {
        key: {"filename": file.name, "sha256": compute_file_sha256(file)} for key, file in files.items()
    }
    for key, file in files.items():
        if _file_stamp(file) != stamps[key]:
            raise ValueError(f"Combination input changed while reading: {file.name}.")
    return {
        "schema_version": "1.0", "mode": "combinations", "source": source, "release": release,
        "scale": scale, "requested_drugs": list(drugs),
        "complete_comparisons": sum(row["difference_from_best_single"] is not None for row in comparisons),
        "comparisons": comparisons,
        "inputs": inputs,
    }


def _file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def combinations_csv(result: dict[str, Any]) -> str:
    """Write one flat row per measured combination dose and experimental context."""
    context_columns = (
        "cell_line", "cell_line_id", "cancer_group", "screener", "study", "test_date",
        "plate", "panel_number", "cell_number",
    )
    arm_columns = ("id", "name", "dose", "unit", "sample")
    measurements = ("pair", "single_a", "single_b")
    columns = [
        "source", "release", "scale", *context_columns,
        *(f"{arm}_{column}" for arm in ("drug_a", "drug_b") for column in arm_columns),
        *(cell for metric in measurements for cell in (metric, f"{metric}_n")),
        "difference_from_best_single", "published_combo_score", "published_expected_growth",
    ]
    lines = [",".join(columns)]
    for row in result["comparisons"]:
        cells = [
            result["source"], result["release"], result["scale"],
            *(row["context"].get(col) for col in context_columns),
            *(row[arm][col] for arm in ("drug_a", "drug_b") for col in arm_columns),
            *((row[metric] or {}).get(field) for metric in measurements for field in ("mean", "n")),
            row["difference_from_best_single"], row["published_combo_score"], row["published_expected_growth"],
        ]
        lines.append(",".join(spreadsheet_csv_cell(cell) for cell in cells))
    return "\r\n".join(lines) + "\r\n"


def combinations_html(result: dict[str, Any]) -> str:
    """Render a stand-alone comparison that clearly labels missing single-agent arms."""
    def arm_text(arm: dict[str, Any]) -> str:
        text = escape(f'{arm["name"]} {arm["dose"]:g} {arm["unit"]}')
        if arm["sample"] is not None:
            text += f'<small>{escape(arm["id"])} · Sample {escape(arm["sample"])}</small>'
        return text

    def measure(value: dict[str, Any] | None) -> str:
        return f'{value["mean"]:.4g} ({value["n"]})' if value is not None else "Missing exact-dose single"

    def score_text(value: float | None) -> str:
        return f"{value:.4g}" if value is not None else "—"

    almanac = result["source"] == "nci-almanac"
    rows = []
    for row in result["comparisons"]:
        ctx = row["context"]
        detail = " · ".join(
            ctx[key] for key in ("cancer_group", "screener", "study", "plate", "test_date") if ctx.get(key)
        )
        score = row["difference_from_best_single"]
        diff = f"{score:+.4g}" if score is not None else "—"
        native_scores = (
            f'<td>{score_text(row["published_expected_growth"])}</td>'
            f'<td>{score_text(row["published_combo_score"])}</td>' if almanac else ""
        )
        rows.append(
            f'<tr><th scope="row">{escape(ctx["cell_line"])}<small>{escape(detail)}</small></th>'
            f'<td>{arm_text(row["drug_a"])}</td><td>{arm_text(row["drug_b"])}</td>'
            f'<td>{measure(row["pair"])}</td><td>{measure(row["single_a"])}</td>'
            f'<td>{measure(row["single_b"])}</td><td>{diff}</td>{native_scores}</tr>'
        )
    source = escape(f'{result["source"]} · {result["release"]} · {result["scale"]}')
    counts = f'{result["complete_comparisons"]} of {len(rows)} comparisons have both single-drug arms.'
    column_count = 9 if almanac else 7
    body = "".join(rows) if rows else f'<tr><td colspan="{column_count}">No observed pairs match the filters.</td></tr>'
    native_headings = "<th>NCI expected growth</th><th>NCI ComboScore</th>" if almanac else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>CellScreen measured drug combinations</title><style>'
        'body{font:16px/1.5 system-ui,sans-serif;color:#172b3a;margin:2rem auto;padding:0 1.2rem;max-width:1100px}'
        'p{max-width:70ch}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:780px}'
        'th,td{text-align:left;vertical-align:top;padding:.7rem;border-bottom:1px solid #ccd9de}'
        'thead{background:#ecf4f6}small{display:block;color:#425963}</style></head>'
        f'<body><main><h1>Measured drug combinations</h1><p>{source}</p><p>{counts} '
        'Values are source means with the number of rows in parentheses. '
        'A negative difference indicates lower observed growth than the better single arm.</p>'
        '<div class="table"><table><thead><tr><th>Cell line</th><th>Drug A</th><th>Drug B</th>'
        f'<th>Pair</th><th>A alone</th><th>B alone</th><th>Difference</th>{native_headings}</tr></thead>'
        f'<tbody>{body}</tbody></table></div></main></body></html>'
    )

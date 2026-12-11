"""Compare measured PRISM and GDSC dose responses with local DepMap context."""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import Any

from cellscreen.evidence import cell_key, compound_key
from cellscreen.plate import spreadsheet_csv_cell
from cellscreen.priors import DepMapModelRecord, load_depmap_gene_effects, load_depmap_models
from cellscreen.store import compute_file_sha256

_ACH = re.compile(r"(?:^|_)(ACH-\d{6})$")
_FAILED_STR = re.compile(r"(?:^|_)ACH-\d{6}_FAILED_STR$")
_SINGLE_TREATMENT = re.compile(r"L\d+-D\d+-S")


@dataclass(frozen=True)
class PrismInput:
    matrix: Path
    treatments: Path
    release: str


@dataclass(frozen=True)
class GdscInput:
    wells: Path
    compounds: Path
    release: str


@dataclass(frozen=True)
class DepMapInput:
    models: Path
    release: str
    mutations: Path | None = None
    effects: Path | None = None


@contextmanager
def _csv_rows(path: Path, *columns: str) -> Iterator[csv.DictReader]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        missing = sorted(set(columns) - set(rows.fieldnames or ()))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}.")
        yield rows


def _number(value: str | None) -> float | None:
    if value is None or value.strip().upper() in {"", "NA", "NAN", "NULL"}:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Unexpected non-finite numeric value: {value!r}.")
    return number


def _included(
    selected: set[str], source_line: str, model: DepMapModelRecord | None,
) -> bool:
    if not selected or cell_key(source_line) in selected:
        return True
    return model is not None and bool(selected & {
        model.model_id, cell_key(model.cell_line_name), model.cellosaurus_id,
    })


def _read_prism(
    source: PrismInput, drugs: set[str], models: dict[str, DepMapModelRecord], lines: set[str],
) -> list[dict[str, Any]]:
    matching: dict[str, tuple[str, str, str, float]] = {}
    with _csv_rows(source.treatments, "column_name", "broad_id", "name", "screen_id", "dose") as rows:
        for row in rows:
            if compound_key(row["name"]) not in drugs:
                continue
            dose = _number(row["dose"])
            if dose is None or dose <= 0:
                continue
            column = row["column_name"]
            entry = row["name"], row["broad_id"], row["screen_id"], dose
            if column in matching and matching[column] != entry:
                raise ValueError(f"Conflicting PRISM treatment metadata for column {column!r}.")
            matching[column] = entry

    curves = []
    with source.matrix.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, ())
        if len(header) < 2 or len(set(header)) != len(header):
            raise ValueError("The PRISM log-fold-change matrix needs distinct treatment columns.")
        relevant = {idx: matching[col] for idx, col in enumerate(header[1:], 1) if col in matching}
        seen_lines = set()
        for row in reader:
            if not row or _FAILED_STR.search(row[0]):
                continue
            match = _ACH.search(row[0])
            if match is None:
                raise ValueError(f"No ACH model ID in PRISM matrix row {row[0]!r}.")
            ach = match.group(1)
            model = models.get(ach)
            if not _included(lines, row[0], model):
                continue
            if row[0] in seen_lines or len(row) != len(header):
                raise ValueError(f"Duplicate or malformed PRISM matrix row {row[0]!r}.")
            seen_lines.add(row[0])
            points: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
            for idx, (compound, source_id, screen, dose) in relevant.items():
                log_fold = _number(row[idx])
                if log_fold is not None:
                    points[compound, source_id, screen].append({
                        "dose_um": dose, "relative_viability": math.exp2(log_fold),
                        "log2_fold_change": log_fold, "observations": None,
                    })
            for (compound, source_id, screen), values in points.items():
                curves.append({
                    "source": "prism", "release": source.release, "compound": compound,
                    "source_compound_id": source_id, "source_model_id": row[0],
                    "cell_line": model.cell_line_name if model else ach,
                    "cell_line_id": model.cellosaurus_id if model else None,
                    "depmap_model_id": model.model_id if model else None,
                    "assay": "PRISM multiplexed viability", "exposure_hours": None,
                    "screen": screen, "points": sorted(values, key=lambda point: point["dose_um"]),
                })
    return curves


def _read_gdsc(
    source: GdscInput, drugs: set[str], models: dict[str, DepMapModelRecord], lines: set[str],
) -> tuple[list[dict[str, Any]], int]:
    compounds = {}
    with _csv_rows(source.compounds, "DRUG_ID", "DRUG_NAME") as rows:
        for row in rows:
            if compound_key(row["DRUG_NAME"]) in drugs:
                drug_id, name = row["DRUG_ID"], row["DRUG_NAME"]
                if drug_id in compounds and compound_key(compounds[drug_id]) != compound_key(name):
                    raise ValueError(f"Conflicting GDSC compound names for drug ID {drug_id}.")
                compounds[drug_id] = name

    crosswalk: dict[tuple[str, str], set[DepMapModelRecord]] = defaultdict(set)
    for model in models.values():
        if model.sanger_model_id:
            crosswalk["SANGER_MODEL_ID", model.sanger_model_id].add(model)
        if model.cosmic_id:
            crosswalk["COSMIC_ID", model.cosmic_id].add(model)

    # Keep separate source IDs, assay and durations. Every plate contributes one median per dose.
    aggregated: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    seen_plates = set()
    rejected_plates = 0
    with _csv_rows(
        source.wells, "BARCODE", "SCAN_ID", "SANGER_MODEL_ID", "COSMIC_ID",
        "CELL_LINE_NAME", "ASSAY", "DURATION", "POSITION", "TAG", "DRUG_ID", "CONC", "INTENSITY",
    ) as rows:
        for plate, group in groupby(rows, key=lambda row: (row["BARCODE"], row["SCAN_ID"])):
            first = next(group)
            line = first["CELL_LINE_NAME"]
            model_id = first["SANGER_MODEL_ID"]
            cosmic = first["COSMIC_ID"]
            by_sanger = crosswalk.get(("SANGER_MODEL_ID", model_id), set())
            by_cosmic = crosswalk.get(("COSMIC_ID", cosmic), set())
            candidates = by_sanger & by_cosmic if by_sanger and by_cosmic else by_sanger | by_cosmic
            model = next(iter(candidates)) if len(candidates) == 1 else None
            if not _included(lines, line, model):
                continue
            if plate in seen_plates:
                raise ValueError(f"GDSC plate {plate} is not contiguous in the wells CSV.")
            seen_plates.add(plate)
            blank: dict[str, float] = {}
            control: dict[str, float] = {}
            ambiguous_blanks: set[str] = set()
            ambiguous_controls: set[str] = set()
            treatments: dict[str, tuple[str, float, float]] = {}
            ambiguous_wells = set()
            plate_meta = (
                line, model_id, cosmic, first["ASSAY"], first["DURATION"],
            )
            for row in (first, *group):
                row_meta = (
                    row["CELL_LINE_NAME"], row["SANGER_MODEL_ID"], row["COSMIC_ID"],
                    row["ASSAY"], row["DURATION"],
                )
                if row_meta != plate_meta:
                    raise ValueError(f"Conflicting metadata within GDSC plate {plate}.")
                tag = row["TAG"]
                selected = row["DRUG_ID"] in compounds and _SINGLE_TREATMENT.fullmatch(tag)
                if not selected and tag not in {"B", "NC-1"}:
                    continue
                value = _number(row["INTENSITY"])
                if value is None:
                    continue
                position = row["POSITION"]
                if tag == "B":
                    if position in blank and blank[position] != value:
                        ambiguous_blanks.add(position)
                    blank[position] = value
                elif tag == "NC-1":
                    if position in control and control[position] != value:
                        ambiguous_controls.add(position)
                    control[position] = value
                else:
                    dose = _number(row["CONC"])
                    if dose is not None and dose > 0:
                        treatment = row["DRUG_ID"], dose, value
                        if position in treatments and treatments[position] != treatment:
                            ambiguous_wells.add(position)
                        treatments[position] = treatment
            if not treatments:
                continue
            valid_blank = {pos: val for pos, val in blank.items() if pos not in ambiguous_blanks}
            valid_control = {pos: val for pos, val in control.items() if pos not in ambiguous_controls}
            if not valid_blank or not valid_control or set(blank) & set(control):
                rejected_plates += 1
                continue
            low = median(valid_blank.values())
            span = median(valid_control.values()) - low
            if span <= 0:
                rejected_plates += 1
                continue
            plate_values: dict[tuple[str, float], list[float]] = defaultdict(list)
            for position, (drug_id, dose, value) in treatments.items():
                if position not in ambiguous_wells and position not in blank and position not in control:
                    plate_values[drug_id, dose].append((value - low) / span)
            duration = _number(first["DURATION"])
            hours = duration * 24 if duration is not None and duration > 0 else None
            for (drug_id, dose), values in plate_values.items():
                key = drug_id, line, model_id, cosmic, first["ASSAY"], hours, model
                aggregated[key][dose].append(median(values))

    result = []
    for (drug_id, line, model_id, cosmic, assay, hours, model), points in aggregated.items():
        result.append({
            "source": "gdsc2", "release": source.release, "compound": compounds[drug_id],
            "source_compound_id": drug_id, "source_model_id": model_id,
            "cosmic_id": cosmic, "cell_line": line,
            "cell_line_id": model.cellosaurus_id if model else None,
            "depmap_model_id": model.model_id if model else None,
            "assay": assay, "assay_duration_hours": hours, "exposure_hours": None,
            "points": [
                {"dose_um": dose, "relative_viability": median(values), "observations": len(values)}
                for dose, values in sorted(points.items())
            ],
        })
    return result, rejected_plates


def _depmap_context(
    source: DepMapInput, models: dict[str, DepMapModelRecord], ids: set[str], genes: set[str],
) -> dict[str, Any]:
    mutations: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    if source.mutations is not None:
        with _csv_rows(source.mutations, "ModelID", "HugoSymbol", "ProteinChange",
                       "MolecularConsequence", "Hotspot", "LikelyLoF") as rows:
            for row in rows:
                ach, gene = row["ModelID"].strip().upper(), row["HugoSymbol"].strip().upper()
                if ach not in ids or gene not in genes:
                    continue
                variant = {
                    "protein_change": row["ProteinChange"].strip() or None,
                    "consequence": row["MolecularConsequence"].strip() or None,
                    "hotspot": {"true": True, "false": False}.get(row["Hotspot"].strip().lower()),
                    "likely_lof": {"true": True, "false": False}.get(row["LikelyLoF"].strip().lower()),
                }
                if variant not in mutations[ach][gene]:
                    mutations[ach][gene].append(variant)
    effects, ambiguous = {}, {}
    if source.effects is not None:
        effects, ambiguous = load_depmap_gene_effects(source.effects, model_ids=ids, genes=genes)
    return {
        "release": source.release,
        "requested_genes": sorted(genes),
        "ambiguous_gene_effect_columns": ambiguous,
        "models": {
            ach: {
                "cell_line": models[ach].cell_line_name, "cell_line_id": models[ach].cellosaurus_id,
                "lineage": models[ach].oncotree_lineage, "disease": models[ach].oncotree_primary_disease,
                "gene_effects": {gene: effects.get(ach, {}).get(gene) for gene in sorted(genes)},
                "mutations": dict(mutations[ach]),
            }
            for ach in sorted(ids)
        },
    }


def compare_responses(
    drugs: list[str], *, depmap: DepMapInput, prism: PrismInput | None = None,
    gdsc: GdscInput | None = None, cell_lines: list[str] | None = None,
    genes: list[str] | None = None,
) -> dict[str, Any]:
    """Read public source files without merging assays or inferring missing measurements."""
    drug_keys = {compound_key(name) for name in drugs if compound_key(name)}
    if not drug_keys or (prism is None and gdsc is None):
        raise ValueError("Select a drug and provide at least one complete response dataset.")
    requested_genes = {gene.strip().upper() for gene in genes or [] if gene.strip()}
    if (depmap.effects is not None or depmap.mutations is not None) and not requested_genes:
        raise ValueError("Select at least one gene when loading DepMap mutation or dependency data.")
    models = load_depmap_models(depmap.models)
    lines = {cell_key(line) for line in cell_lines or []}
    curves = _read_prism(prism, drug_keys, models, lines) if prism is not None else []
    rejected = 0
    if gdsc is not None:
        gdsc_curves, rejected = _read_gdsc(gdsc, drug_keys, models, lines)
        curves.extend(gdsc_curves)
    curves.sort(key=lambda curve: (
        compound_key(curve["compound"]), curve["cell_line"], curve["source"],
        curve["source_compound_id"], curve["source_model_id"],
    ))
    ids = {curve["depmap_model_id"] for curve in curves if curve["depmap_model_id"] is not None}
    source_files = {
        "depmap_models": depmap.models, "depmap_mutations": depmap.mutations,
        "depmap_effects": depmap.effects,
        "prism_matrix": prism.matrix if prism else None,
        "prism_treatments": prism.treatments if prism else None,
        "gdsc_wells": gdsc.wells if gdsc else None, "gdsc_compounds": gdsc.compounds if gdsc else None,
    }
    return {
        "schema_version": "1.0", "mode": "response", "curves": curves,
        "requested_drugs": sorted(drug_keys), "requested_cell_lines": sorted(lines),
        "sources": {
            name: {"filename": path.name, "sha256": compute_file_sha256(path)}
            for name, path in source_files.items() if path is not None
        },
        "gdsc_plates_without_valid_controls": rejected,
        "depmap": _depmap_context(depmap, models, ids, requested_genes),
    }


def _curve_svg(points: list[dict[str, Any]], bounds: tuple[float, float, float, float]) -> str:
    left, right, low, high = bounds
    baseline_y = 9 + 52 * (high - 1) / (high - low)
    xy = [
        (36 + 176 * (math.log10(point["dose_um"]) - left) / (right - left) if right > left else 124,
         9 + 52 * (high - point["relative_viability"]) / (high - low))
        for point in points
    ]
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy)
    circles = "".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3"><title>'
        f'{point["dose_um"]:g} µM · {point["relative_viability"]:.1%}'
        "</title></circle>" for (x, y), point in zip(xy, points, strict=True)
    )
    return (
        '<svg viewBox="0 0 226 83" role="img" aria-label="Observed viability by dose">'
        '<path d="M36 9v52h176" fill="none" stroke="#a1adb7"/>'
        f'<path d="M36 {baseline_y:.2f}h176" stroke="#a1adb7" stroke-dasharray="3 2"/>'
        f'<text x="1" y="{baseline_y + 3:.2f}">100%</text>'
        f'<polyline points="{polyline}" fill="none" stroke="#146a75" stroke-width="2"/>'
        f'<g fill="#146a75">{circles}</g><text x="36" y="78">{10**left:.3g} µM</text>'
        f'<text x="212" y="78" text-anchor="end">{10**right:.3g} µM</text></svg>'
    )


def response_html(result: dict[str, Any]) -> str:
    """Render a self-contained, script-free report with one row per observed curve."""
    model_context = result["depmap"]["models"]
    by_compound: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for curve in result["curves"]:
        by_compound[compound_key(curve["compound"])].extend(curve["points"])
    bounds = {}
    for compound, points in by_compound.items():
        doses = [math.log10(point["dose_um"]) for point in points]
        viability = [point["relative_viability"] for point in points]
        bounds[compound] = min(doses), max(doses), min(0, *viability), max(1, *viability)
    rows = []
    for curve in result["curves"]:
        context = model_context.get(curve["depmap_model_id"], {})
        effects = ", ".join(
            f"{escape(gene)} {value:+.2f}" if value is not None else f"{escape(gene)} missing"
            for gene, value in context.get("gene_effects", {}).items()
        )
        variants = ", ".join(
            escape(f'{gene} {variant["protein_change"] or variant["consequence"] or "variant"}')
            for gene, items in context.get("mutations", {}).items() for variant in items
        )
        duration = curve.get("assay_duration_hours")
        timing = f"{duration:g} h assay duration" if duration is not None else "Unknown exposure"
        source = escape(f'{curve["source"]} {curve["release"]} · {curve["assay"]}')
        experiment = escape(" · ".join(
            curve[field] for field in ("source_compound_id", "source_model_id", "screen")
            if curve.get(field)
        ))
        observed = ", ".join(
            f'{point["dose_um"]:g} µM {point["relative_viability"]:.1%}' for point in curve["points"]
        )
        chart = _curve_svg(curve["points"], bounds[compound_key(curve["compound"])])
        rows.append(
            f'<tr><th scope="row">{escape(curve["compound"])}</th>'
            f'<td>{escape(curve["cell_line"])}<small>{escape(context.get("disease") or "")}</small></td>'
            f'<td>{source}<small>{timing} · {experiment}</small></td>'
            f'<td>{chart}<small>{observed}</small></td>'
            f'<td>{effects or "—"}<small>{variants or "No variant listed in supplied data"}</small></td></tr>'
        )
    content = "".join(rows) if rows else '<tr><td colspan="5">No matching measured responses.</td></tr>'
    depmap = escape(result["depmap"]["release"])
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>CellScreen measured drug response</title><style>'
        'body{font:16px/1.5 system-ui,sans-serif;color:#172b3a;margin:2rem auto;padding:0 1.25rem;'
        'max-width:1100px}h1{font-size:2rem;letter-spacing:-.03em}p{max-width:70ch}'
        '.table{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:750px}'
        'th,td{text-align:left;vertical-align:top;padding:.8rem;border-bottom:1px solid #ccd9de}'
        'thead{background:#ecf4f6}small{display:block;color:#425963;font-size:.8rem}'
        'svg{display:block;width:218px;max-width:100%}svg text{font-size:10px;fill:#425963}'
        '</style></head><body><main><h1>Measured drug response</h1>'
        '<p>Points show measured responses at each dose on a log concentration axis. '
        'PRISM values are relative viability from log2 fold change. GDSC2 uses blank-corrected '
        'viability relative to same-plate vehicle controls. Each GDSC plate has equal weight. '
        'Curves for the same drug share axes and show exact values below.</p>'
        f'<p>{depmap} context lists gene effects and variant calls for requested genes.</p>'
        '<div class="table"><table><thead><tr><th>Compound</th><th>Cell line</th><th>Assay</th>'
        f'<th>Viability by dose</th><th>DepMap context</th></tr></thead><tbody>{content}</tbody></table>'
        '</div></main></body></html>'
    )


def response_csv(result: dict[str, Any]) -> str:
    """Export one observed point per row for spreadsheets, Python, or R."""
    curve_fields = (
        "source", "release", "compound", "source_compound_id", "cell_line", "cell_line_id",
        "depmap_model_id", "source_model_id", "assay", "assay_duration_hours", "exposure_hours", "screen",
    )
    point_fields = ("dose_um", "relative_viability", "observations", "log2_fold_change")
    lines = [",".join((*curve_fields, *point_fields))]
    for curve in result["curves"]:
        prefix = [spreadsheet_csv_cell(curve.get(field)) for field in curve_fields]
        for point in curve["points"]:
            lines.append(",".join(prefix + [spreadsheet_csv_cell(point.get(field)) for field in point_fields]))
    return "\r\n".join(lines) + "\r\n"

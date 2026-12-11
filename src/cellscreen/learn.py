"""Render a first research exercise from bundled public measurements."""

from __future__ import annotations

import csv

from cellscreen.bundled import resolve_examples_dir

STUDIES = {
    "tahoe": (
        "Tahoe-100M",
        "https://doi.org/10.1016/j.cell.2026.08.035",
        "https://huggingface.co/datasets/tahoebio/Tahoe-100M",
    ),
    "sciplex": (
        "sci-Plex 3",
        "https://doi.org/10.1126/science.aax6234",
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378",
    ),
}


def _select(rows: list[dict[str, str]], field: str, value: str) -> list[dict[str, str]]:
    matching = [row for row in rows if row[field].casefold() == value.strip().casefold()]
    if not matching:
        available = ", ".join(sorted({row[field] for row in rows}))
        label = field.replace("_", " ")
        raise ValueError(f"No bundled result for {label} '{value}'. Choose from {available}.")
    return matching


def render_starter_study(
    cancer: str | None, *, cell_line: str | None, drug: str, gene: str
) -> str:
    with (resolve_examples_dir() / "first-study" / "measurements.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if cancer is None:
        options: dict[str, list[str]] = {}
        for row in rows:
            lines = options.setdefault(row["cancer"], [])
            if row["cell_line"] not in lines:
                lines.append(row["cell_line"])
        menu = ["# Pick a cancer to study", "", "| Cancer | Example cell lines |", "| --- | --- |"]
        menu.extend(f"| {name} | {', '.join(lines)} |" for name, lines in options.items())
        return "\n".join(menu + ["", "Start with `cellscreen learn --cancer lung`."])

    rows = _select(rows, "cancer", cancer.strip().casefold().removesuffix(" cancer"))
    if cell_line:
        rows = _select(rows, "cell_line", cell_line)
    choices = rows
    drug_rows = _select(rows, "drug", drug)
    rows = _select(drug_rows, "gene", gene)
    name, target = rows[0]["drug"], rows[0]["gene"]
    report = [
        f"# How did {name.lower()} change RNA from {target}?",
        "",
        (
            "RNA is a message a cell makes from a gene. These lab studies compared cells that got "
            "a drug with cells that got the same liquid without the drug."
        ),
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["study"], row["dose_um"], row["exposure_hours"], row["preparations"])
        groups.setdefault(key, []).append(row)
    for (study, dose, hours, count), conditions in groups.items():
        title, article, data = STUDIES[study]
        samples = "1 treated sample" if count == "1" else f"{count} separate preparations"
        report.extend([
            "", f"## {title}", "",
            f"The study used {dose} µM for {hours} hours and {samples} per condition.", "",
            "| Cell line | Cancer | RNA after treatment | Change from control |",
            "| --- | --- | --- | ---: |",
        ])
        for row in conditions:
            change = float(row["rna_change"])
            direction = "More" if change > 0 else "Less" if change < 0 else "No change"
            report.append(f"| {row['cell_line']} | {row['cancer']} | {direction} | {change:+.4f} |")
        report.extend(["", f"[Study]({article}) · [Public data]({data})"])

    report.extend([
        "", "## What you can ask next", "",
        (
            "These are changes in normalized RNA. Measuring cell survival takes a separate "
            "experiment. Whether a drug helps people requires clinical evidence."
        ),
        "",
    ])
    context_fields = ("cell_line_id", "study", "dose_um", "exposure_hours", "preparations")
    for row in rows:
        same_context = [
            candidate for candidate in choices
            if all(candidate[field] == row[field] for field in context_fields)
        ]
        genes = sorted({c["gene"] for c in same_context if c["drug"] == name and c["gene"] != target})
        drugs = sorted({c["drug"] for c in same_context if c["gene"] == target and c["drug"] != name})
        options = []
        if genes:
            options.append(f"keep {name} and try another gene ({', '.join(genes)})")
        if drugs:
            options.append(f"keep {target} and try another drug ({', '.join(drugs)})")
        if options:
            report.append(f"- With `--cell-line {row['cell_line']}` in {STUDIES[row['study']][0]}, "
                          + " or ".join(options) + ".")
    return "\n".join(report)

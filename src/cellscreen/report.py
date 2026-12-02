"""Self-contained interactive HTML report generator for CellScreen runs.

Aesthetic: Light scientific-editorial (Swiss lab-notebook clarity) with a standards-compliant
two-state dark-mode toggle (`color-scheme`, `light-dark()` + fallbacks), interactive SVG
perturbation-vs-gene LFC heatmap, interactive per-perturbation volcano/rank-effect plot,
and an accessible sortable/responsive candidate table — 100% offline with zero external CDNs.
"""

from __future__ import annotations

import html
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Any

from cellscreen.constants import DATASET_REGISTRY
from cellscreen.schemas import RunManifest, ScreenResultRecord
from cellscreen.store import RunStore


def _build_report_payload(
    manifest: RunManifest,
    records: list[ScreenResultRecord],
    *,
    max_heatmap_genes: int = 24,
) -> dict[str, Any]:
    """Assemble compact, JSON-serializable data payload embedded in report.html."""
    ok_records = [r for r in records if r.status == "ok"]
    err_records = [r for r in records if r.status != "ok"]
    ok_records.sort(key=lambda r: r.max_abs_lfc, reverse=True)

    # Collect top genes across all completed perturbations for the comparison heatmap
    gene_scores: dict[str, float] = {}
    per_item_lfc: dict[str, dict[str, dict[str, Any]]] = {}

    for rec in ok_records:
        gmap: dict[str, dict[str, Any]] = {}
        for eff in (*rec.top_up, *rec.top_down):
            prev = gmap.get(eff.gene)
            if prev is None or abs(eff.lfc) > abs(prev["lfc"]):
                gmap[eff.gene] = {
                    "gene": eff.gene,
                    "direction": eff.direction,
                    "rank": eff.rank,
                    "control": round(eff.control_expr, 4),
                    "baseline": round(eff.baseline_expr, 4),
                    "predicted": round(eff.predicted_expr, 4),
                    "lfc": round(eff.lfc, 4),
                    "delta": round(eff.residual_delta, 4),
                }
            gene_scores[eff.gene] = max(gene_scores.get(eff.gene, 0.0), abs(eff.lfc))
        per_item_lfc[rec.item_id] = gmap

    heatmap_genes = [
        g for g, _ in sorted(gene_scores.items(), key=lambda kv: kv[1], reverse=True)[:max_heatmap_genes]
    ]

    heatmap_matrix: list[dict[str, Any]] = []
    max_hm_abs = 0.25
    for rec in ok_records[:28]:
        gmap = per_item_lfc.get(rec.item_id, {})
        row_cells = []
        for g in heatmap_genes:
            entry = gmap.get(g)
            val = float(entry["lfc"]) if entry else 0.0
            max_hm_abs = max(max_hm_abs, abs(val))
            row_cells.append(
                {
                    "gene": g,
                    "lfc": round(val, 4),
                    "present": entry is not None,
                    "direction": entry["direction"] if entry else "none",
                    "rank": entry["rank"] if entry else None,
                    "control": entry["control"] if entry else None,
                    "predicted": entry["predicted"] if entry else None,
                }
            )
        heatmap_matrix.append(
            {
                "item_id": rec.item_id,
                "label": rec.label,
                "modality": rec.modality,
                "cells": row_cells,
            }
        )

    items_payload: list[dict[str, Any]] = []
    for rec in ok_records:
        all_effects = list(per_item_lfc.get(rec.item_id, {}).values())
        n_total = max(1, len(all_effects))
        volcano_points = []
        for eff in all_effects:
            # Rank-derived salience score: higher ranks (closer to 0) appear higher on Y-axis
            salience = -math.log10((eff["rank"] + 1.0) / (n_total + 2.0))
            volcano_points.append(
                {
                    **eff,
                    "salience": round(salience, 4),
                }
            )
        items_payload.append(
            {
                "item_id": rec.item_id,
                "label": rec.label,
                "modality": rec.modality,
                "cell_idx": rec.cell_idx,
                "n_up": rec.n_up,
                "n_down": rec.n_down,
                "max_abs_lfc": round(rec.max_abs_lfc, 4),
                "mean_abs_lfc": round(rec.mean_abs_lfc, 4),
                "l2_lfc": round(rec.l2_lfc, 4),
                "latency_ms": round(rec.latency_ms, 1),
                "prompt_tokens": rec.prompt_tokens,
                "completion_tokens": rec.completion_tokens,
                "perturbation_text": rec.perturbation_text,
                "top_up": [e.model_dump() for e in rec.top_up[:12]],
                "top_down": [e.model_dump() for e in rec.top_down[:12]],
                "volcano": volcano_points,
                "metadata": rec.metadata,
            }
        )

    latencies = [r.latency_ms for r in ok_records if r.latency_ms > 0]
    deg_counts = [r.n_up + r.n_down for r in ok_records]
    ds_info = DATASET_REGISTRY.get(manifest.dataset, {})

    return {
        "run_id": manifest.run_id,
        "title": manifest.title,
        "notes": manifest.notes,
        "dataset": manifest.dataset,
        "dataset_label": ds_info.get("label", manifest.dataset),
        "dataset_description": ds_info.get("description", ""),
        "model_id": manifest.model_id,
        "cell_idx": manifest.cell_idx,
        "created_at": manifest.created_at,
        "stats": {
            "total": len(manifest.perturbations),
            "completed": len(ok_records),
            "failed": len(err_records),
            "pending": max(0, len(manifest.perturbations) - len(ok_records) - len(err_records)),
            "median_degs": int(statistics.median(deg_counts)) if deg_counts else 0,
            "max_abs_lfc": round(max((r.max_abs_lfc for r in ok_records), default=0.0), 3),
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        },
        "heatmap": {
            "genes": heatmap_genes,
            "rows": heatmap_matrix,
            "max_abs": round(max_hm_abs, 4),
        },
        "items": items_payload,
        "errors": [
            {
                "item_id": r.item_id,
                "label": r.label,
                "modality": r.modality,
                "error": r.error or "Unknown error",
            }
            for r in err_records
        ],
    }


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def _render_table_rows_html(items: list[dict[str, Any]]) -> str:
    """Render semantic server-side HTML table rows so the report is readable even without JS."""
    if not items:
        return (
            '<tr><td colspan="8" class="empty-cell">'
            "No completed perturbations yet. Run <code>cellscreen run &lt;run_dir&gt;</code> to populate results."
            "</td></tr>"
        )
    parts: list[str] = []
    for idx, item in enumerate(items):
        top_u = ", ".join(g["gene"] for g in item["top_up"][:3]) or "—"
        top_d = ", ".join(g["gene"] for g in item["top_down"][:3]) or "—"
        selected_cls = " is-selected" if idx == 0 else ""
        parts.append(
            f'<tr class="cand-row{selected_cls}" data-item-id="{html.escape(item["item_id"])}" '
            f'data-modality="{html.escape(item["modality"])}" '
            f'data-search="{html.escape((item["label"] + " " + top_u + " " + top_d + " " + item["modality"]).lower())}">'
            f'<th scope="row">'
            f'<button type="button" class="row-select-btn" data-select-id="{html.escape(item["item_id"])}">'
            f'{html.escape(item["label"])}</button></th>'
            f'<td><span class="badge badge-{html.escape(item["modality"])}">{html.escape(item["modality"].replace("_", " "))}</span></td>'
            f'<td class="num up-text" data-value="{item["n_up"]}">+{item["n_up"]}</td>'
            f'<td class="num down-text" data-value="{item["n_down"]}">−{item["n_down"]}</td>'
            f'<td class="num strong-num" data-value="{item["max_abs_lfc"]}">{item["max_abs_lfc"]:.3f}</td>'
            f'<td class="num" data-value="{item["l2_lfc"]}">{item["l2_lfc"]:.3f}</td>'
            f'<td class="num muted-text" data-value="{item["latency_ms"]}">{item["latency_ms"] / 1000:.0f}</td>'
            f'<td class="gene-preview"><span class="up-text">↑ {html.escape(top_u)}</span> '
            f'<span class="sep">·</span> <span class="down-text">↓ {html.escape(top_d)}</span></td>'
            f"</tr>"
        )
    return "\n".join(parts)


def render_report_html(manifest: RunManifest, records: list[ScreenResultRecord]) -> str:
    """Render the complete standalone interactive HTML report string."""
    payload = _build_report_payload(manifest, records)
    stats = payload["stats"]
    rows_html = _render_table_rows_html(payload["items"])
    data_json = _safe_json_for_script(payload)

    title_esc = html.escape(manifest.title)
    run_id_esc = html.escape(manifest.run_id)
    dataset_label_esc = html.escape(payload["dataset_label"])
    dataset_esc = html.escape(manifest.dataset)
    model_esc = html.escape(manifest.model_id)
    notes_esc = html.escape(manifest.notes)

    modalities = sorted({i["modality"] for i in payload["items"]})
    mod_options = "\n".join(
        f'<option value="{html.escape(m)}">{html.escape(m.replace("_", " ").title())}</option>'
        for m in modalities
    )
    item_options = "\n".join(
        f'<option value="{html.escape(i["item_id"])}">{html.escape(i["label"])}</option>'
        for i in payload["items"]
    )

    error_section = ""
    if payload["errors"]:
        err_items = "\n".join(
            f'<li><strong>{html.escape(e["label"])}</strong> '
            f'<code>({html.escape(e["item_id"])})</code>: {html.escape(e["error"])}</li>'
            for e in payload["errors"]
        )
        error_section = f"""
      <section class="panel error-panel" aria-labelledby="errors-heading">
        <div class="panel-head">
          <h2 id="errors-heading">Failed Perturbations ({len(payload["errors"])})</h2>
          <span class="mono-note">Re-run with <code>cellscreen run &lt;run_dir&gt; --retry-errors</code></span>
        </div>
        <ul class="error-list">{err_items}</ul>
      </section>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <script>
    try {{
      var savedScheme = localStorage.getItem("cellscreen-color-scheme");
      document.querySelector('meta[name="color-scheme"]').content = savedScheme ?? "light dark";
    }} catch (e) {{}}
  </script>
  <title>{title_esc} · CellScreen Report</title>
  <style>
    :root {{
      /* Scientific-Editorial Light & Dark Palette Tokens */
      --bg-light: #fafaf7;
      --bg-dark: #111317;
      --surface-light: #ffffff;
      --surface-dark: #181b21;
      --surface-alt-light: #f2f2ec;
      --surface-alt-dark: #1f232b;
      --ink-light: #16181d;
      --ink-dark: #edeff3;
      --ink-muted-light: #5a606c;
      --ink-muted-dark: #9ba3b2;
      --rule-light: #e2e2da;
      --rule-dark: #2c313c;
      --accent-light: #0f6b6e;
      --accent-dark: #4ec4c8;
      --up-light: #c4432b;
      --up-dark: #f07b67;
      --down-light: #255ba8;
      --down-dark: #6ba5f2;
      --warn-light: #9a5b13;
      --warn-dark: #ebb35c;

      /* Fallback defaults (light) for browsers without light-dark() */
      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface-alt: var(--surface-alt-light);
      --ink: var(--ink-light);
      --ink-muted: var(--ink-muted-light);
      --rule: var(--rule-light);
      --accent: var(--accent-light);
      --up: var(--up-light);
      --down: var(--down-light);
      --warn: var(--warn-light);

      @media (prefers-color-scheme: dark) {{
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface-alt: var(--surface-alt-dark);
        --ink: var(--ink-dark);
        --ink-muted: var(--ink-muted-dark);
        --rule: var(--rule-dark);
        --accent: var(--accent-dark);
        --up: var(--up-dark);
        --down: var(--down-dark);
        --warn: var(--warn-dark);
      }}

      @supports (color: light-dark(white, black)) {{
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
        --ink: light-dark(var(--ink-light), var(--ink-dark));
        --ink-muted: light-dark(var(--ink-muted-light), var(--ink-muted-dark));
        --rule: light-dark(var(--rule-light), var(--rule-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --up: light-dark(var(--up-light), var(--up-dark));
        --down: light-dark(var(--down-light), var(--down-dark));
        --warn: light-dark(var(--warn-light), var(--warn-dark));
      }}

      color-scheme: light dark;
      accent-color: var(--accent);

      --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Helvetica, Arial, sans-serif;
      --font-serif: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
      --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
      --radius: 10px;
    }}

    :root:has(> head > meta[name="color-scheme"][content="dark"]) {{
      color-scheme: dark;
    }}
    :root:has(> head > meta[name="color-scheme"][content="light"]) {{
      color-scheme: light;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 14.5px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}

    .sr-only {{
      position: absolute;
      width: 1px;
      height: 1px;
      clip-path: inset(50%);
      overflow: hidden;
      white-space: nowrap;
    }}

    .shell {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 28px 24px 64px;
    }}

    /* Editorial Masthead */
    .masthead {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      padding-bottom: 20px;
      border-bottom: 1.5px solid var(--ink);
      margin-bottom: 22px;
    }}

    .kicker {{
      font-family: var(--font-mono);
      font-size: 11px;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 6px;
    }}

    .masthead h1 {{
      margin: 0 0 6px;
      font-family: var(--font-serif);
      font-size: clamp(1.6rem, 2.6vw, 2.2rem);
      font-weight: 600;
      letter-spacing: -0.02em;
      line-height: 1.18;
    }}

    .subtitle {{
      margin: 0;
      color: var(--ink-muted);
      max-width: 72ch;
    }}

    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px 18px;
      margin-top: 10px;
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--ink-muted);
    }}
    .meta-strip strong {{ color: var(--ink); font-weight: 600; }}

    .toolbar {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}

    .btn {{
      appearance: none;
      border: 1px solid var(--rule);
      background: var(--surface);
      color: var(--ink);
      padding: 7px 12px;
      border-radius: 7px;
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      min-height: 34px;
      transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .btn:hover {{ border-color: var(--accent); }}
    .btn:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

    /* Two-state theme toggle icons driven by CSS scheme state */
    .theme-opt-dark {{ display: inline-flex; align-items: center; gap: 6px; }}
    .theme-opt-light {{ display: none; align-items: center; gap: 6px; }}

    @media (prefers-color-scheme: dark) {{
      :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-opt-dark {{ display: none; }}
      :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-opt-light {{ display: inline-flex; }}
    }}
    :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-opt-dark {{ display: none; }}
    :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-opt-light {{ display: inline-flex; }}
    :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-opt-dark {{ display: inline-flex; }}
    :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-opt-light {{ display: none; }}

    /* KPI Strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}

    .kpi {{
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: var(--radius);
      padding: 14px 16px;
    }}

    .kpi-label {{
      font-family: var(--font-mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      margin-bottom: 6px;
    }}

    .kpi-value {{
      font-family: var(--font-mono);
      font-size: 1.45rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
    }}
    .kpi-sub {{
      font-size: 12px;
      color: var(--ink-muted);
      margin-top: 4px;
    }}

    /* Panels */
    .viz-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
      gap: 18px;
      margin-bottom: 22px;
    }}

    @media (max-width: 980px) {{
      .viz-grid {{ grid-template-columns: 1fr; }}
    }}

    .panel {{
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: var(--radius);
      padding: 18px 20px;
      margin-bottom: 20px;
    }}
    .viz-grid .panel {{ margin-bottom: 0; }}

    .panel-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--rule);
    }}

    .panel-head h2 {{
      margin: 0;
      font-size: 15px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }}

    .mono-note {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
    }}

    .controls-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}

    input[type="search"], select {{
      background: var(--surface-alt);
      color: var(--ink);
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 6px 10px;
      font-family: var(--font-sans);
      font-size: 13px;
      min-height: 32px;
    }}

    .chart-box {{
      position: relative;
      width: 100%;
      overflow-x: auto;
    }}

    svg.chart-svg {{
      display: block;
      width: 100%;
      height: auto;
      font-family: var(--font-mono);
    }}

    .legend-bar {{
      display: flex;
      align-items: center;
      gap: 14px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
      margin-top: 8px;
      flex-wrap: wrap;
    }}
    .swatch {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 4px;
      vertical-align: -1px;
    }}

    /* Inspector */
    .inspector-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 12px;
    }}
    @media (max-width: 720px) {{
      .inspector-grid {{ grid-template-columns: 1fr; }}
    }}

    .pert-pre {{
      margin: 0 0 12px;
      padding: 10px 12px;
      background: var(--surface-alt);
      border: 1px solid var(--rule);
      border-radius: 6px;
      font-family: var(--font-mono);
      font-size: 12px;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 110px;
      overflow: auto;
    }}

    .gene-list {{
      list-style: none;
      margin: 0;
      padding: 0;
      display: grid;
      gap: 6px;
    }}
    .gene-row {{
      display: grid;
      grid-template-columns: 82px 1fr 68px;
      align-items: center;
      gap: 8px;
      font-family: var(--font-mono);
      font-size: 12px;
    }}
    .gene-bar-track {{
      height: 8px;
      background: var(--surface-alt);
      border-radius: 4px;
      overflow: hidden;
    }}
    .gene-bar-fill {{
      height: 100%;
      border-radius: 4px;
    }}
    .gene-bar-fill.up {{ background: var(--up); }}
    .gene-bar-fill.down {{ background: var(--down); }}

    /* Responsive Sortable Data Table (Modern Web Guidance) */
    .table-wrapper {{
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(560px, 75vh);
      container-type: inline-size;
      border: 1px solid var(--rule);
      border-radius: 8px;
    }}
    .table-wrapper:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }}

    table.screen-table {{
      width: 100%;
      min-inline-size: 760px;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 13.5px;
    }}

    table.screen-table caption {{
      text-align: left;
      padding: 10px 14px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
      border-bottom: 1px solid var(--rule);
      background: var(--surface-alt);
    }}

    table.screen-table thead {{
      position: sticky;
      inset-block-start: 0;
      z-index: 2;
      background: var(--surface-alt);
    }}

    table.screen-table th,
    table.screen-table td {{
      padding: 9px 12px;
      border-bottom: 1px solid var(--rule);
      text-align: left;
      vertical-align: middle;
    }}

    table.screen-table thead th {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-muted);
      font-weight: 600;
      white-space: nowrap;
    }}

    table.screen-table thead th:has(> button) {{
      padding: 0;
    }}

    table.screen-table thead th > button {{
      appearance: none;
      background: transparent;
      border: 0;
      color: inherit;
      font: inherit;
      text-transform: inherit;
      letter-spacing: inherit;
      width: 100%;
      min-height: 36px;
      padding: 9px 12px;
      text-align: left;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }}
    table.screen-table thead th > button:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: -2px;
    }}

    .sort-icon::after {{
      content: "⇅";
      opacity: 0.38;
      font-size: 11px;
    }}
    th[aria-sort="ascending"] .sort-icon::after {{
      content: "▲";
      opacity: 1;
      color: var(--accent);
    }}
    th[aria-sort="descending"] .sort-icon::after {{
      content: "▼";
      opacity: 1;
      color: var(--accent);
    }}

    table.screen-table tbody th {{
      position: sticky;
      inset-inline-start: 0;
      background: var(--surface);
      font-weight: 600;
      z-index: 1;
    }}

    table.screen-table tbody tr {{
      view-transition-name: match-element;
    }}

    table.screen-table tbody tr:hover td,
    table.screen-table tbody tr:hover th {{
      background: var(--surface-alt);
    }}

    table.screen-table tbody tr.is-selected th,
    table.screen-table tbody tr.is-selected td {{
      background: color-mix(in srgb, var(--accent) 10%, var(--surface));
    }}

    .row-select-btn {{
      appearance: none;
      background: transparent;
      border: 0;
      color: var(--ink);
      font: inherit;
      font-weight: 600;
      cursor: pointer;
      padding: 2px 0;
      text-align: left;
    }}
    .row-select-btn:hover {{ color: var(--accent); text-decoration: underline; }}

    .num {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      text-align: right;
    }}
    .strong-num {{ font-weight: 600; }}
    .up-text {{ color: var(--up); }}
    .down-text {{ color: var(--down); }}
    .muted-text {{ color: var(--ink-muted); }}
    .sep {{ color: var(--rule); margin: 0 4px; }}
    .gene-preview {{ font-family: var(--font-mono); font-size: 12px; white-space: nowrap; }}
    .empty-cell {{ padding: 24px; text-align: center; color: var(--ink-muted); }}

    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-family: var(--font-mono);
      font-size: 11px;
      border: 1px solid var(--rule);
      background: var(--surface-alt);
      white-space: nowrap;
    }}

    .tooltip {{
      position: fixed;
      pointer-events: none;
      z-index: 40;
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--ink);
      border-radius: 6px;
      padding: 7px 10px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      line-height: 1.4;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
      opacity: 0;
      transition: opacity 0.1s ease;
      max-width: 260px;
    }}
    .tooltip.visible {{ opacity: 1; }}

    .error-panel {{ border-color: var(--up); }}
    .error-list {{ margin: 0; padding-left: 18px; font-family: var(--font-mono); font-size: 12px; }}

    .footer {{
      margin-top: 28px;
      padding-top: 14px;
      border-top: 1px solid var(--rule);
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }}

    @media (prefers-reduced-motion: reduce) {{
      ::view-transition-group(*),
      ::view-transition-old(*),
      ::view-transition-new(*) {{
        animation: none;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <header class="masthead">
      <div>
        <div class="kicker">CellScreen · CellGemma E4B</div>
        <h1>{title_esc}</h1>
        {f'<p class="subtitle">{notes_esc}</p>' if notes_esc else ''}
        <div class="meta-strip">
          <span>Run: <strong>{run_id_esc}</strong></span>
          <span>Decoder: <strong>{dataset_label_esc}</strong> (<code>{dataset_esc}</code>)</span>
          <span>Control Cell: <strong>#{manifest.cell_idx}</strong></span>
          <span>Model: <strong>{model_esc}</strong></span>
        </div>
      </div>
      <div class="toolbar">
        <button type="button" class="btn" id="export-csv-btn">Export CSV</button>
        <button type="button" class="btn" id="export-json-btn">Export JSON</button>
        <button type="button" class="btn" id="theme-toggle-btn" aria-label="Toggle color theme">
          <span class="theme-opt-dark">◐ Dark</span>
          <span class="theme-opt-light">☀ Light</span>
        </button>
      </div>
    </header>

    <section class="kpi-grid" aria-label="Screen summary metrics">
      <div class="kpi">
        <div class="kpi-label">Perturbations</div>
        <div class="kpi-value">{stats["completed"]} / {stats["total"]}</div>
        <div class="kpi-sub">{stats["pending"]} pending · {stats["failed"]} failed</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Strongest Max |LFC|</div>
        <div class="kpi-value">{stats["max_abs_lfc"]:.3f}</div>
        <div class="kpi-sub">Stage-2 ExpressionDecoder</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Median Residual DEGs</div>
        <div class="kpi-value">{stats["median_degs"]}</div>
        <div class="kpi-sub">+GENE / −GENE per condition</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Mean Latency</div>
        <div class="kpi-value">{stats["mean_latency_ms"] / 1000:.0f} s</div>
        <div class="kpi-sub">Per perturbation, including queueing</div>
      </div>
    </section>

    <div class="viz-grid">
      <section class="panel" aria-labelledby="volcano-heading">
        <div class="panel-head">
          <h2 id="volcano-heading">Transcriptional Shift Profile (Volcano / Rank Salience)</h2>
          <div class="controls-row">
            <label for="pert-select" class="sr-only">Select perturbation</label>
            <select id="pert-select">{item_options}</select>
          </div>
        </div>
        <div class="chart-box" id="volcano-container"></div>
        <div class="legend-bar">
          <span><span class="swatch" style="background: var(--up);"></span>Upregulated (+GENE)</span>
          <span><span class="swatch" style="background: var(--down);"></span>Downregulated (−GENE)</span>
          <span>Y-axis: rank salience <code>−log10((rank+1)/(N+2))</code></span>
        </div>
      </section>

      <section class="panel" aria-labelledby="inspector-heading">
        <div class="panel-head">
          <h2 id="inspector-heading">Selected Perturbation Inspector</h2>
          <span class="mono-note" id="inspector-meta"></span>
        </div>
        <pre class="pert-pre" id="inspector-prompt"></pre>
        <div class="inspector-grid">
          <div>
            <div class="kpi-label up-text">Top Upregulated (LFC)</div>
            <ul class="gene-list" id="inspector-up"></ul>
          </div>
          <div>
            <div class="kpi-label down-text">Top Downregulated (LFC)</div>
            <ul class="gene-list" id="inspector-down"></ul>
          </div>
        </div>
      </section>
    </div>

    <section class="panel" aria-labelledby="heatmap-heading">
      <div class="panel-head">
        <h2 id="heatmap-heading">Cross-Perturbation LFC Comparison Matrix (Top Variable Genes)</h2>
        <span class="mono-note">Click any row to inspect its volcano profile</span>
      </div>
      <div class="chart-box" id="heatmap-container"></div>
      <div class="legend-bar">
        <span><span class="swatch" style="background: var(--down);"></span>Negative LFC (repressed)</span>
        <span><span class="swatch" style="background: var(--surface-alt); border: 1px solid var(--rule);"></span>0 / unchanged</span>
        <span><span class="swatch" style="background: var(--up);"></span>Positive LFC (induced)</span>
      </div>
    </section>

    <section class="panel" aria-labelledby="table-heading">
      <div class="panel-head">
        <h2 id="table-heading">Candidate Perturbations</h2>
        <div class="controls-row">
          <label for="table-search" class="sr-only">Filter perturbations or genes</label>
          <input type="search" id="table-search" placeholder="Filter label or gene…">
          <label for="modality-filter" class="sr-only">Filter modality</label>
          <select id="modality-filter">
            <option value="">All modalities</option>
            {mod_options}
          </select>
        </div>
      </div>
      <div class="sr-only" role="status" id="sort-status"></div>
      <div tabindex="0" role="region" aria-labelledby="candidates-caption" class="table-wrapper">
        <table class="screen-table" id="candidates-table">
          <caption id="candidates-caption">
            Stateless CellScreen results reconstructed via {dataset_label_esc} ExpressionDecoder. Click headers to sort or any row to inspect.
          </caption>
          <thead>
            <tr>
              <th scope="col" data-type="string">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  Perturbation <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="string">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  Modality <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  +DEGs <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  −DEGs <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number" aria-sort="descending">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  Max |LFC| <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  L2 LFC <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  Latency (s) <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col">Top Residual Genes</th>
            </tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>
      </div>
    </section>

    {error_section}

    <footer class="footer">
      <span>Generated deterministically from stateless run files (<code>manifest.json</code> + <code>results.jsonl</code>).</span>
      <span>Research use only — validate predictions experimentally.</span>
    </footer>
  </div>

  <div class="tooltip" id="chart-tooltip" role="tooltip"></div>

  <script id="cellscreen-data" type="application/json">{data_json}</script>
  <script>
  (() => {{
    const DATA = JSON.parse(document.getElementById("cellscreen-data").textContent);
    const STORAGE_KEY = "cellscreen-color-scheme";
    const metaScheme = document.querySelector('meta[name="color-scheme"]');
    const tooltip = document.getElementById("chart-tooltip");

    // --- 1. Modern Web Guidance Two-State Dark Mode Toggle ---
    const mqDark = window.matchMedia("(prefers-color-scheme: dark)");
    function getStoredScheme() {{
      try {{ return localStorage.getItem(STORAGE_KEY); }} catch {{ return null; }}
    }}
    function setStoredScheme(val) {{
      try {{
        if (val === null) localStorage.removeItem(STORAGE_KEY);
        else localStorage.setItem(STORAGE_KEY, val);
      }} catch {{}}
    }}
    function currentRenderedScheme() {{
      const stored = getStoredScheme();
      if (stored === "light" || stored === "dark") return stored;
      return mqDark.matches ? "dark" : "light";
    }}
    document.getElementById("theme-toggle-btn").addEventListener("click", () => {{
      const rendered = currentRenderedScheme();
      const target = rendered === "dark" ? "light" : "dark";
      const sys = mqDark.matches ? "dark" : "light";
      if (target === sys) {{
        setStoredScheme(null);
        metaScheme.content = "light dark";
      }} else {{
        setStoredScheme(target);
        metaScheme.content = target;
      }}
      renderHeatmap();
      if (selectedId) renderVolcano(selectedId);
    }});
    window.addEventListener("storage", (e) => {{
      if (e.key === STORAGE_KEY) {{
        metaScheme.content = e.newValue ?? "light dark";
      }}
    }});

    // --- 2. Tooltip helpers ---
    // Escape run data (user-supplied labels and ids, gene names) before inserting it as HTML.
    const esc = (value) => String(value).replace(/[&<>"']/g, (ch) => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}})[ch]);

    function showTip(evt, htmlContent) {{
      tooltip.innerHTML = htmlContent;
      tooltip.classList.add("visible");
      const pad = 14;
      const x = Math.min(window.innerWidth - 270, evt.clientX + pad);
      const y = Math.min(window.innerHeight - 110, evt.clientY + pad);
      tooltip.style.left = Math.max(8, x) + "px";
      tooltip.style.top = Math.max(8, y) + "px";
    }}
    function hideTip() {{ tooltip.classList.remove("visible"); }}

    // --- 3. SVG Volcano / Rank-Salience Plot ---
    function renderVolcano(itemId) {{
      const box = document.getElementById("volcano-container");
      const item = DATA.items.find((i) => i.item_id === itemId);
      if (!item || !item.volcano.length) {{
        box.innerHTML = '<p class="mono-note">No reconstructed residual genes for this perturbation.</p>';
        return;
      }}
      const W = 620, H = 320;
      const M = {{ top: 20, right: 24, bottom: 38, left: 48 }};
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;

      const maxAbsX = Math.max(0.5, ...item.volcano.map((p) => Math.abs(p.lfc))) * 1.12;
      const maxY = Math.max(1.0, ...item.volcano.map((p) => p.salience)) * 1.12;

      const sx = (v) => M.left + ((v + maxAbsX) / (2 * maxAbsX)) * pw;
      const sy = (v) => M.top + ph - (v / maxY) * ph;

      const zeroX = sx(0);
      const ticksX = [-maxAbsX * 0.75, -maxAbsX * 0.375, 0, maxAbsX * 0.375, maxAbsX * 0.75];
      const gridLines = ticksX.map((t) =>
        `<line x1="${{sx(t).toFixed(1)}}" y1="${{M.top}}" x2="${{sx(t).toFixed(1)}}" y2="${{M.top + ph}}" stroke="var(--rule)" stroke-dasharray="${{t === 0 ? '' : '3 3'}}" stroke-width="${{t === 0 ? 1.4 : 1}}" />` +
        `<text x="${{sx(t).toFixed(1)}}" y="${{H - 14}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10">${{t.toFixed(2)}}</text>`
      ).join("");

      const topLabeled = new Set([
        ...item.top_up.slice(0, 5).map((g) => g.gene),
        ...item.top_down.slice(0, 5).map((g) => g.gene),
      ]);

      const dots = item.volcano.map((p, idx) => {{
        const cx = sx(p.lfc).toFixed(1);
        const cy = sy(p.salience).toFixed(1);
        const fill = p.direction === "up" ? "var(--up)" : "var(--down)";
        const r = topLabeled.has(p.gene) ? 5 : 3.6;
        return `<circle class="v-dot" data-idx="${{idx}}" cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{fill}}" fill-opacity="0.82" stroke="var(--surface)" stroke-width="1" style="cursor:pointer" />`;
      }}).join("");

      const labels = item.volcano.filter((p) => topLabeled.has(p.gene)).map((p) => {{
        const cx = sx(p.lfc);
        const cy = sy(p.salience);
        const dx = p.lfc >= 0 ? 7 : -7;
        const anchor = p.lfc >= 0 ? "start" : "end";
        return `<text x="${{(cx + dx).toFixed(1)}}" y="${{(cy + 3).toFixed(1)}}" text-anchor="${{anchor}}" fill="var(--ink)" font-size="10.5" font-weight="600">${{esc(p.gene)}}</text>`;
      }}).join("");

      box.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Volcano plot for ${{esc(item.label)}}">
          ${{gridLines}}
          <line x1="${{M.left}}" y1="${{M.top + ph}}" x2="${{M.left + pw}}" y2="${{M.top + ph}}" stroke="var(--ink-muted)" stroke-width="1" />
          <line x1="${{M.left}}" y1="${{M.top}}" x2="${{M.left}}" y2="${{M.top + ph}}" stroke="var(--ink-muted)" stroke-width="1" />
          <text x="${{(M.left + pw / 2).toFixed(1)}}" y="${{H - 2}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10.5">Predicted Log-Fold Change (LFC)</text>
          <text x="14" y="${{(M.top + ph / 2).toFixed(1)}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10.5" transform="rotate(-90 14 ${{(M.top + ph / 2).toFixed(1)}})">Rank Salience</text>
          ${{dots}}
          ${{labels}}
        </svg>`;

      box.querySelectorAll(".v-dot").forEach((el) => {{
        el.addEventListener("mousemove", (ev) => {{
          const p = item.volcano[Number(el.dataset.idx)];
          showTip(ev, `<strong>${{esc(p.gene)}}</strong> (${{p.direction.toUpperCase()}} #${{p.rank + 1}})<br>LFC: ${{p.lfc >= 0 ? '+' : ''}}${{p.lfc.toFixed(4)}}<br>Expr: ${{p.control.toFixed(3)}} → ${{p.predicted.toFixed(3)}}`);
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }}

    // --- 4. Selected Perturbation Inspector ---
    function renderInspector(itemId) {{
      const item = DATA.items.find((i) => i.item_id === itemId);
      const metaEl = document.getElementById("inspector-meta");
      const promptEl = document.getElementById("inspector-prompt");
      const upEl = document.getElementById("inspector-up");
      const downEl = document.getElementById("inspector-down");
      if (!item) {{
        metaEl.textContent = "—";
        promptEl.textContent = "No completed perturbations available.";
        upEl.innerHTML = "";
        downEl.innerHTML = "";
        return;
      }}
      metaEl.textContent = `${{item.modality}} · +${{item.n_up}} / −${{item.n_down}} DEGs · ${{(item.latency_ms / 1000).toFixed(0)}} s`;
      promptEl.textContent = item.perturbation_text || item.label;

      const maxMag = Math.max(0.1, item.max_abs_lfc);
      const mkList = (arr, cls) => arr.length ? arr.slice(0, 8).map((g) => {{
        const pct = Math.min(100, (Math.abs(g.lfc) / maxMag) * 100).toFixed(1);
        return `<li class="gene-row"><span>${{esc(g.gene)}}</span><span class="gene-bar-track"><span class="gene-bar-fill ${{cls}}" style="width:${{pct}}%"></span></span><span class="num ${{cls}}-text">${{g.lfc >= 0 ? '+' : ''}}${{g.lfc.toFixed(3)}}</span></li>`;
      }}).join("") : '<li class="mono-note">None</li>';

      upEl.innerHTML = mkList(item.top_up, "up");
      downEl.innerHTML = mkList(item.top_down, "down");
    }}

    // --- 5. SVG Cross-Perturbation LFC Heatmap ---
    function renderHeatmap() {{
      const box = document.getElementById("heatmap-container");
      const hm = DATA.heatmap;
      if (!hm.genes.length || !hm.rows.length) {{
        box.innerHTML = '<p class="mono-note">Run at least one perturbation to render the LFC comparison matrix.</p>';
        return;
      }}
      const labelW = 190;
      const cellW = 38;
      const cellH = 26;
      const topPad = 68;
      const W = Math.max(580, labelW + hm.genes.length * cellW + 24);
      const H = topPad + hm.rows.length * cellH + 16;

      const colHeaders = hm.genes.map((g, ci) => {{
        const x = labelW + ci * cellW + cellW / 2;
        return `<text x="${{x}}" y="${{topPad - 8}}" text-anchor="start" fill="var(--ink-muted)" font-size="10.5" transform="rotate(-48 ${{x}} ${{topPad - 8}})">${{esc(g)}}</text>`;
      }}).join("");

      const rowsSvg = hm.rows.map((row, ri) => {{
        const y = topPad + ri * cellH;
        const lbl = row.label.length > 24 ? row.label.slice(0, 23) + "…" : row.label;
        const cells = row.cells.map((c, ci) => {{
          const x = labelW + ci * cellW;
          const intensity = Math.min(1, Math.abs(c.lfc) / Math.max(0.05, hm.max_abs));
          const fill = !c.present ? "var(--surface-alt)" : (c.lfc >= 0 ? "var(--up)" : "var(--down)");
          const opacity = !c.present ? 0.55 : (0.14 + 0.86 * intensity).toFixed(2);
          return `<rect class="hm-cell" data-ri="${{ri}}" data-ci="${{ci}}" x="${{x + 1}}" y="${{y + 1}}" width="${{cellW - 2}}" height="${{cellH - 2}}" rx="3" fill="${{fill}}" fill-opacity="${{opacity}}" style="cursor:pointer" />`;
        }}).join("");
        return `<g class="hm-row" data-item-id="${{esc(row.item_id)}}"><text x="${{labelW - 10}}" y="${{y + cellH / 2 + 4}}" text-anchor="end" fill="var(--ink)" font-size="11.5" style="cursor:pointer">${{esc(lbl)}}</text>${{cells}}</g>`;
      }}).join("");

      box.innerHTML = `<svg class="chart-svg" style="min-width:${{W}}px" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Perturbation by gene LFC heatmap">${{colHeaders}}${{rowsSvg}}</svg>`;

      box.querySelectorAll(".hm-cell").forEach((el) => {{
        el.addEventListener("mousemove", (ev) => {{
          const row = hm.rows[Number(el.dataset.ri)];
          const c = row.cells[Number(el.dataset.ci)];
          const detail = c.present
            ? `LFC: ${{c.lfc >= 0 ? '+' : ''}}${{c.lfc.toFixed(4)}} (${{c.direction.toUpperCase()}} #${{c.rank + 1}})`
            : "Not in top residual DEGs";
          showTip(ev, `<strong>${{esc(row.label)}}</strong><br>Gene: <strong>${{esc(c.gene)}}</strong><br>${{detail}}`);
        }});
        el.addEventListener("mouseleave", hideTip);
        el.addEventListener("click", () => {{
          const row = hm.rows[Number(el.dataset.ri)];
          selectPerturbation(row.item_id);
        }});
      }});
      box.querySelectorAll(".hm-row text").forEach((el) => {{
        el.addEventListener("click", () => selectPerturbation(el.parentElement.dataset.itemId));
      }});
    }}

    // --- 6. Selection Coordination ---
    const pertSelect = document.getElementById("pert-select");
    let selectedId = DATA.items.length ? DATA.items[0].item_id : null;

    function selectPerturbation(itemId) {{
      selectedId = itemId;
      if (pertSelect) pertSelect.value = itemId;
      document.querySelectorAll("tr.cand-row").forEach((tr) => {{
        tr.classList.toggle("is-selected", tr.dataset.itemId === itemId);
      }});
      renderVolcano(itemId);
      renderInspector(itemId);
    }}

    if (pertSelect) {{
      pertSelect.addEventListener("change", () => selectPerturbation(pertSelect.value));
    }}
    document.querySelectorAll(".row-select-btn").forEach((btn) => {{
      btn.addEventListener("click", () => selectPerturbation(btn.dataset.selectId));
    }});

    // --- 7. Modern Web Guidance Sortable Table (invoker commands + fallback) ---
    const table = document.getElementById("candidates-table");
    const tbody = table.tBodies[0];
    const sortStatus = document.getElementById("sort-status");
    const collator = new Intl.Collator(undefined, {{ numeric: true, sensitivity: "base" }});

    function reorderRows(ordered) {{
      const move = (row) => {{
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(row, null);
        else tbody.appendChild(row);
      }};
      if (typeof table.startViewTransition === "function") {{
        table.startViewTransition(() => ordered.forEach(move));
      }} else {{
        ordered.forEach(move);
      }}
    }}

    function sortBy(button) {{
      const th = button.closest("th");
      const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const header of table.tHead.rows[0].cells) header.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", direction);

      const idx = th.cellIndex;
      const type = th.dataset.type || "string";
      const factor = direction === "ascending" ? 1 : -1;
      const rows = [...tbody.querySelectorAll("tr.cand-row")];
      const keyed = rows.map((row) => {{
        const cell = row.cells[idx];
        const raw = cell.dataset.value ?? cell.textContent.trim();
        return {{ row, val: type === "number" ? Number(raw) : raw }};
      }});
      keyed.sort((a, b) => factor * (type === "number" ? a.val - b.val : collator.compare(a.val, b.val)));
      reorderRows(keyed.map((k) => k.row));
      sortStatus.textContent = `Sorted by ${{button.textContent.trim()}}, ${{direction}}, ${{rows.length}} rows`;
    }}

    table.addEventListener("command", (ev) => {{
      if (ev.command === "--sort") sortBy(ev.source);
    }});
    if (!("commandForElement" in HTMLButtonElement.prototype)) {{
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {{
        btn.addEventListener("click", () => sortBy(btn));
      }}
    }}

    // --- 8. Search & Modality Filtering ---
    const searchInput = document.getElementById("table-search");
    const modFilter = document.getElementById("modality-filter");
    function applyFilters() {{
      const q = (searchInput.value || "").trim().toLowerCase();
      const mod = modFilter.value;
      for (const row of tbody.querySelectorAll("tr.cand-row")) {{
        const matchQ = !q || (row.dataset.search || "").includes(q);
        const matchM = !mod || row.dataset.modality === mod;
        row.hidden = !(matchQ && matchM);
      }}
    }}
    searchInput.addEventListener("input", applyFilters);
    modFilter.addEventListener("change", applyFilters);

    // --- 9. Offline CSV / JSON Export ---
    function downloadBlob(filename, content, mime) {{
      const blob = new Blob([content], {{ type: mime }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }}
    document.getElementById("export-json-btn").addEventListener("click", () => {{
      downloadBlob(`${{DATA.run_id}}-summary.json`, JSON.stringify(DATA, null, 2), "application/json");
    }});
    document.getElementById("export-csv-btn").addEventListener("click", () => {{
      const cols = ["item_id", "label", "modality", "n_up", "n_down", "max_abs_lfc", "mean_abs_lfc", "l2_lfc", "latency_ms"];
      const lines = [cols.join(",")];
      for (const item of DATA.items) {{
        lines.push(cols.map((c) => JSON.stringify(item[c] ?? "")).join(","));
      }}
      downloadBlob(`${{DATA.run_id}}-summary.csv`, lines.join("\\n") + "\\n", "text/csv");
    }});

    // Initial render
    renderHeatmap();
    if (selectedId) selectPerturbation(selectedId);
  }})();
  </script>
</body>
</html>
"""


def generate_report(run_dir: str | Path, *, output_path: str | Path | None = None) -> Path:
    """Deterministically generate report.html from a run directory's manifest.json + results.jsonl."""
    store = RunStore(run_dir)
    manifest = store.load_manifest()
    latest = store.load_latest_results()
    ordered_records = [
        latest[spec.item_id] for spec in manifest.perturbations if spec.item_id in latest
    ]
    html_content = render_report_html(manifest, ordered_records)

    target = Path(output_path).expanduser().resolve() if output_path else store.report_path
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".report.", suffix=".html", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(html_content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target

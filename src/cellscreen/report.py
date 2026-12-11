"""Self-contained interactive HTML report generator for CellScreen runs.

Aesthetic: Light scientific-editorial (Swiss lab-notebook clarity) with a standards-compliant
two-state dark-mode toggle (`color-scheme`, `light-dark()` + fallbacks), Python-side NPZ
full-vector contrast toggles (`p - c`, `p - b`, `b - c`), bounded within-sign rank percentiles,
explicit cell missingness states, WS-2 linearly decomposable cancer program panels with an
interactive cross-perturbation Szalai SVG plot, RFC-4180 formula-safe CSV export, and an
accessible sortable/responsive candidate table — 100% offline with zero external CDNs.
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

import numpy as np

from cellscreen.analytics import (
    TRANSLATIONAL_READOUT_NOTE,
    analyze_run,
    cosine_similarity_safe,
)
from cellscreen.constants import DATASET_REGISTRY
from cellscreen.decoder import within_sign_rank_percentile
from cellscreen.prompts import ParsedResidualTokens, parse_residual_genes_detailed
from cellscreen.schemas import (
    RunManifest,
    ScreenResultRecord,
    compute_config_fingerprint,
)
from cellscreen.store import RunStore, decode_gene_array

MAX_REPORT_BYTES_100_ITEMS = 1_500_000

_SCALE_FORMULAS_BY_KEY: dict[str, str] = {
    str(info["expression_scale"]): str(info["scale_formula"])
    for info in DATASET_REGISTRY.values()
    if info.get("expression_scale") and info.get("scale_formula")
}


def _resolve_rank_lookup(
    rec: ScreenResultRecord,
    gene_to_idx: dict[str, int],
    *,
    parse_mode: str,
    collision_policy: str,
) -> tuple[
    dict[str, tuple[str, int | None, int, float | None]],
    set[str],
    ParsedResidualTokens | None,
]:
    """Compute winning (sign, rank, sign_total, rank_percentile) per parsed gene.

    Uses full parsed sign lengths (not truncated top-25 summaries) so rank percentiles
    stay strictly bounded in [0.0, 1.0]. Dual-sign genes dropped under `drop_ambiguous`
    receive `rank=None` and `rank_percentile=None` (rendered as `N/A`).
    """
    if rec.raw_text.strip() or (not rec.up_genes and not rec.down_genes):
        parsed = parse_residual_genes_detailed(
            rec.raw_text,
            gene_to_idx,
            parse_mode=parse_mode,  # type: ignore[arg-type]
        )
        n_up = len(parsed.up)
        n_down = len(parsed.down)
        dual_set = set(parsed.dual_sign_genes)
        lookup: dict[str, tuple[str, int | None, int, float | None]] = {}

        if collision_policy == "legacy_last_write":
            for rank, g in enumerate(parsed.up):
                lookup[g] = ("up", rank, n_up, within_sign_rank_percentile(rank, n_up))
            for rank, g in enumerate(parsed.down):
                lookup[g] = ("down", rank, n_down, within_sign_rank_percentile(rank, n_down))
            return lookup, dual_set, parsed

        for ev in parsed.events:
            if collision_policy == "drop_ambiguous" and ev.gene in dual_set:
                lookup[ev.gene] = ("ambiguous", None, 0, None)
                continue
            if ev.gene in lookup:
                continue
            n_sign = n_up if ev.sign == "up" else n_down
            pct = within_sign_rank_percentile(ev.within_sign_rank, n_sign)
            lookup[ev.gene] = (ev.sign, ev.within_sign_rank, n_sign, pct)
        return lookup, dual_set, parsed

    # Fallback when raw_text is absent (synthetic records): use recorded up_genes / down_genes
    n_up = len(rec.up_genes)
    n_down = len(rec.down_genes)
    dual_set = {g.upper() for g in rec.up_genes} & {g.upper() for g in rec.down_genes}
    lookup = {}
    for rank, g in enumerate(rec.up_genes):
        g_up = g.upper()
        if g_up not in lookup:
            lookup[g_up] = ("up", rank, n_up, within_sign_rank_percentile(rank, n_up))
    for rank, g in enumerate(rec.down_genes):
        g_dn = g.upper()
        if collision_policy == "legacy_last_write" or g_dn not in lookup:
            lookup[g_dn] = ("down", rank, n_down, within_sign_rank_percentile(rank, n_down))
    if collision_policy == "drop_ambiguous":
        for g in dual_set:
            lookup[g] = ("ambiguous", None, 0, None)
    return lookup, dual_set, None


def _build_compact_parse_diagnostics(
    rec: ScreenResultRecord,
    parsed: ParsedResidualTokens | None,
) -> dict[str, Any]:
    """Build compact parse diagnostics from record or reparsed raw_text (including legacy runs)."""
    src: dict[str, Any] = dict(rec.parse_diagnostics) if rec.parse_diagnostics else {}
    if not src and parsed is not None:
        src = parsed.diagnostics_dict()
    if not src:
        return {}
    dual = src.get("dual_sign_genes") or []
    n_up_val = int(src.get("n_up_parsed", src.get("n_up_events", 0)))
    n_down_val = int(src.get("n_down_parsed", src.get("n_down_events", 0)))
    is_empty = bool(src.get("empty_completion", False))
    is_zero_valid = bool(src.get("zero_valid_tokens", False)) and not is_empty
    compact: dict[str, Any] = {
        "raw_token_count": int(src.get("raw_token_count", 0)),
        "n_up_parsed": n_up_val,
        "n_down_parsed": n_down_val,
        "repeated_tokens_ignored": int(src.get("repeated_tokens_ignored", 0)),
        "unknown_token_count": int(src.get("unknown_token_count", 0)),
        "dual_sign_gene_count": int(
            src.get("dual_sign_gene_count", src.get("dual_sign_count", len(dual)))
        ),
        "empty_completion": is_empty,
        "zero_valid_tokens": is_zero_valid,
    }
    if dual:
        compact["dual_sign_sample"] = [str(g) for g in dual[:8]]
    return compact


def _load_item_vector_bundle(
    rec: ScreenResultRecord,
    store: RunStore | None,
    *,
    require_sha256: bool,
    pack_cells: dict[int, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Safely load validated NPZ vectors for one item on the Python side.

    Returns ``(bundle, validation_error)``. When ``store is None``, returns ``(None, None)``.
    """
    if store is None:
        return None, None
    val = store.validate_record_vector(rec, require_sha256=require_sha256)
    if not val.is_valid:
        return None, val.error or "Invalid vector archive"
    vecs = store.load_vectors(rec.item_id, record=rec)
    genes = decode_gene_array(vecs["genes"])
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    ctrl = vecs["ctrl_expr"].astype(np.float32)
    base = vecs["baseline"].astype(np.float32)
    pred = vecs["predicted_expr"].astype(np.float32)
    measured_mask: np.ndarray | None = None
    if pack_cells is not None:
        if rec.cell_idx not in pack_cells:
            return None, f"cell_idx={rec.cell_idx} missing from controls pack"
        ctrl_cell = pack_cells[rec.cell_idx]
        if ctrl_cell.measured_mask is not None:
            m_set = {
                g.upper()
                for g, keep in zip(ctrl_cell.genes, ctrl_cell.measured_mask, strict=True)
                if bool(keep)
            }
            measured_mask = np.asarray([g.upper() in m_set for g in genes], dtype=np.bool_)
    return (
        {
            "genes": genes,
            "gene_to_idx": gene_to_idx,
            "ctrl": ctrl,
            "base": base,
            "pred": pred,
            "p_minus_c": (pred - ctrl).astype(np.float32),
            "p_minus_b": (pred - base).astype(np.float32),
            "b_minus_c": (base - ctrl).astype(np.float32),
            "measured_mask": measured_mask,
            "sha256": val.sha256,
        },
        None,
    )


def _format_scale_display(
    ok_records: list[ScreenResultRecord],
    dataset: str,
) -> tuple[str, str]:
    """Resolve displayed expression scale per record (override or dataset fallback) before deduplicating."""
    ds_info = DATASET_REGISTRY.get(dataset, {})
    default_scale = str(ds_info.get("expression_scale", "unknown"))
    if ok_records:
        resolved_scales = sorted({r.expression_scale or default_scale for r in ok_records})
        formulas = [_SCALE_FORMULAS_BY_KEY.get(s, s) for s in resolved_scales]
        return ", ".join(resolved_scales), "; ".join(formulas)
    return (
        default_scale,
        str(ds_info.get("scale_formula", "assay native scale")),
    )


def _compact_programs_and_meta(
    ok_records: list[ScreenResultRecord],
    analysis_items: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any] | None]]:
    """Hoist shared run-level program metadata out of per-item payloads to stay compact."""
    program_meta: dict[str, Any] = {
        "caveat": TRANSLATIONAL_READOUT_NOTE,
        "overlap_count": 0,
        "overlap_genes": [],
        "signatures": {},
    }
    compact_by_item: dict[str, dict[str, Any] | None] = {}

    sig_keys = ("target", "target_overlap_excluded", "death", "proliferation")
    contrib_keys = set(sig_keys)
    meta_initialized = False

    for rec in ok_records:
        item_an = analysis_items.get(rec.item_id)
        pr = item_an.get("programs") if isinstance(item_an, dict) else None
        if not isinstance(pr, dict):
            compact_by_item[rec.item_id] = None
            continue

        if not meta_initialized:
            meta_initialized = True
            program_meta["caveat"] = str(pr.get("caveat") or TRANSLATIONAL_READOUT_NOTE)
            program_meta["overlap_count"] = int(pr.get("overlap_with_death_prolif_count") or 0)
            program_meta["overlap_genes"] = [
                str(g) for g in (pr.get("overlap_with_death_prolif_genes") or [])
            ]
        for sk in sig_keys:
            if sk not in program_meta["signatures"]:
                sdict = pr.get(sk)
                if isinstance(sdict, dict):
                    program_meta["signatures"][sk] = {
                        "signature_name": str(sdict.get("signature_name") or sk),
                        "signature_size": sdict.get("signature_size", 0),
                        "source_url": str(sdict.get("source_url") or ""),
                        "release": str(sdict.get("release") or ""),
                        "missing_genes": [str(g) for g in (sdict.get("missing_genes") or [])],
                        "resolved_aliases": {
                            str(k): str(v) for k, v in (sdict.get("resolved_aliases") or {}).items()
                        },
                    }

        item_overlap_count = int(pr.get("overlap_with_death_prolif_count") or 0)
        item_overlap_genes = [str(g) for g in (pr.get("overlap_with_death_prolif_genes") or [])]
        item_pr: dict[str, Any] = {
            "l2_model_increment": round(
                float((pr.get("covariates") or {}).get("l2_model_increment") or 0.0), 4
            ),
            "n_degs": int((pr.get("covariates") or {}).get("n_degs") or (rec.n_up + rec.n_down)),
        }
        if item_overlap_count != program_meta["overlap_count"]:
            item_pr["overlap_count"] = item_overlap_count
        if item_overlap_genes != program_meta["overlap_genes"]:
            item_pr["overlap_genes"] = item_overlap_genes
        for sk in sig_keys:
            sdict = pr.get(sk)
            if not isinstance(sdict, dict):
                continue
            entry: dict[str, Any] = {
                "coverage_n": sdict.get("coverage_n", 0),
                "score_total": (
                    round(float(sdict["score_total"]), 5)
                    if sdict.get("score_total") is not None
                    else None
                ),
                "score_model_increment": (
                    round(float(sdict["score_model_increment"]), 5)
                    if sdict.get("score_model_increment") is not None
                    else None
                ),
                "score_baseline_shift": (
                    round(float(sdict["score_baseline_shift"]), 5)
                    if sdict.get("score_baseline_shift") is not None
                    else None
                ),
            }
            # Preserve per-item signature overrides only if they differ from run-level meta
            meta_sig = program_meta["signatures"].get(sk, {})
            if sdict.get("signature_size") != meta_sig.get("signature_size"):
                entry["signature_size"] = sdict.get("signature_size")
            if sdict.get("signature_name") != meta_sig.get("signature_name"):
                entry["signature_name"] = str(sdict.get("signature_name") or sk)
            missing_list = [str(g) for g in (sdict.get("missing_genes") or [])]
            if missing_list != meta_sig.get("missing_genes"):
                entry["missing_genes"] = missing_list
            aliases_dict = {
                str(k): str(v) for k, v in (sdict.get("resolved_aliases") or {}).items()
            }
            if aliases_dict != (meta_sig.get("resolved_aliases") or {}):
                entry["resolved_aliases"] = aliases_dict

            if sk in contrib_keys:
                contribs = sdict.get("top_contributors") or []
                entry["top_contributors"] = [
                    [
                        str(c.get("gene", "")),
                        round(float(c.get("p_minus_b", 0.0)), 4),
                        round(float(c.get("p_minus_c", 0.0)), 4),
                        round(float(c.get("b_minus_c", 0.0)), 4),
                    ]
                    for c in contribs[:5]
                    if isinstance(c, dict)
                ]
            item_pr[sk] = entry
        compact_by_item[rec.item_id] = item_pr

    return program_meta, compact_by_item


def _build_report_payload(
    manifest: RunManifest,
    records: list[ScreenResultRecord],
    *,
    store: RunStore | None = None,
    analysis: dict[str, Any] | None = None,
    expected_fingerprints: dict[str, str] | None = None,
    max_heatmap_genes: int = 24,
    max_heatmap_rows: int = 28,
    max_volcano_points: int = 30,
    forced_heatmap_genes: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble compact, JSON-serializable data payload embedded in report.html.

    Loads full `vectors/*.npz` strictly on the Python side (never embedding 20k-gene
    arrays in script JSON) so every heatmap coordinate reflects exact float32 NPZ contrasts
    across `p - c`, `p - b`, and `b - c` with explicit missingness states.
    """
    parse_mode = manifest.effective_parse_mode()
    collision_policy = manifest.effective_collision_policy()
    require_sha = manifest.schema_version != "1.0"

    raw_ok_records = [r for r in records if r.status == "ok"]
    err_records = [r for r in records if r.status != "ok"]
    invalid_vector_errors: list[dict[str, str]] = []

    if analysis is None and store is not None and store.exists():
        analysis = analyze_run(store, write_sidecar=False)
    analysis_items: dict[str, dict[str, Any]] = (
        analysis.get("items", {}) if isinstance(analysis, dict) else {}
    )

    # Load verified control pack masks once when configured so heatmap agrees with analyze_run!
    pack_cells = (
        store.load_controls_pack_cells(manifest)
        if (store is not None and manifest.controls_pack_file)
        else None
    )

    # Load Python-side NPZ vectors & apply the unified validity gate when store is present
    ok_records: list[ScreenResultRecord] = []
    vector_bundles: dict[str, dict[str, Any] | None] = {}
    rank_lookups: dict[str, dict[str, tuple[str, int | None, int, float | None]]] = {}
    compact_diags: dict[str, dict[str, Any]] = {}
    summary_sets: dict[str, set[str]] = {}
    parsed_sets: dict[str, set[str]] = {}
    item_max_inc: dict[str, float] = {}
    item_parse_state: dict[str, str] = {}

    for rec in raw_ok_records:
        bundle, val_err = _load_item_vector_bundle(
            rec, store, require_sha256=require_sha, pack_cells=pack_cells
        )
        if store is not None and bundle is None:
            invalid_vector_errors.append(
                {
                    "item_id": rec.item_id,
                    "label": rec.label,
                    "modality": rec.modality,
                    "error": f"Invalid vector archive ({val_err}); rerun `cellscreen run <run_dir>`",
                }
            )
            continue

        ok_records.append(rec)
        vector_bundles[rec.item_id] = bundle

        summary_genes = {e.gene.upper() for e in (*rec.top_up, *rec.top_down)}
        summary_sets[rec.item_id] = summary_genes
        parsed_genes = {g.upper() for g in (*rec.up_genes, *rec.down_genes)}
        parsed_sets[rec.item_id] = parsed_genes

        if bundle is not None:
            g2i = bundle["gene_to_idx"]
            pb_arr = bundle["p_minus_b"]
            m_mask = bundle.get("measured_mask")
            pb_eff = pb_arr[m_mask] if m_mask is not None else pb_arr
            max_inc = float(np.max(np.abs(pb_eff))) if pb_eff.size else 0.0
        else:
            g2i = {g: i for i, g in enumerate(sorted(summary_genes | parsed_genes))}
            if rec.max_abs_model_increment is not None:
                max_inc = float(rec.max_abs_model_increment)
            else:
                eff_deltas = [abs(float(e.residual_delta)) for e in (*rec.top_up, *rec.top_down)]
                max_inc = max(eff_deltas, default=0.0)

        item_max_inc[rec.item_id] = max_inc
        # Reparse each record with the exact parse_mode & collision_policy that produced its NPZ
        rec_parse_mode = rec.parse_mode or parse_mode
        rec_collision_policy = rec.collision_policy or collision_policy
        lookup, _, parsed = _resolve_rank_lookup(
            rec,
            g2i,
            parse_mode=rec_parse_mode,
            collision_policy=rec_collision_policy,
        )
        rank_lookups[rec.item_id] = lookup
        compact_diags[rec.item_id] = _build_compact_parse_diagnostics(rec, parsed)

        has_any_genes = bool(lookup) or rec.n_up > 0 or rec.n_down > 0 or bool(parsed_genes)
        if not has_any_genes:
            if not rec.raw_text.strip():
                item_parse_state[rec.item_id] = "empty_completion"
            else:
                item_parse_state[rec.item_id] = "zero_valid_tokens"
        else:
            item_parse_state[rec.item_id] = "ok"

    # Strict deterministic row order: valid parsed items first, descending exact max(|p - b|),
    # tie-break item_id ascending; empty_completion / zero_valid_tokens placed at the end.
    ok_records.sort(
        key=lambda r: (
            0 if item_parse_state[r.item_id] == "ok" else 1,
            -item_max_inc[r.item_id],
            r.item_id,
        )
    )

    # Exact Top |p - b| Model-Increment Gene selection across completed items (no argpartition,
    # no rounding before sort; tie-break symbol ascending).
    has_any_vectors = any(vector_bundles[r.item_id] is not None for r in ok_records)
    has_any_summary_effects = any(bool(r.top_up or r.top_down) for r in ok_records)
    vectors_unavailable = bool(ok_records) and not has_any_vectors and not has_any_summary_effects
    zero_increment_only = False
    if forced_heatmap_genes is not None:
        heatmap_genes = [g.upper() for g in forced_heatmap_genes]
    else:
        gene_inc_scores: dict[str, float] = {}
        common_genes: list[str] | None = None
        common_max_vec: np.ndarray | None = None
        mixed_universe = False

        for rec in ok_records:
            bundle = vector_bundles[rec.item_id]
            if bundle is None:
                mixed_universe = True
                break
            if common_genes is None:
                common_genes = bundle["genes"]
                common_max_vec = np.zeros(len(common_genes), dtype=np.float32)
            elif bundle["genes"] != common_genes:
                mixed_universe = True
                break

        if not mixed_universe and common_genes is not None and common_max_vec is not None:
            for rec in ok_records:
                bundle = vector_bundles[rec.item_id]
                assert bundle is not None
                abs_pb = np.abs(bundle["p_minus_b"])
                m_mask = bundle.get("measured_mask")
                if m_mask is not None:
                    abs_pb = np.where(m_mask, abs_pb, np.float32(0.0))
                np.maximum(common_max_vec, abs_pb, out=common_max_vec)
            nz_idx = np.flatnonzero(common_max_vec > 0.0)
            for gi in nz_idx.tolist():
                gene_inc_scores[common_genes[gi]] = float(common_max_vec[gi])
        else:
            for rec in ok_records:
                bundle = vector_bundles[rec.item_id]
                if bundle is not None:
                    p_b = bundle["p_minus_b"]
                    m_mask = bundle.get("measured_mask")
                    nz_idx = (
                        np.flatnonzero((p_b != 0.0) & m_mask)
                        if m_mask is not None
                        else np.flatnonzero(p_b != 0.0)
                    )
                    genes_list = bundle["genes"]
                    for gi in nz_idx.tolist():
                        g = genes_list[gi]
                        mag = abs(float(p_b[gi]))
                        if mag > gene_inc_scores.get(g, -1.0):
                            gene_inc_scores[g] = mag
                else:
                    for eff in (*rec.top_up, *rec.top_down):
                        g = eff.gene.upper()
                        mag = abs(float(eff.residual_delta))
                        if mag > 0.0 and mag > gene_inc_scores.get(g, -1.0):
                            gene_inc_scores[g] = mag

        if not gene_inc_scores:
            heatmap_genes = []
            zero_increment_only = len(ok_records) > 0 and not vectors_unavailable
        else:
            heatmap_genes = [
                g
                for g, _ in sorted(
                    gene_inc_scores.items(),
                    key=lambda kv: (-kv[1], kv[0]),
                )[:max_heatmap_genes]
            ]

    # Determine whether rows span multiple contexts or explicit seeds for WS-5 row disambiguation
    context_tuples = {
        (rec.cell_idx, rec.cell_line, rec.effective_seed) for rec in ok_records
    }
    show_context_in_label = len(context_tuples) > 1 or any(
        rec.effective_seed is not None for rec in ok_records
    )

    def _format_context_tag(r: ScreenResultRecord) -> str:
        parts = [f"cell #{r.cell_idx}"]
        if r.cell_line:
            parts.append(r.cell_line)
        if r.effective_seed is not None:
            parts.append(f"seed={r.effective_seed}")
        return ", ".join(parts)

    # Build full NPZ-backed heatmap matrix with exact float32 contrasts & explicit missingness states
    heatmap_matrix: list[dict[str, Any]] = []
    max_abs_by_contrast = {"p_minus_b": 0.25, "p_minus_c": 0.25, "b_minus_c": 0.25}

    for rec in ok_records[:max_heatmap_rows]:
        bundle = vector_bundles[rec.item_id]
        lookup = rank_lookups[rec.item_id]
        in_summary_set = summary_sets[rec.item_id]
        in_parsed_set = parsed_sets[rec.item_id]
        summary_map = {e.gene.upper(): e for e in (*rec.top_up, *rec.top_down)}

        row_cells: list[dict[str, Any]] = []
        for g in heatmap_genes:
            rank_info = lookup.get(g)
            if bundle is not None:
                idx = bundle["gene_to_idx"].get(g)
                m_mask = bundle.get("measured_mask")
                is_unmeasured = idx is None or (m_mask is not None and not bool(m_mask[idx]))
                if is_unmeasured:
                    row_cells.append(
                        {
                            "gene": g,
                            "state": "absent_from_assay",
                            "p_minus_c": None,
                            "p_minus_b": None,
                            "b_minus_c": None,
                            "control": None,
                            "baseline": None,
                            "predicted": None,
                            "direction": "none",
                            "rank": None,
                            "rank_percentile": None,
                        }
                    )
                    continue

                p_c = float(bundle["p_minus_c"][idx])
                p_b = float(bundle["p_minus_b"][idx])
                b_c = float(bundle["b_minus_c"][idx])
                ctrl_v = float(bundle["ctrl"][idx])
                base_v = float(bundle["base"][idx])
                pred_v = float(bundle["pred"][idx])

                if g in in_summary_set:
                    state = "in_summary"
                elif rank_info is not None or g in in_parsed_set:
                    state = "parsed_outside_top25"
                else:
                    state = "unmentioned_baseline_only"

                max_abs_by_contrast["p_minus_c"] = max(max_abs_by_contrast["p_minus_c"], abs(p_c))
                max_abs_by_contrast["p_minus_b"] = max(max_abs_by_contrast["p_minus_b"], abs(p_b))
                max_abs_by_contrast["b_minus_c"] = max(max_abs_by_contrast["b_minus_c"], abs(b_c))

                row_cells.append(
                    {
                        "gene": g,
                        "state": state,
                        "p_minus_c": p_c,
                        "p_minus_b": p_b,
                        "b_minus_c": b_c,
                        "control": ctrl_v,
                        "baseline": base_v,
                        "predicted": pred_v,
                        "direction": rank_info[0] if rank_info is not None else "none",
                        "rank": rank_info[1] if rank_info is not None else None,
                        "rank_percentile": (
                            round(float(rank_info[3]), 4)
                            if rank_info is not None and rank_info[3] is not None
                            else None
                        ),
                    }
                )
            else:
                eff = summary_map.get(g)
                if eff is not None:
                    p_c = float(eff.lfc)
                    p_b = float(eff.residual_delta)
                    b_c = float(eff.baseline_expr - eff.control_expr)
                    max_abs_by_contrast["p_minus_c"] = max(
                        max_abs_by_contrast["p_minus_c"], abs(p_c)
                    )
                    max_abs_by_contrast["p_minus_b"] = max(
                        max_abs_by_contrast["p_minus_b"], abs(p_b)
                    )
                    max_abs_by_contrast["b_minus_c"] = max(
                        max_abs_by_contrast["b_minus_c"], abs(b_c)
                    )
                    row_cells.append(
                        {
                            "gene": g,
                            "state": "in_summary",
                            "p_minus_c": p_c,
                            "p_minus_b": p_b,
                            "b_minus_c": b_c,
                            "control": float(eff.control_expr),
                            "baseline": float(eff.baseline_expr),
                            "predicted": float(eff.predicted_expr),
                            "direction": eff.direction,
                            "rank": eff.rank,
                            "rank_percentile": (
                                round(float(rank_info[3]), 4)
                                if rank_info is not None and rank_info[3] is not None
                                else None
                            ),
                        }
                    )
                else:
                    # Without an NPZ archive, never fabricate 0.0 for missing cells
                    row_cells.append(
                        {
                            "gene": g,
                            "state": "vector_unavailable",
                            "p_minus_c": None,
                            "p_minus_b": None,
                            "b_minus_c": None,
                            "control": None,
                            "baseline": None,
                            "predicted": None,
                            "direction": rank_info[0] if rank_info is not None else "none",
                            "rank": rank_info[1] if rank_info is not None else None,
                            "rank_percentile": (
                                round(float(rank_info[3]), 4)
                                if rank_info is not None and rank_info[3] is not None
                                else None
                            ),
                        }
                    )

        ctx_tag = _format_context_tag(rec)
        disp_lbl = f"{rec.label} ({ctx_tag})" if show_context_in_label else rec.label
        heatmap_matrix.append(
            {
                "item_id": rec.item_id,
                "label": rec.label,
                "display_label": disp_lbl,
                "context_tag": ctx_tag,
                "cell_idx": rec.cell_idx,
                "cell_line": rec.cell_line,
                "effective_seed": rec.effective_seed,
                "modality": rec.modality,
                "parse_state": item_parse_state[rec.item_id],
                "cells": row_cells,
            }
        )

    program_meta, compact_programs = _compact_programs_and_meta(ok_records, analysis_items)

    # Build compact per-item payload (tuple-encoded volcano rows, hoisted program metadata)
    items_payload: list[dict[str, Any]] = []
    for rec in ok_records:
        bundle = vector_bundles[rec.item_id]
        lookup = rank_lookups[rec.item_id]
        item_analysis = analysis_items.get(rec.item_id, {})
        contrasts_info = item_analysis.get("contrasts", {})

        # Compact volcano rows: [gene, dir_code(1/-1), rank, rank_pct, p_b, p_c, b_c, ctrl, base, pred]
        volcano_points: list[list[Any]] = []
        if bundle is not None:
            ranked_candidates: list[tuple[float, str, int]] = []
            for g, info in lookup.items():
                idx = bundle["gene_to_idx"].get(g)
                if idx is None or info[3] is None or info[1] is None:
                    continue
                ranked_candidates.append((abs(float(bundle["p_minus_b"][idx])), g, idx))
            ranked_candidates.sort(key=lambda tup: (-tup[0], tup[1]))
            for _, g, idx in ranked_candidates[:max_volcano_points]:
                sign, rank, _, pct = lookup[g]
                volcano_points.append(
                    [
                        g,
                        1 if sign == "up" else -1,
                        rank,
                        round(float(pct), 4) if pct is not None else None,
                        round(float(bundle["p_minus_b"][idx]), 4),
                        round(float(bundle["p_minus_c"][idx]), 4),
                        round(float(bundle["b_minus_c"][idx]), 4),
                        round(float(bundle["ctrl"][idx]), 4),
                        round(float(bundle["base"][idx]), 4),
                        round(float(bundle["pred"][idx]), 4),
                    ]
                )
            p_b = bundle["p_minus_b"]
            b_c = bundle["b_minus_c"]
            p_c = bundle["p_minus_c"]
            max_p_b: float | None = float(np.max(np.abs(p_b.astype(np.float64)))) if p_b.size else 0.0
            max_b_c: float | None = float(np.max(np.abs(b_c.astype(np.float64)))) if b_c.size else 0.0
            l2_p_b: float | None = (
                float(np.linalg.norm(p_b.astype(np.float64))) if p_b.size else 0.0
            )
            cos_base = cosine_similarity_safe(p_c, b_c)
            zero_frac = float(np.mean(p_b == 0.0)) if p_b.size else 1.0
            vec_sha = bundle["sha256"]
        else:
            seen_v: set[str] = set()
            for eff in (*rec.top_up, *rec.top_down):
                g = eff.gene.upper()
                if g in seen_v:
                    continue
                seen_v.add(g)
                info = lookup.get(g)
                if info is not None:
                    sign_v, rank_v, _, pct_v = info
                else:
                    sign_v = eff.direction
                    rank_v = eff.rank
                    pct_v = within_sign_rank_percentile(
                        eff.rank, rec.n_up if eff.direction == "up" else rec.n_down
                    )
                if pct_v is None or rank_v is None:
                    continue
                volcano_points.append(
                    [
                        g,
                        1 if sign_v == "up" else -1,
                        rank_v,
                        round(float(pct_v), 4),
                        round(float(eff.residual_delta), 4),
                        round(float(eff.lfc), 4),
                        round(float(eff.baseline_expr - eff.control_expr), 4),
                        round(float(eff.control_expr), 4),
                        round(float(eff.baseline_expr), 4),
                        round(float(eff.predicted_expr), 4),
                    ]
                )
            volcano_points = volcano_points[:max_volcano_points]
            if contrasts_info.get("max_abs_p_minus_b") is not None:
                max_p_b = float(contrasts_info["max_abs_p_minus_b"])
            elif rec.max_abs_model_increment is not None:
                max_p_b = float(rec.max_abs_model_increment)
            elif rec.top_up or rec.top_down:
                max_p_b = max(abs(float(e.residual_delta)) for e in (*rec.top_up, *rec.top_down))
            else:
                max_p_b = None

            if contrasts_info.get("max_abs_b_minus_c") is not None:
                max_b_c = float(contrasts_info["max_abs_b_minus_c"])
            elif rec.top_up or rec.top_down:
                max_b_c = max(
                    abs(float(e.baseline_expr - e.control_expr))
                    for e in (*rec.top_up, *rec.top_down)
                )
            else:
                max_b_c = None

            if contrasts_info.get("l2_p_minus_b") is not None:
                l2_p_b = float(contrasts_info["l2_p_minus_b"])
            elif rec.l2_model_increment is not None:
                l2_p_b = float(rec.l2_model_increment)
            else:
                l2_p_b = None
            cos_base = contrasts_info.get("cos_p_minus_c_vs_b_minus_c")
            zero_frac = contrasts_info.get("p_minus_b_exact_zero_fraction")
            vec_sha = rec.vector_sha256

        # Truthful provenance: prefer analyze_run verdict, never promote digestless records unverified
        if isinstance(item_analysis, dict) and item_analysis.get("provenance_status"):
            provenance = str(item_analysis["provenance_status"])
        elif rec.vector_sha256:
            provenance = rec.provenance_status if rec.provenance_status != "unknown" else "recorded"
        else:
            provenance = "unknown"

        def _select_contrast_top(
            sign_target: str,
            _rec: ScreenResultRecord = rec,
            _bundle: dict[str, Any] | None = bundle,
            _lookup: dict[str, tuple[str, int | None, int, float | None]] = lookup,
        ) -> list[dict[str, Any]]:
            """Collect union of top-6 genes under each contrast (p-b, p-c, b-c) so active-contrast sorting is exact."""
            candidates: list[dict[str, Any]] = []
            if _bundle is not None:
                g2i = _bundle["gene_to_idx"]
                for g, info in _lookup.items():
                    if info[0] != sign_target:
                        continue
                    idx = g2i.get(g)
                    if idx is None:
                        continue
                    candidates.append(
                        {
                            "gene": g,
                            "p_minus_b": float(_bundle["p_minus_b"][idx]),
                            "p_minus_c": float(_bundle["p_minus_c"][idx]),
                            "b_minus_c": float(_bundle["b_minus_c"][idx]),
                        }
                    )
            else:
                src_list = _rec.top_up if sign_target == "up" else _rec.top_down
                for e in src_list:
                    candidates.append(
                        {
                            "gene": e.gene,
                            "p_minus_b": float(e.residual_delta),
                            "p_minus_c": float(e.lfc),
                            "b_minus_c": float(e.baseline_expr - e.control_expr),
                        }
                    )
            if not candidates:
                return []
            picked_by_gene: dict[str, dict[str, Any]] = {}
            reverse_flag = sign_target == "up"
            for contrast_key in ("p_minus_b", "p_minus_c", "b_minus_c"):
                ordered = sorted(
                    candidates,
                    key=lambda d: (
                        -d[contrast_key] if reverse_flag else d[contrast_key],
                        d["gene"],
                    ),
                )
                for entry in ordered[:6]:
                    picked_by_gene[entry["gene"]] = entry
            # Default order in payload matches default active contrast (p_minus_b)
            return sorted(
                picked_by_gene.values(),
                key=lambda d: (
                    -d["p_minus_b"] if reverse_flag else d["p_minus_b"],
                    d["gene"],
                ),
            )

        p_state = item_parse_state[rec.item_id]
        ctx_tag = _format_context_tag(rec)
        disp_lbl = f"{rec.label} ({ctx_tag})" if show_context_in_label else rec.label
        items_payload.append(
            {
                "item_id": rec.item_id,
                "label": rec.label,
                "display_label": disp_lbl,
                "context_tag": ctx_tag,
                "modality": rec.modality,
                "cell_idx": rec.cell_idx,
                "cell_line": rec.cell_line,
                "cell_line_id": rec.cell_line_id,
                "expression_scale": rec.expression_scale,
                "n_up": rec.n_up,
                "n_down": rec.n_down,
                "parse_state": p_state,
                "empty_completion": p_state == "empty_completion",
                "zero_valid_tokens": p_state == "zero_valid_tokens",
                "max_abs_lfc": round(rec.max_abs_lfc, 4),
                "max_abs_p_minus_b": round(max_p_b, 4) if max_p_b is not None else None,
                "max_abs_b_minus_c": round(max_b_c, 4) if max_b_c is not None else None,
                "l2_lfc": round(rec.l2_lfc, 4),
                "l2_p_minus_b": round(l2_p_b, 4) if l2_p_b is not None else None,
                "cos_p_minus_c_vs_b_minus_c": (
                    round(cos_base, 4) if cos_base is not None else None
                ),
                "p_minus_b_zero_frac": (
                    round(zero_frac, 4) if zero_frac is not None else None
                ),
                "provenance_status": provenance,
                "execution_fingerprint": rec.execution_fingerprint,
                "execution_fingerprint_short": (
                    rec.execution_fingerprint[:12] if rec.execution_fingerprint else None
                ),
                "finish_reason": rec.finish_reason,
                "at_token_cap": rec.at_token_cap,
                "effective_seed": rec.effective_seed,
                "vector_sha256_short": vec_sha[:12] if vec_sha else None,
                "latency_ms": round(rec.latency_ms, 1),
                "prompt_tokens": rec.prompt_tokens,
                "completion_tokens": rec.completion_tokens,
                "perturbation_text": rec.perturbation_text,
                "top_up": _select_contrast_top("up"),
                "top_down": _select_contrast_top("down"),
                "volcano": volcano_points,
                "programs": compact_programs.get(rec.item_id),
                "parse_diagnostics": compact_diags[rec.item_id],
            }
        )

    latencies = [r.latency_ms for r in ok_records if r.latency_ms > 0]
    deg_counts = [
        r.n_up + r.n_down for r in ok_records if item_parse_state[r.item_id] == "ok"
    ]
    ds_info = DATASET_REGISTRY.get(manifest.dataset, {})
    expr_scale, scale_formula = _format_scale_display(ok_records, manifest.dataset)
    provenance_values = sorted({i["provenance_status"] for i in items_payload})
    exec_fingerprints = sorted(
        {i["execution_fingerprint"] for i in items_payload if i.get("execution_fingerprint")}
    )
    spec_by_id = {s.item_id: s for s in manifest.perturbations}
    eff_expected_fps = expected_fingerprints
    if (
        eff_expected_fps is None
        and store is not None
        and manifest.schema_version != "1.0"
        and any(r.decoder_sha256 is not None for r in ok_records)
    ):
        eff_expected_fps = store.resolve_expected_fingerprints(manifest)
    mixed_provenance = False
    if manifest.schema_version != "1.0":
        for rec in ok_records:
            if eff_expected_fps is not None and rec.item_id in eff_expected_fps:
                if rec.execution_fingerprint != eff_expected_fps[rec.item_id]:
                    mixed_provenance = True
                    break
            else:
                spec = spec_by_id.get(rec.item_id)
                if spec is not None and rec.config_fingerprint is not None:
                    if rec.config_fingerprint != compute_config_fingerprint(manifest, spec):
                        mixed_provenance = True
                        break
                elif rec.execution_fingerprint is not None and rec.config_fingerprint is None:
                    mixed_provenance = True
                    break
    cell_lines = sorted(
        {
            f"{i['cell_line']} ({i['cell_line_id']})"
            if i.get("cell_line") and i.get("cell_line_id")
            else str(i["cell_line"])
            for i in items_payload
            if i.get("cell_line")
        }
    )

    all_errors = [
        {
            "item_id": r.item_id,
            "label": r.label,
            "modality": r.modality,
            "error": r.error or "Unknown error",
        }
        for r in err_records
    ] + invalid_vector_errors

    return {
        "schema_version": manifest.schema_version,
        "run_id": manifest.run_id,
        "title": manifest.title,
        "notes": manifest.notes,
        "dataset": manifest.dataset,
        "dataset_label": ds_info.get("label", manifest.dataset),
        "dataset_description": ds_info.get("description", ""),
        "expression_scale": expr_scale,
        "scale_formula": scale_formula,
        "cell_lines": cell_lines,
        "provenance_summary": ", ".join(provenance_values) if provenance_values else "none",
        "mixed_provenance": mixed_provenance,
        "execution_fingerprints": exec_fingerprints,
        "model_id": manifest.model_id,
        "cell_idx": manifest.cell_idx,
        "created_at": manifest.created_at,
        "volcano_cols": [
            "gene",
            "dir",
            "rank",
            "rank_percentile",
            "p_minus_b",
            "p_minus_c",
            "b_minus_c",
            "control",
            "baseline",
            "predicted",
        ],
        "program_meta": program_meta,
        "stats": {
            "total": len(manifest.perturbations),
            "completed": len(ok_records),
            "failed": len(err_records),
            "invalid_vectors": len(invalid_vector_errors),
            "pending": max(
                0,
                len(manifest.perturbations) - len(ok_records) - len(err_records),
            ),
            "median_degs": int(statistics.median(deg_counts)) if deg_counts else 0,
            "max_abs_p_minus_b": (
                round(
                    max(
                        (
                            i["max_abs_p_minus_b"]
                            for i in items_payload
                            if i["max_abs_p_minus_b"] is not None
                        ),
                        default=0.0,
                    ),
                    3,
                )
                if any(i["max_abs_p_minus_b"] is not None for i in items_payload)
                else None
            ),
            "max_abs_lfc": round(max((r.max_abs_lfc for r in ok_records), default=0.0), 3),
            "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        },
        "heatmap": {
            "genes": heatmap_genes,
            "zero_increment_only": zero_increment_only,
            "vectors_unavailable": vectors_unavailable,
            "rows": heatmap_matrix,
            "max_abs": {k: round(v, 4) for k, v in max_abs_by_contrast.items()},
        },
        "items": items_payload,
        "errors": all_errors,
    }


def _sanitize_finite_json(obj: Any) -> Any:
    """Replace any non-finite floats with None so strict JSON (allow_nan=False) never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_finite_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_finite_json(v) for v in obj]
    return obj


def _safe_json_for_script(obj: Any) -> str:
    """Serialize finite JSON safely for embedding inside an HTML <script> tag.

    Enforces `allow_nan=False` (preventing broken `Infinity`/`NaN` tokens in browser `JSON.parse`)
    and escapes `<`, `>`, `&`, U+2028, and U+2029.
    """
    clean = _sanitize_finite_json(obj)
    raw = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_table_rows_html(items: list[dict[str, Any]]) -> str:
    """Render semantic server-side HTML table rows so the report is readable even without JS."""
    if not items:
        return (
            '<tr><td colspan="9" class="empty-cell">'
            "No completed perturbations yet. Run <code>cellscreen run &lt;run_dir&gt;</code> to populate results."
            "</td></tr>"
        )
    parts: list[str] = []
    for idx, item in enumerate(items):
        top_u = ", ".join(g["gene"] for g in item["top_up"][:3]) or "—"
        top_d = ", ".join(g["gene"] for g in item["top_down"][:3]) or "—"
        selected_cls = " is-selected" if idx == 0 else ""
        p_state = item.get("parse_state", "ok")
        if p_state == "empty_completion":
            state_badge = ' <span class="badge badge-warn">empty completion</span>'
        elif p_state == "zero_valid_tokens":
            state_badge = ' <span class="badge badge-warn">0 valid gene tokens</span>'
        else:
            state_badge = ""
        max_pb_val = item["max_abs_p_minus_b"]
        max_pb_txt = f"{max_pb_val:.3f}" if max_pb_val is not None else "N/A"
        max_pb_sort = max_pb_val if max_pb_val is not None else -1
        l2_pb_val = item["l2_p_minus_b"]
        l2_pb_txt = f"{l2_pb_val:.3f}" if l2_pb_val is not None else "N/A"
        l2_pb_sort = l2_pb_val if l2_pb_val is not None else -1
        disp_lbl = item.get("display_label") or item["label"]
        parts.append(
            f'<tr class="cand-row{selected_cls}" data-item-id="{html.escape(item["item_id"])}" '
            f'data-modality="{html.escape(item["modality"])}" '
            f'data-search="{html.escape((disp_lbl + " " + top_u + " " + top_d + " " + item["modality"]).lower())}">'
            f'<th scope="row">'
            f'<button type="button" class="row-select-btn" data-select-id="{html.escape(item["item_id"])}">'
            f'{html.escape(disp_lbl)}</button>{state_badge}</th>'
            f'<td><span class="badge badge-{html.escape(item["modality"])}">{html.escape(item["modality"].replace("_", " "))}</span></td>'
            f'<td class="num up-text" data-value="{item["n_up"]}">+{item["n_up"]}</td>'
            f'<td class="num down-text" data-value="{item["n_down"]}">−{item["n_down"]}</td>'
            f'<td class="num strong-num" data-value="{max_pb_sort}">{max_pb_txt}</td>'
            f'<td class="num" data-value="{item["max_abs_lfc"]}">{item["max_abs_lfc"]:.3f}</td>'
            f'<td class="num" data-value="{l2_pb_sort}">{l2_pb_txt}</td>'
            f'<td class="num muted-text" data-value="{item["latency_ms"]}">{item["latency_ms"] / 1000:.0f}</td>'
            f'<td class="gene-preview"><span class="up-text">↑ {html.escape(top_u)}</span> '
            f'<span class="sep">·</span> <span class="down-text">↓ {html.escape(top_d)}</span></td>'
            f"</tr>"
        )
    return "\n".join(parts)


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _render_plate_dossier_html(
    plate_plan: dict[str, Any] | None,
    *,
    plate_plan_warning: str | None = None,
) -> str:
    """Render a compact, XSS-escaped Wet-Lab Decision Dossier panel from validated plate_plan.json."""
    if plate_plan_warning is not None:
        return f"""
      <section class="panel error-panel" aria-labelledby="dossier-heading">
        <div class="panel-head">
          <h2 id="dossier-heading">Wet-Lab Decision Dossier (Unavailable / Stale)</h2>
          <span class="mono-note">Regenerate with <code>cellscreen plate &lt;run_dir&gt;</code></span>
        </div>
        <p class="mono-note" style="margin:0">{html.escape(plate_plan_warning)}</p>
      </section>
"""
    if not isinstance(plate_plan, dict):
        return ""
    geom = plate_plan.get("geometry") if isinstance(plate_plan.get("geometry"), dict) else {}
    weights = (
        plate_plan.get("selection_weights")
        if isinstance(plate_plan.get("selection_weights"), dict)
        else {}
    )
    selected = (
        plate_plan.get("selected_candidates")
        if isinstance(plate_plan.get("selected_candidates"), list)
        else []
    )
    checklist = (
        plate_plan.get("orthogonal_confirmation_plan")
        if isinstance(plate_plan.get("orthogonal_confirmation_plan"), list)
        else []
    )

    fmt = html.escape(str(plate_plan.get("plate_format") or "unknown"))
    n_sel = _safe_int(geom.get("selected_candidates"), len(selected))
    n_rep = _safe_int(geom.get("replicates_per_candidate"), 0)
    n_veh = _safe_int(geom.get("vehicle_control_wells"), 0)
    n_pos = _safe_int(geom.get("positive_control_wells"), 0)
    n_perim = _safe_int(geom.get("perimeter_pbs_wells"), 0)
    fb_note = " (missing-stability fallback)" if weights.get("stability_fallback_used") else ""
    w_str = (
        f"score={weights.get('score')}, stability={weights.get('stability')}, "
        f"diversity={weights.get('diversity')}{fb_note}"
    )
    unit_note = html.escape(str(plate_plan.get("experimental_unit_note") or ""))

    rows_parts: list[str] = []
    for cand in selected[:25]:
        if not isinstance(cand, dict):
            continue
        rk = html.escape(str(cand.get("selection_rank", "")))
        lbl = html.escape(str(cand.get("label") or cand.get("item_id") or ""))
        sc = cand.get("score")
        sc_txt = (
            f"{float(sc):.4f}"
            if isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(float(sc))
            else "N/A"
        )
        dg = cand.get("diversity_gain")
        dg_txt = (
            f"{float(dg):.3f}"
            if isinstance(dg, (int, float)) and not isinstance(dg, bool) and math.isfinite(float(dg))
            else "N/A"
        )
        zf = "yes" if cand.get("zero_residual") else "no"
        rows_parts.append(
            f'<tr><td class="num">{rk}</td><td>{lbl}</td>'
            f'<td class="num">{sc_txt}</td><td class="num">{dg_txt}</td>'
            f'<td class="num">{zf}</td></tr>'
        )
    table_body = "\n".join(rows_parts) or '<tr><td colspan="5" class="empty-cell">No candidates selected.</td></tr>'
    check_items = "\n".join(f"<li>{html.escape(str(item))}</li>" for item in checklist)
    return f"""
      <section class="panel" aria-labelledby="dossier-heading">
        <div class="panel-head">
          <h2 id="dossier-heading">Wet-Lab Decision Dossier ({fmt})</h2>
          <span class="mono-note">Weights: {html.escape(w_str)}</span>
        </div>
        <div class="meta-strip" style="margin-bottom:10px">
          <span>Selected: <strong>{n_sel} × {n_rep} technical well reps</strong></span>
          <span>Controls: <strong>{n_veh} vehicle + {n_pos} positive</strong> (block-randomized)</span>
          <span>Perimeter PBS: <strong>{n_perim} wells</strong></span>
        </div>
        <p class="mono-note" style="margin:0 0 10px 0">{unit_note}</p>
        <div class="table-wrapper" style="max-height:280px">
          <table class="screen-table">
            <thead>
              <tr>
                <th scope="col">Rank</th>
                <th scope="col">Candidate</th>
                <th scope="col">Program Score</th>
                <th scope="col">Diversity Gain</th>
                <th scope="col">Zero Residual</th>
              </tr>
            </thead>
            <tbody>{table_body}</tbody>
          </table>
        </div>
        <ul class="error-list" style="margin-top:10px">{check_items}</ul>
      </section>
"""


def render_report_html(
    manifest: RunManifest,
    records: list[ScreenResultRecord],
    *,
    store: RunStore | None = None,
    analysis: dict[str, Any] | None = None,
    expected_fingerprints: dict[str, str] | None = None,
    plate_plan: dict[str, Any] | None = None,
    plate_plan_warning: str | None = None,
    evidence_section: str = "",
    plate_readings_section: str = "",
) -> str:
    """Render the complete standalone interactive HTML report string."""
    payload = _build_report_payload(
        manifest,
        records,
        store=store,
        analysis=analysis,
        expected_fingerprints=expected_fingerprints,
    )
    stats = payload["stats"]
    rows_html = _render_table_rows_html(payload["items"])
    data_json = _safe_json_for_script(payload)

    title_esc = html.escape(manifest.title)
    run_id_esc = html.escape(manifest.run_id)
    dataset_label_esc = html.escape(payload["dataset_label"])
    dataset_esc = html.escape(manifest.dataset)
    model_esc = html.escape(manifest.model_id)
    notes_esc = html.escape(manifest.notes)
    scale_esc = html.escape(payload["scale_formula"])
    prov_esc = html.escape(payload["provenance_summary"])
    fp_list = payload.get("execution_fingerprints") or []
    fp_badge_html = (
        f'<span>Execution FP: <code>{html.escape(", ".join(fp_list))}</code>'
        f'{" <strong>(MIXED PROVENANCE)</strong>" if payload.get("mixed_provenance") else ""}</span>'
        if fp_list
        else ""
    )
    cell_line_html = (
        f'<span>Cell Line: <strong>{html.escape(", ".join(payload["cell_lines"]))}</strong></span>'
        if payload["cell_lines"]
        else ""
    )
    invalid_sub = (
        f' · {stats["invalid_vectors"]} invalid vector(s)'
        if stats.get("invalid_vectors")
        else ""
    )
    demo_notice = (
        '<p class="caveat-banner"><strong>Demo report.</strong> '
        'Includes simulated predictions from the demo server.</p>'
        if any(record.status == "ok" and record.server_backend == "mock" for record in records)
        else ""
    )

    modalities = sorted({i["modality"] for i in payload["items"]})
    mod_options = "\n".join(
        f'<option value="{html.escape(m)}">{html.escape(m.replace("_", " ").title())}</option>'
        for m in modalities
    )
    item_options = "\n".join(
        f'<option value="{html.escape(i["item_id"])}">{html.escape(i.get("display_label") or i["label"])}</option>'
        for i in payload["items"]
    )
    dossier_section = _render_plate_dossier_html(
        plate_plan, plate_plan_warning=plate_plan_warning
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
          <h2 id="errors-heading">Failed / Incomplete Perturbations ({len(payload["errors"])})</h2>
          <span class="mono-note">Recover with <code>cellscreen run &lt;run_dir&gt; --retry-errors</code></span>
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

    :root:has(> head > meta[name="color-scheme"][content="dark"]) {{ color-scheme: dark; }}
    :root:has(> head > meta[name="color-scheme"][content="light"]) {{ color-scheme: light; }}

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

    .shell {{ max-width: 1320px; margin: 0 auto; padding: 28px 24px 64px; }}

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

    .subtitle {{ margin: 0; color: var(--ink-muted); max-width: 72ch; }}

    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
      margin-top: 10px;
      font-family: var(--font-mono);
      font-size: 12px;
      color: var(--ink-muted);
    }}
    .meta-strip strong {{ color: var(--ink); font-weight: 600; }}

    .toolbar {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}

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

    .seg-group {{
      display: inline-flex;
      border: 1px solid var(--rule);
      border-radius: 7px;
      overflow: hidden;
      background: var(--surface-alt);
    }}
    .seg-btn {{
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--ink-muted);
      padding: 5px 10px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      cursor: pointer;
    }}
    .seg-btn[aria-pressed="true"] {{
      background: var(--accent);
      color: #ffffff;
      font-weight: 600;
    }}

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
    .kpi-sub {{ font-size: 12px; color: var(--ink-muted); margin-top: 4px; }}

    .viz-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
      gap: 18px;
      margin-bottom: 22px;
    }}
    @media (max-width: 980px) {{ .viz-grid {{ grid-template-columns: 1fr; }} }}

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
    .panel-head h2 {{ margin: 0; font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }}
    .mono-note {{ font-family: var(--font-mono); font-size: 11.5px; color: var(--ink-muted); }}
    .controls-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}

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

    .chart-box {{ position: relative; width: 100%; overflow-x: auto; }}
    svg.chart-svg {{ display: block; width: 100%; height: auto; font-family: var(--font-mono); }}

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

    .inspector-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 12px;
    }}
    @media (max-width: 720px) {{ .inspector-grid {{ grid-template-columns: 1fr; }} }}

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

    .gene-list {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }}
    .gene-row {{
      display: grid;
      grid-template-columns: 82px 1fr 68px;
      align-items: center;
      gap: 8px;
      font-family: var(--font-mono);
      font-size: 12px;
    }}
    .gene-bar-track {{ height: 8px; background: var(--surface-alt); border-radius: 4px; overflow: hidden; }}
    .gene-bar-fill {{ height: 100%; border-radius: 4px; }}
    .gene-bar-fill.up {{ background: var(--up); }}
    .gene-bar-fill.down {{ background: var(--down); }}

    .programs-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
      gap: 16px;
      align-items: start;
      margin-bottom: 12px;
    }}
    @media (max-width: 980px) {{ .programs-layout {{ grid-template-columns: 1fr; }} }}

    .program-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
    }}
    .prog-card {{
      background: var(--surface-alt);
      border: 1px solid var(--rule);
      border-radius: 8px;
      padding: 11px 13px;
      font-family: var(--font-mono);
      font-size: 12px;
    }}
    .prog-card h3 {{
      margin: 0 0 5px;
      font-size: 11.5px;
      letter-spacing: 0.03em;
      color: var(--ink);
    }}
    .prog-row {{ display: flex; justify-content: space-between; gap: 8px; margin: 2px 0; }}
    .szalai-box {{
      background: var(--surface-alt);
      border: 1px solid var(--rule);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .prog-details {{
      margin: 10px 0;
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--ink-muted);
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 8px 12px;
      background: var(--surface-alt);
    }}
    .prog-details summary {{
      cursor: pointer;
      color: var(--ink);
      font-weight: 600;
    }}
    .prog-details-body {{
      margin-top: 8px;
      display: grid;
      gap: 6px;
      word-break: break-word;
    }}
    .caveat-banner {{
      padding: 8px 12px;
      border-left: 3px solid var(--warn);
      background: var(--surface-alt);
      font-size: 12px;
      color: var(--ink-muted);
      border-radius: 0 6px 6px 0;
    }}

    .table-wrapper {{
      overflow: auto;
      max-inline-size: 100%;
      max-block-size: min(560px, 75vh);
      container-type: inline-size;
      border: 1px solid var(--rule);
      border-radius: 8px;
    }}
    .table-wrapper:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

    table.screen-table {{
      width: 100%;
      min-inline-size: 860px;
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
    table.screen-table th, table.screen-table td {{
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
    table.screen-table thead th:has(> button) {{ padding: 0; }}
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
    table.screen-table thead th > button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: -2px; }}

    .sort-icon::after {{ content: "⇅"; opacity: 0.38; font-size: 11px; }}
    th[aria-sort="ascending"] .sort-icon::after {{ content: "▲"; opacity: 1; color: var(--accent); }}
    th[aria-sort="descending"] .sort-icon::after {{ content: "▼"; opacity: 1; color: var(--accent); }}

    table.screen-table tbody th {{
      position: sticky;
      inset-inline-start: 0;
      background: var(--surface);
      font-weight: 600;
      z-index: 1;
    }}
    table.screen-table tbody tr {{ view-transition-name: match-element; }}
    table.screen-table tbody tr:hover td, table.screen-table tbody tr:hover th {{ background: var(--surface-alt); }}
    table.screen-table tbody tr.is-selected th, table.screen-table tbody tr.is-selected td {{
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

    .num {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; text-align: right; }}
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
    .badge-warn {{ border-color: var(--warn); color: var(--warn); }}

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
      max-width: 310px;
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
      ::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) {{ animation: none; }}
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
          {cell_line_html}
          <span>Scale: <strong>{scale_esc}</strong></span>
          <span>Control Cell: <strong>#{manifest.cell_idx}</strong></span>
          <span>Provenance: <strong>{prov_esc}</strong></span>
          {fp_badge_html}
          <span>Model: <strong>{model_esc}</strong></span>
        </div>
      </div>
      <div class="toolbar">
        <div class="seg-group" role="group" aria-label="Contrast mode">
          <button type="button" class="seg-btn" data-contrast="p_minus_b" aria-pressed="true">p − b (model)</button>
          <button type="button" class="seg-btn" data-contrast="p_minus_c" aria-pressed="false">p − c (total)</button>
          <button type="button" class="seg-btn" data-contrast="b_minus_c" aria-pressed="false">b − c (baseline)</button>
        </div>
        <button type="button" class="btn" id="export-csv-btn">Export Summary CSV</button>
        <button type="button" class="btn" id="export-genes-csv-btn">Export Top Genes CSV (≤30/item)</button>
        <button type="button" class="btn" id="export-json-btn">Export JSON</button>
        <button type="button" class="btn" id="theme-toggle-btn" aria-label="Toggle color theme">
          <span class="theme-opt-dark">◐ Dark</span>
          <span class="theme-opt-light">☀ Light</span>
        </button>
      </div>
    </header>

    {demo_notice}

    <section class="kpi-grid" aria-label="Screen summary metrics">
      <div class="kpi">
        <div class="kpi-label">Perturbations</div>
        <div class="kpi-value">{stats["completed"]} / {stats["total"]}</div>
        <div class="kpi-sub">{stats["pending"]} pending · {stats["failed"]} failed{invalid_sub}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Strongest Max |p − b|</div>
        <div class="kpi-value">{f'{stats["max_abs_p_minus_b"]:.3f}' if stats["max_abs_p_minus_b"] is not None else 'N/A'}</div>
        <div class="kpi-sub">Total Max |p − c|: {stats["max_abs_lfc"]:.3f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Median Residual DEGs</div>
        <div class="kpi-value">{stats["median_degs"]}</div>
        <div class="kpi-sub">+GENE / −GENE per non-empty item</div>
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
          <h2 id="volcano-heading">Transcriptional Shift Profile (Within-Sign Rank Percentile)</h2>
          <div class="controls-row">
            <label for="pert-select" class="sr-only">Select perturbation</label>
            <select id="pert-select">{item_options}</select>
          </div>
        </div>
        <div class="chart-box" id="volcano-container"></div>
        <div class="legend-bar">
          <span><span class="swatch" style="background: var(--up);"></span>Upregulated (+GENE)</span>
          <span><span class="swatch" style="background: var(--down);"></span>Downregulated (−GENE)</span>
          <span>Y-axis: within-sign rank percentile <code>[0.0, 1.0]</code> over full parsed sign length</span>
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
            <div class="kpi-label up-text">Top Upregulated (<span class="contrast-label">p − b</span>)</div>
            <ul class="gene-list" id="inspector-up"></ul>
          </div>
          <div>
            <div class="kpi-label down-text">Top Downregulated (<span class="contrast-label">p − b</span>)</div>
            <ul class="gene-list" id="inspector-down"></ul>
          </div>
        </div>
      </section>
    </div>

    <section class="panel" aria-labelledby="programs-heading">
      <div class="panel-head">
        <h2 id="programs-heading">Linearly Decomposable Cancer Programs &amp; Szalai Sensitivity</h2>
        <div class="controls-row">
          <span class="mono-note" id="programs-meta">S(p − c) = S(p − b) + S(b − c) over fixed measured universe</span>
          <label for="szalai-x-select" class="sr-only">Szalai X-axis covariate</label>
          <select id="szalai-x-select">
            <option value="death">X: Death (Apoptosis)</option>
            <option value="proliferation">X: Proliferation (G2M)</option>
          </select>
          <label for="szalai-y-select" class="sr-only">Szalai Y-axis target</label>
          <select id="szalai-y-select">
            <option value="target">Y: Target Program</option>
            <option value="target_overlap_excluded">Y: Overlap-Excluded (T \\ D)</option>
          </select>
        </div>
      </div>
      <div class="programs-layout">
        <div class="program-grid" id="programs-container"></div>
        <div class="szalai-box">
          <div class="kpi-label">Cross-Perturbation Program vs. Covariate (<span class="contrast-label">p − b</span>)</div>
          <div class="chart-box" id="szalai-scatter-container"></div>
        </div>
      </div>
      <details class="prog-details" id="programs-disclosure">
        <summary>Program Audit Disclosure: T ∩ D Overlap Genes, Missing Features, Aliases &amp; Top Contributors</summary>
        <div class="prog-details-body" id="programs-disclosure-body"></div>
      </details>
      <div class="caveat-banner" id="programs-caveat"></div>
    </section>

    <section class="panel" aria-labelledby="heatmap-heading">
      <div class="panel-head">
        <h2 id="heatmap-heading">Cross-Perturbation Comparison Matrix (Top |p − b| Model-Increment Genes)</h2>
        <span class="mono-note">Full NPZ float32 values · fixed coordinates across p − b / p − c / b − c · click any row to inspect</span>
      </div>
      <div class="chart-box" id="heatmap-container"></div>
      <div class="legend-bar">
        <span><span class="swatch" style="background: var(--down);"></span>Negative shift</span>
        <span><span class="swatch" style="background: var(--surface-alt); border: 1px solid var(--rule);"></span>0 / baseline-only (dashed border)</span>
        <span><span class="swatch" style="background: var(--up);"></span>Positive shift</span>
        <span>Hover any cell for exact <code>p−c</code>, <code>p−b</code>, <code>b−c</code> &amp; missingness state</span>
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
            Stateless CellScreen results reconstructed via {dataset_label_esc} ExpressionDecoder. Sorted by exact Max |p − b| (tie-break item_id). Click headers to sort or any row to inspect.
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
                  Max |p − b| <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  Max |p − c| <span class="sort-icon" aria-hidden="true"></span>
                </button>
              </th>
              <th scope="col" data-type="number">
                <button type="button" commandfor="candidates-table" command="--sort" aria-description="Sortable">
                  L2 (p − b) <span class="sort-icon" aria-hidden="true"></span>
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

    {evidence_section}
    {dossier_section}
    {plate_readings_section}

    {error_section}

    <footer class="footer">
      <span>Generated deterministically from stateless run files (<code>manifest.json</code> + <code>results.jsonl</code> + <code>vectors/*.npz</code>).</span>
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
    let activeContrast = "p_minus_b";
    const CONTRAST_LABELS = {{
      p_minus_b: "p − b (model increment)",
      p_minus_c: "p − c (total shift)",
      b_minus_c: "b − c (baseline shift)",
    }};
    const PROGRAM_SCORE_KEY = {{
      p_minus_b: "score_model_increment",
      p_minus_c: "score_total",
      b_minus_c: "score_baseline_shift",
    }};

    // Unpack compact volcano tuple rows into named objects for rendering & export
    function unpackVolcanoRow(v) {{
      if (!Array.isArray(v)) return v;
      return {{
        gene: v[0],
        direction: v[1] === 1 ? "up" : "down",
        rank: v[2],
        rank_percentile: v[3],
        p_minus_b: v[4],
        p_minus_c: v[5],
        b_minus_c: v[6],
        control: v[7],
        baseline: v[8],
        predicted: v[9],
      }};
    }}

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
      renderSzalaiScatter();
      if (selectedId) renderVolcano(selectedId);
    }});
    window.addEventListener("storage", (e) => {{
      if (e.key === STORAGE_KEY) {{
        metaScheme.content = e.newValue ?? "light dark";
      }}
    }});

    // --- 2. Escaping, Formatting & Tooltip helpers ---
    const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}})[ch]);
    const fmtNum = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "N/A" : `${{Number(v) >= 0 ? "+" : ""}}${{Number(v).toFixed(d)}}`;

    const caveatEl = document.getElementById("programs-caveat");
    if (caveatEl) caveatEl.textContent = (DATA.program_meta && DATA.program_meta.caveat) || "";

    function showTip(evt, htmlContent) {{
      tooltip.innerHTML = htmlContent;
      tooltip.classList.add("visible");
      const pad = 14;
      const x = Math.min(window.innerWidth - 320, evt.clientX + pad);
      const y = Math.min(window.innerHeight - 150, evt.clientY + pad);
      tooltip.style.left = Math.max(8, x) + "px";
      tooltip.style.top = Math.max(8, y) + "px";
    }}
    function hideTip() {{ tooltip.classList.remove("visible"); }}

    // --- 3. Contrast Toggle ---
    document.querySelectorAll(".seg-btn[data-contrast]").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        activeContrast = btn.dataset.contrast;
        document.querySelectorAll(".seg-btn[data-contrast]").forEach((b) => {{
          b.setAttribute("aria-pressed", String(b === btn));
        }});
        const shortLbl = activeContrast === "p_minus_b" ? "p − b" : (activeContrast === "p_minus_c" ? "p − c" : "b − c");
        document.querySelectorAll(".contrast-label").forEach((el) => {{ el.textContent = shortLbl; }});
        renderHeatmap();
        renderSzalaiScatter();
        if (selectedId) {{
          renderVolcano(selectedId);
          renderInspector(selectedId);
        }}
      }});
    }});

    // --- 4. SVG Volcano / Within-Sign Rank Percentile Plot ---
    function renderVolcano(itemId) {{
      const box = document.getElementById("volcano-container");
      const item = DATA.items.find((i) => i.item_id === itemId);
      const pts = item ? item.volcano.map(unpackVolcanoRow) : [];
      if (!item || !pts.length) {{
        const msg = item && item.parse_state === "empty_completion"
          ? "Empty model completion — no residual genes generated."
          : (item && item.parse_state === "zero_valid_tokens"
            ? "Non-empty completion contained 0 valid assay gene tokens."
            : "No reconstructed residual genes for this perturbation.");
        box.innerHTML = `<p class="mono-note">${{esc(msg)}}</p>`;
        return;
      }}
      const W = 620, H = 320;
      const M = {{ top: 20, right: 24, bottom: 38, left: 52 }};
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;

      const xVals = pts.map((p) => Number(p[activeContrast] ?? 0));
      const maxAbsX = Math.max(0.25, ...xVals.map((v) => Math.abs(v))) * 1.12;

      const sx = (v) => M.left + ((v + maxAbsX) / (2 * maxAbsX)) * pw;
      const sy = (v) => M.top + ph - Math.max(0, Math.min(1, v)) * ph;

      const ticksX = [-maxAbsX * 0.75, -maxAbsX * 0.375, 0, maxAbsX * 0.375, maxAbsX * 0.75];
      const gridLinesX = ticksX.map((t) =>
        `<line x1="${{sx(t).toFixed(1)}}" y1="${{M.top}}" x2="${{sx(t).toFixed(1)}}" y2="${{M.top + ph}}" stroke="var(--rule)" stroke-dasharray="${{t === 0 ? '' : '3 3'}}" stroke-width="${{t === 0 ? 1.4 : 1}}" />` +
        `<text x="${{sx(t).toFixed(1)}}" y="${{H - 14}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10">${{t.toFixed(2)}}</text>`
      ).join("");

      const ticksY = [0.0, 0.25, 0.5, 0.75, 1.0];
      const gridLinesY = ticksY.map((t) =>
        `<line x1="${{M.left}}" y1="${{sy(t).toFixed(1)}}" x2="${{M.left + pw}}" y2="${{sy(t).toFixed(1)}}" stroke="var(--rule)" stroke-dasharray="2 3" stroke-width="0.8" />` +
        `<text x="${{M.left - 6}}" y="${{(sy(t) + 3).toFixed(1)}}" text-anchor="end" fill="var(--ink-muted)" font-size="9.5">${{t.toFixed(2)}}</text>`
      ).join("");

      const topLabeled = new Set([
        ...item.top_up.slice(0, 4).map((g) => g.gene),
        ...item.top_down.slice(0, 4).map((g) => g.gene),
      ]);

      const dots = pts.map((p, idx) => {{
        const xv = Number(p[activeContrast] ?? 0);
        const yv = Number(p.rank_percentile ?? 0);
        const cx = sx(xv).toFixed(1);
        const cy = sy(yv).toFixed(1);
        const fill = p.direction === "up" ? "var(--up)" : "var(--down)";
        const r = topLabeled.has(p.gene) ? 5 : 3.6;
        return `<circle class="v-dot" data-idx="${{idx}}" cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{fill}}" fill-opacity="0.82" stroke="var(--surface)" stroke-width="1" style="cursor:pointer" />`;
      }}).join("");

      const labels = pts.filter((p) => topLabeled.has(p.gene)).map((p) => {{
        const xv = Number(p[activeContrast] ?? 0);
        const yv = Number(p.rank_percentile ?? 0);
        const cx = sx(xv);
        const cy = sy(yv);
        const dx = xv >= 0 ? 7 : -7;
        const anchor = xv >= 0 ? "start" : "end";
        return `<text x="${{(cx + dx).toFixed(1)}}" y="${{(cy + 3).toFixed(1)}}" text-anchor="${{anchor}}" fill="var(--ink)" font-size="10.5" font-weight="600">${{esc(p.gene)}}</text>`;
      }}).join("");

      const xAxisTitle = CONTRAST_LABELS[activeContrast] || activeContrast;
      box.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Transcriptional shift plot for ${{esc(item.label)}}">
          ${{gridLinesY}}
          ${{gridLinesX}}
          <line x1="${{M.left}}" y1="${{M.top + ph}}" x2="${{M.left + pw}}" y2="${{M.top + ph}}" stroke="var(--ink-muted)" stroke-width="1" />
          <line x1="${{M.left}}" y1="${{M.top}}" x2="${{M.left}}" y2="${{M.top + ph}}" stroke="var(--ink-muted)" stroke-width="1" />
          <text x="${{(M.left + pw / 2).toFixed(1)}}" y="${{H - 2}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10.5">${{esc(xAxisTitle)}}</text>
          <text x="14" y="${{(M.top + ph / 2).toFixed(1)}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10.5" transform="rotate(-90 14 ${{(M.top + ph / 2).toFixed(1)}})">Within-Sign Rank Percentile [0, 1]</text>
          ${{dots}}
          ${{labels}}
        </svg>`;

      box.querySelectorAll(".v-dot").forEach((el) => {{
        el.addEventListener("mousemove", (ev) => {{
          const p = pts[Number(el.dataset.idx)];
          const pctStr = p.rank_percentile === null || p.rank_percentile === undefined ? "N/A" : Number(p.rank_percentile).toFixed(3);
          const rankLabel = p.rank === null || p.rank === undefined ? "N/A" : `#${{Number(p.rank) + 1}}`;
          showTip(
            ev,
            `<strong>${{esc(p.gene)}}</strong> (${{esc(String(p.direction).toUpperCase())}} ${{esc(rankLabel)}} · pct ${{esc(pctStr)}})<br>` +
            `p − b: ${{esc(fmtNum(p.p_minus_b))}}<br>p − c: ${{esc(fmtNum(p.p_minus_c))}} · b − c: ${{esc(fmtNum(p.b_minus_c))}}<br>` +
            `Expr: ${{esc(Number(p.control).toFixed(3))}} → ${{esc(Number(p.baseline).toFixed(3))}} → ${{esc(Number(p.predicted).toFixed(3))}}`
          );
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }}

    // --- 5. Cross-Perturbation Szalai SVG Scatter Plot ---
    const szalaiXSel = document.getElementById("szalai-x-select");
    const szalaiYSel = document.getElementById("szalai-y-select");
    function renderSzalaiScatter() {{
      const box = document.getElementById("szalai-scatter-container");
      if (!box) return;
      const xKey = szalaiXSel ? szalaiXSel.value : "death";
      const yKey = szalaiYSel ? szalaiYSel.value : "target";
      const sField = PROGRAM_SCORE_KEY[activeContrast] || "score_model_increment";

      const pts = [];
      for (const item of DATA.items) {{
        if (!item.programs || !item.programs[xKey] || !item.programs[yKey]) continue;
        const xv = item.programs[xKey][sField];
        const yv = item.programs[yKey][sField];
        if (xv === null || xv === undefined || yv === null || yv === undefined) continue;
        pts.push({{
          item_id: item.item_id,
          label: item.label,
          x: Number(xv),
          y: Number(yv),
          n_degs: item.programs.n_degs ?? (item.n_up + item.n_down),
          l2_inc: item.programs.l2_model_increment ?? item.l2_p_minus_b,
        }});
      }}
      if (!pts.length) {{
        box.innerHTML = '<p class="mono-note">No NPZ-backed program scores available to plot.</p>';
        return;
      }}
      const W = 440, H = 240;
      const M = {{ top: 16, right: 20, bottom: 36, left: 48 }};
      const pw = W - M.left - M.right;
      const ph = H - M.top - M.bottom;

      const maxAbsX = Math.max(0.05, ...pts.map((p) => Math.abs(p.x))) * 1.2;
      const maxAbsY = Math.max(0.05, ...pts.map((p) => Math.abs(p.y))) * 1.2;
      const sx = (v) => M.left + ((v + maxAbsX) / (2 * maxAbsX)) * pw;
      const sy = (v) => M.top + ph - ((v + maxAbsY) / (2 * maxAbsY)) * ph;

      const x0 = sx(0).toFixed(1), y0 = sy(0).toFixed(1);
      const xLabel = xKey === "death" ? "Apoptosis S(" : "G2M Checkpoint S(";
      const yLabel = yKey === "target" ? "Target S(" : "Target T\\\\D S(";
      const cShort = activeContrast === "p_minus_b" ? "p−b" : (activeContrast === "p_minus_c" ? "p−c" : "b−c");

      const dots = pts.map((p, idx) => {{
        const isSel = p.item_id === selectedId;
        const cx = sx(p.x).toFixed(1);
        const cy = sy(p.y).toFixed(1);
        const fill = isSel ? "var(--accent)" : "var(--up)";
        const r = isSel ? 6 : 4.2;
        const sw = isSel ? 2 : 1;
        return `<circle class="sz-dot" data-idx="${{idx}}" cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{fill}}" fill-opacity="0.88" stroke="var(--ink)" stroke-width="${{sw}}" style="cursor:pointer" />`;
      }}).join("");

      const textLabels = pts.slice(0, 10).map((p) => {{
        const cx = sx(p.x);
        const cy = sy(p.y);
        const shortLbl = p.label.length > 14 ? p.label.slice(0, 13) + "…" : p.label;
        return `<text x="${{(cx + 6).toFixed(1)}}" y="${{(cy - 4).toFixed(1)}}" fill="var(--ink-muted)" font-size="9.5">${{esc(shortLbl)}}</text>`;
      }}).join("");

      box.innerHTML = `
        <svg class="chart-svg" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Cross-perturbation Szalai program sensitivity plot">
          <line x1="${{x0}}" y1="${{M.top}}" x2="${{x0}}" y2="${{M.top + ph}}" stroke="var(--rule)" stroke-width="1.2" />
          <line x1="${{M.left}}" y1="${{y0}}" x2="${{M.left + pw}}" y2="${{y0}}" stroke="var(--rule)" stroke-width="1.2" />
          <rect x="${{M.left}}" y="${{M.top}}" width="${{pw}}" height="${{ph}}" fill="none" stroke="var(--rule)" stroke-width="1" />
          <text x="${{(M.left + pw / 2).toFixed(1)}}" y="${{H - 6}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10">${{esc(xLabel + cShort + ")")}}</text>
          <text x="12" y="${{(M.top + ph / 2).toFixed(1)}}" text-anchor="middle" fill="var(--ink-muted)" font-size="10" transform="rotate(-90 12 ${{(M.top + ph / 2).toFixed(1)}})">${{esc(yLabel + cShort + ")")}}</text>
          ${{dots}}
          ${{textLabels}}
        </svg>`;

      box.querySelectorAll(".sz-dot").forEach((el) => {{
        el.addEventListener("mousemove", (ev) => {{
          const p = pts[Number(el.dataset.idx)];
          showTip(
            ev,
            `<strong>${{esc(p.label)}}</strong><br>` +
            `${{esc(yLabel + cShort + ")")}}: ${{esc(fmtNum(p.y, 4))}}<br>` +
            `${{esc(xLabel + cShort + ")")}}: ${{esc(fmtNum(p.x, 4))}}<br>` +
            `DEGs: ${{esc(p.n_degs)}} · ||p−b||₂: ${{esc(Number(p.l2_inc).toFixed(3))}}`
          );
        }});
        el.addEventListener("mouseleave", hideTip);
        el.addEventListener("click", () => {{
          const p = pts[Number(el.dataset.idx)];
          selectPerturbation(p.item_id);
        }});
      }});
    }}
    if (szalaiXSel) szalaiXSel.addEventListener("change", renderSzalaiScatter);
    if (szalaiYSel) szalaiYSel.addEventListener("change", renderSzalaiScatter);

    // --- 6. Selected Perturbation Inspector & WS-2 Program Panel ---
    function renderInspector(itemId) {{
      const item = DATA.items.find((i) => i.item_id === itemId);
      const metaEl = document.getElementById("inspector-meta");
      const promptEl = document.getElementById("inspector-prompt");
      const upEl = document.getElementById("inspector-up");
      const downEl = document.getElementById("inspector-down");
      const progBox = document.getElementById("programs-container");
      const progMeta = document.getElementById("programs-meta");
      const discBody = document.getElementById("programs-disclosure-body");
      if (!item) {{
        metaEl.textContent = "—";
        promptEl.textContent = "No completed perturbations available.";
        upEl.innerHTML = "";
        downEl.innerHTML = "";
        progMeta.textContent = "S(p − c) = S(p − b) + S(b − c) over fixed measured universe";
        progBox.innerHTML = '<p class="mono-note">Run at least one perturbation with NPZ vectors to compute program decompositions.</p>';
        if (discBody) discBody.innerHTML = "";
        return;
      }}
      const cosTxt = item.cos_p_minus_c_vs_b_minus_c !== null && item.cos_p_minus_c_vs_b_minus_c !== undefined
        ? ` · cos(p−c, b−c)=${{Number(item.cos_p_minus_c_vs_b_minus_c).toFixed(3)}}`
        : "";
      const stateTxt = item.parse_state && item.parse_state !== "ok" ? ` · ${{item.parse_state}}` : "";
      const fpTxt = item.execution_fingerprint ? ` · fp:${{item.execution_fingerprint}}` : "";
      const capTxt = item.at_token_cap ? " · at_token_cap" : (item.finish_reason ? ` · ${{item.finish_reason}}` : "");
      metaEl.textContent = `${{item.modality}} · +${{item.n_up}} / −${{item.n_down}} DEGs · ${{item.provenance_status}}${{fpTxt}}${{capTxt}}${{cosTxt}}${{stateTxt}}`;
      promptEl.textContent = item.perturbation_text || item.label;

      // Sort inspector gene lists dynamically by the active contrast
      const sortedUp = [...item.top_up].sort((a, b) => (Number(b[activeContrast] ?? 0) - Number(a[activeContrast] ?? 0)) || String(a.gene).localeCompare(String(b.gene)));
      const sortedDown = [...item.top_down].sort((a, b) => (Number(a[activeContrast] ?? 0) - Number(b[activeContrast] ?? 0)) || String(a.gene).localeCompare(String(b.gene)));
      const maxMag = Math.max(
        0.1,
        ...sortedUp.map((g) => Math.abs(Number(g[activeContrast] ?? 0))),
        ...sortedDown.map((g) => Math.abs(Number(g[activeContrast] ?? 0)))
      );
      const mkList = (arr, cls) => arr.length ? arr.slice(0, 6).map((g) => {{
        const v = Number(g[activeContrast] ?? 0);
        const pct = Math.min(100, (Math.abs(v) / maxMag) * 100).toFixed(1);
        return `<li class="gene-row"><span>${{esc(g.gene)}}</span><span class="gene-bar-track"><span class="gene-bar-fill ${{cls}}" style="width:${{pct}}%"></span></span><span class="num ${{cls}}-text">${{esc(fmtNum(v, 3))}}</span></li>`;
      }}).join("") : '<li class="mono-note">None</li>';

      upEl.innerHTML = mkList(sortedUp, "up");
      downEl.innerHTML = mkList(sortedDown, "down");

      if (!item.programs) {{
        progMeta.textContent = "S(p − c) = S(p − b) + S(b − c) over fixed measured universe";
        progBox.innerHTML = '<p class="mono-note">Full NPZ vector archive unavailable for this item — program scores require NPZ vectors.</p>';
        if (discBody) discBody.innerHTML = '<span class="mono-note">No NPZ-backed program metadata for this item.</span>';
        return;
      }}
      const pr = item.programs;
      const pm = DATA.program_meta || {{}};
      const sigMeta = pm.signatures || {{}};
      const itemOverlapCount = pr.overlap_count ?? pm.overlap_count ?? 0;
      const itemOverlapGenes = pr.overlap_genes ?? pm.overlap_genes ?? [];
      progMeta.textContent =
        String(item.label) +
        ` · T ∩ D overlap: ${{itemOverlapCount}} genes · ||p−b||₂=${{Number(pr.l2_model_increment ?? 0).toFixed(3)}}`;

      const cards = [
        ["Target Program", "target", pr.target],
        ["Target Excl. Death/Prolif (T \\\\ D)", "target_overlap_excluded", pr.target_overlap_excluded],
        ["Death Covariate (Szalai)", "death", pr.death],
        ["Proliferation Covariate (Szalai)", "proliferation", pr.proliferation],
      ];
      progBox.innerHTML = cards.filter(([, , p]) => Boolean(p)).map(([heading, sk, p]) => {{
        const sm = sigMeta[sk] || {{}};
        const sName = p.signature_name ?? sm.signature_name ?? sk;
        const sSize = p.signature_size ?? sm.signature_size ?? 0;
        const covN = p.coverage_n ?? 0;
        return `
        <div class="prog-card">
          <h3>${{esc(heading)}}</h3>
          <div class="mono-note" style="margin-bottom:6px">${{esc(sName)}} (${{esc(covN)}}/${{esc(sSize)}})</div>
          <div class="prog-row"><span>S(p − b) model:</span><strong>${{esc(fmtNum(p.score_model_increment, 4))}}</strong></div>
          <div class="prog-row"><span>S(b − c) baseline:</span><span>${{esc(fmtNum(p.score_baseline_shift, 4))}}</span></div>
          <div class="prog-row"><span>S(p − c) total:</span><span>${{esc(fmtNum(p.score_total, 4))}}</span></div>
        </div>`;
      }}).join("");

      if (discBody) {{
        const overlapList = itemOverlapGenes.length ? itemOverlapGenes.join(", ") : "None";
        const missingParts = ["target", "target_overlap_excluded", "death", "proliferation"].map((sk) => {{
          const sm = sigMeta[sk] || {{}};
          const p = pr[sk] || {{}};
          const miss = p.missing_genes ?? sm.missing_genes ?? [];
          const sName = p.signature_name ?? sm.signature_name ?? sk;
          const aliases = p.resolved_aliases ?? sm.resolved_aliases ?? {{}};
          const aliasTxt = Object.keys(aliases).length
            ? " · aliases: " + Object.entries(aliases).map(([k, v]) => `${{k}}→${{v}}`).join(", ")
            : "";
          return `<div><strong>${{esc(sName)}}</strong> missing (${{esc(miss.length)}}): ${{esc(miss.length ? miss.join(", ") : "None")}}${{esc(aliasTxt)}}</div>`;
        }}).join("");
        const contribLabels = {{
          target: "Top Target Contributors (p−b)",
          target_overlap_excluded: "Top T \\\\ D Contributors (p−b)",
          death: "Top Death Contributors (p−b)",
          proliferation: "Top Proliferation Contributors (p−b)",
        }};
        const contribHtml = ["target", "target_overlap_excluded", "death", "proliferation"].map((sk) => {{
          const p = pr[sk];
          if (!p || !p.top_contributors || !p.top_contributors.length) return "";
          const cList = p.top_contributors.map((c) => `${{c[0]}} (${{fmtNum(c[1], 3)}})`).join(", ");
          return `<div><strong>${{esc(contribLabels[sk])}}:</strong> ${{esc(cList)}}</div>`;
        }}).join("");
        discBody.innerHTML =
          `<div><strong>T ∩ D Overlap Genes (${{esc(itemOverlapCount)}}):</strong> ${{esc(overlapList)}}</div>` +
          contribHtml +
          missingParts;
      }}
    }}

    // --- 7. SVG Cross-Perturbation Comparison Matrix (Full NPZ, 3 Contrasts, Explicit Missingness) ---
    function renderHeatmap() {{
      const box = document.getElementById("heatmap-container");
      const hm = DATA.heatmap;
      if (hm.vectors_unavailable) {{
        box.innerHTML = '<p class="mono-note">Full NPZ vector archives are unavailable for this view; generate from a run directory with validated vectors/*.npz.</p>';
        return;
      }}
      if (hm.zero_increment_only) {{
        box.innerHTML = '<p class="mono-note">All completed perturbations have zero model increment (p − b = 0 across all genes).</p>';
        return;
      }}
      if (!hm.genes.length || !hm.rows.length) {{
        box.innerHTML = '<p class="mono-note">Run at least one perturbation to render the comparison matrix.</p>';
        return;
      }}
      const labelW = 196;
      const cellW = 38;
      const cellH = 26;
      const topPad = 68;
      const W = Math.max(580, labelW + hm.genes.length * cellW + 24);
      const H = topPad + hm.rows.length * cellH + 16;
      const maxAbs = Math.max(0.05, Number(hm.max_abs[activeContrast] ?? 0.25));

      const colHeaders = hm.genes.map((g, ci) => {{
        const x = labelW + ci * cellW + cellW / 2;
        return `<text x="${{x}}" y="${{topPad - 8}}" text-anchor="start" fill="var(--ink-muted)" font-size="10.5" transform="rotate(-48 ${{x}} ${{topPad - 8}})">${{esc(g)}}</text>`;
      }}).join("");

      const rowsSvg = hm.rows.map((row, ri) => {{
        const y = topPad + ri * cellH;
        const hasCtxSuffix = row.display_label && row.display_label !== row.label && row.context_tag;
        const baseShort = row.label.length > 18 ? row.label.slice(0, 17) + "…" : row.label;
        const lbl = hasCtxSuffix ? `${{baseShort}} (${{row.context_tag}})` : (row.label.length > 26 ? row.label.slice(0, 25) + "…" : row.label);
        const fullTitle = row.display_label || row.label;
        const cells = row.cells.map((c, ci) => {{
          const x = labelW + ci * cellW;
          const val = c[activeContrast];
          const isAbsent = c.state === "absent_from_assay" || c.state === "vector_unavailable" || val === null || val === undefined;
          const isBaselineOnly = c.state === "unmentioned_baseline_only";
          let fill = "var(--surface-alt)";
          let opacity = "0.55";
          let stroke = "none";
          let dash = "";
          if (isAbsent) {{
            fill = "var(--surface-alt)";
            opacity = "0.35";
            stroke = "var(--rule)";
            dash = 'stroke-dasharray="2 2"';
          }} else if (Math.abs(val) < 1e-6) {{
            fill = "var(--surface-alt)";
            opacity = "0.75";
            if (isBaselineOnly) {{
              stroke = "var(--rule)";
              dash = 'stroke-dasharray="2 2"';
            }}
          }} else {{
            const intensity = Math.min(1, Math.abs(val) / maxAbs);
            fill = val >= 0 ? "var(--up)" : "var(--down)";
            opacity = (0.14 + 0.86 * intensity).toFixed(2);
            if (isBaselineOnly) {{
              stroke = "var(--ink-muted)";
              dash = 'stroke-dasharray="2 2"';
            }}
          }}
          return `<rect class="hm-cell" data-ri="${{ri}}" data-ci="${{ci}}" x="${{x + 1}}" y="${{y + 1}}" width="${{cellW - 2}}" height="${{cellH - 2}}" rx="3" fill="${{fill}}" fill-opacity="${{opacity}}" stroke="${{stroke}}" ${{dash}} style="cursor:pointer" />`;
        }}).join("");
        return `<g class="hm-row" data-item-id="${{esc(row.item_id)}}"><text x="${{labelW - 10}}" y="${{y + cellH / 2 + 4}}" text-anchor="end" fill="var(--ink)" font-size="11.5" aria-label="${{esc(fullTitle)}}" style="cursor:pointer"><title>${{esc(fullTitle)}}</title>${{esc(lbl)}}</text>${{cells}}</g>`;
      }}).join("");

      box.innerHTML = `<svg class="chart-svg" style="min-width:${{W}}px" viewBox="0 0 ${{W}} ${{H}}" role="img" aria-label="Perturbation by gene comparison heatmap">${{colHeaders}}${{rowsSvg}}</svg>`;

      box.querySelectorAll(".hm-cell").forEach((el) => {{
        el.addEventListener("mousemove", (ev) => {{
          const row = hm.rows[Number(el.dataset.ri)];
          const c = row.cells[Number(el.dataset.ci)];
          const pctStr = c.rank_percentile === null || c.rank_percentile === undefined ? "N/A" : Number(c.rank_percentile).toFixed(3);
          let rankStr = "unmentioned";
          if (c.direction === "ambiguous") {{
            rankStr = "dropped (ambiguous dual-sign) · rank N/A";
          }} else if (c.rank !== null && c.rank !== undefined) {{
            rankStr = `${{String(c.direction).toUpperCase()}} #${{Number(c.rank) + 1}} (pct ${{pctStr}})`;
          }}
          showTip(
            ev,
            `<strong>${{esc(row.display_label || row.label)}}</strong><br>` +
            `Context: <code>${{esc(row.context_tag || "")}}</code><br>` +
            `Gene: <strong>${{esc(c.gene)}}</strong> · <code>${{esc(c.state)}}</code><br>` +
            `p − b: ${{esc(fmtNum(c.p_minus_b))}} · p − c: ${{esc(fmtNum(c.p_minus_c))}} · b − c: ${{esc(fmtNum(c.b_minus_c))}}<br>` +
            `Rank: ${{esc(rankStr)}}`
          );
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

    // --- 8. Selection Coordination ---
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
      renderSzalaiScatter();
    }}

    if (pertSelect) {{
      pertSelect.addEventListener("change", () => selectPerturbation(pertSelect.value));
    }}
    document.querySelectorAll(".row-select-btn").forEach((btn) => {{
      btn.addEventListener("click", () => selectPerturbation(btn.dataset.selectId));
    }});

    // --- 9. Modern Web Guidance Sortable Table ---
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

    // --- 10. Search & Modality Filtering ---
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

    // --- 11. RFC-4180 Unicode-NFKC Formula-Safe Offline CSV & JSON Export ---
    function csvCell(val) {{
      if (val === null || val === undefined) return "";
      if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
      let s = String(val);
      const norm = typeof s.normalize === "function" ? s.normalize("NFKC") : s;
      if (/^[\\t\\r\\n ]*[=+\\-@]|^[\\t\\r\\n]/.test(s) || /^[\\t\\r\\n ]*[=+\\-@]|^[\\t\\r\\n]/.test(norm)) {{
        s = "'" + s;
      }}
      if (/[",\\r\\n]/.test(s)) {{
        return '"' + s.replace(/"/g, '""') + '"';
      }}
      return s;
    }}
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
      const cols = [
        "item_id", "label", "modality", "parse_state", "provenance_status", "execution_fingerprint",
        "finish_reason", "at_token_cap", "n_up", "n_down",
        "max_abs_p_minus_b", "max_abs_lfc", "max_abs_b_minus_c", "l2_p_minus_b",
        "cos_p_minus_c_vs_b_minus_c", "latency_ms",
        "target_program_p_minus_b", "target_program_excl_death_prolif_p_minus_b",
        "death_program_p_minus_b", "proliferation_program_p_minus_b",
      ];
      const lines = [cols.map(csvCell).join(",")];
      for (const item of DATA.items) {{
        const row = {{
          ...item,
          target_program_p_minus_b: item.programs?.target?.score_model_increment ?? "",
          target_program_excl_death_prolif_p_minus_b: item.programs?.target_overlap_excluded?.score_model_increment ?? "",
          death_program_p_minus_b: item.programs?.death?.score_model_increment ?? "",
          proliferation_program_p_minus_b: item.programs?.proliferation?.score_model_increment ?? "",
        }};
        lines.push(cols.map((c) => csvCell(row[c])).join(","));
      }}
      downloadBlob(`${{DATA.run_id}}-summary.csv`, lines.join("\\r\\n") + "\\r\\n", "text/csv;charset=utf-8");
    }});
    document.getElementById("export-genes-csv-btn").addEventListener("click", () => {{
      const cols = [
        "item_id", "label", "gene", "direction", "rank", "within_sign_rank_percentile",
        "p_minus_b", "p_minus_c", "b_minus_c", "control_expr", "baseline_expr", "predicted_expr",
      ];
      const lines = [cols.map(csvCell).join(",")];
      for (const item of DATA.items) {{
        for (const rawRow of (item.volcano || [])) {{
          const p = unpackVolcanoRow(rawRow);
          const vals = [
            item.item_id,
            item.label,
            p.gene,
            p.direction,
            p.rank === null || p.rank === undefined ? "N/A" : p.rank,
            p.rank_percentile === null || p.rank_percentile === undefined ? "N/A" : p.rank_percentile,
            p.p_minus_b,
            p.p_minus_c,
            p.b_minus_c,
            p.control,
            p.baseline,
            p.predicted,
          ];
          lines.push(vals.map(csvCell).join(","));
        }}
      }}
      downloadBlob(`${{DATA.run_id}}-genes.csv`, lines.join("\\r\\n") + "\\r\\n", "text/csv;charset=utf-8");
    }});

    renderHeatmap();
    renderSzalaiScatter();
    if (selectedId) selectPerturbation(selectedId);
  }})();
  </script>
</body>
</html>
"""


def generate_report(
    run_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    expected_fingerprints: dict[str, str] | None = None,
    expected_control_digests: dict[str, str] | None = None,
    allow_mixed_provenance: bool = False,
) -> Path:
    """Deterministically generate report.html from one consistent locked manifest+results+NPZ snapshot."""
    import hashlib

    store = RunStore(run_dir)
    with store.acquire_lock():
        manifest_bytes_before = store.manifest_path.read_bytes()
        manifest_sha_before = hashlib.sha256(manifest_bytes_before).hexdigest()
        manifest = store.load_manifest()
        eff_fps = expected_fingerprints
        eff_ctrls = expected_control_digests
        if manifest.schema_version != "1.0":
            if eff_fps is None:
                eff_fps = store.resolve_expected_fingerprints(manifest)
            if eff_ctrls is None:
                eff_ctrls = store.resolve_expected_control_digests(manifest)

        latest = store.load_latest_results(
            require_valid_vectors=False,
            expected_fingerprints=eff_fps,
            expected_control_digests=eff_ctrls,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        ordered_records = [
            latest[spec.item_id] for spec in manifest.perturbations if spec.item_id in latest
        ]
        analysis = analyze_run(
            store,
            expected_fingerprints=eff_fps,
            expected_control_digests=eff_ctrls,
            allow_mixed_provenance=allow_mixed_provenance,
            records_snapshot=latest,
            write_sidecar=False,
        )
        plate_plan_obj: dict[str, Any] | None = None
        plate_plan_warning: str | None = None
        plate_plan_path = store.run_dir / "plate_plan.json"
        if plate_plan_path.is_file():
            from cellscreen.plate import validate_plate_plan_for_run

            try:
                loaded_pp = json.loads(plate_plan_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                plate_plan_warning = f"Invalid plate_plan.json: {exc}"
            else:
                ok_pp, pp_err = validate_plate_plan_for_run(
                    loaded_pp,
                    manifest,
                    latest,
                    manifest_sha256=manifest_sha_before,
                    csv_path=store.run_dir / "plate_map.csv",
                    store=store,
                    require_paired_csv=True,
                )
                if ok_pp:
                    plate_plan_obj = loaded_pp
                else:
                    plate_plan_warning = pp_err or "Invalid or stale plate_plan.json."
        from cellscreen.evidence import render_evidence
        from cellscreen.plate_readings import render_plate_readings

        html_content = render_report_html(
            manifest,
            ordered_records,
            store=store,
            analysis=analysis,
            expected_fingerprints=eff_fps,
            plate_plan=plate_plan_obj,
            plate_plan_warning=plate_plan_warning,
            evidence_section=render_evidence(store, ordered_records, manifest_sha_before),
            plate_readings_section=render_plate_readings(store, plate_plan_obj, manifest_sha_before),
        )

        target = Path(output_path).expanduser().resolve() if output_path else store.report_path
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".report.", suffix=".html", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(html_content)
                fh.flush()
                os.fsync(fh.fileno())
            # Guard against concurrent reinit/reset between snapshot and final atomic publication
            if not store.manifest_path.is_file():
                raise RuntimeError("Run manifest disappeared before report publication.")
            manifest_sha_after = hashlib.sha256(store.manifest_path.read_bytes()).hexdigest()
            if manifest_sha_after != manifest_sha_before:
                raise RuntimeError(
                    "Run manifest changed during report generation; aborting stale report publish."
                )
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return target

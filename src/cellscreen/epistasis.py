"""WS-5 signed prior-corrected transcriptional epistasis and Endpoint 4 evaluator.

Computes raw interaction ``Delta = y_AB - y_A - y_B + c = (c - b) + (r_AB - r_A - r_B)``,
explicit shared prior ``c - b``, and signed prior-corrected interaction
``Delta - (c - b) = r_AB - r_A - r_B`` for strictly matched quadruples, alongside pre-average
per-arm zero-floor flags, per-arm ``at_token_cap`` flags reconciled against token counts and
recorded separately from ``finish_reason``, validated three-arm replicate uncertainty propagation,
a reproducible run-to-truth Norman evaluation entry point, and Section 4A Endpoint 4 gating.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import (
    _resolve_spec_dose_um,
    normalize_dose_to_um,
    parse_concentration_string,
)
from cellscreen.eval import is_all_equal, pearson_safe
from cellscreen.schemas import (
    PerturbationComponent,
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
)
from cellscreen.store import RunStore, compute_gene_order_sha256

DEFAULT_NORMAN_HELDOUT_FRACTION = 0.25
DEFAULT_EPISTASIS_BOOTSTRAP_N = 1000
DEFAULT_EPISTASIS_BOOTSTRAP_SEED = 42
DEFAULT_MIN_VALID_COMBOS = 10
DEFAULT_MIN_VALID_RATE = 0.90

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _is_valid_sha256(value: str | None) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value.strip().lower()) is not None


def _require_strict_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    return ival


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}.")
    return fval


def _require_1d_finite(arr: np.ndarray, name: str, expected_len: int | None = None) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {a.shape}.")
    if expected_len is not None and a.shape[0] != expected_len:
        raise ValueError(f"{name} length {a.shape[0]} != expected {expected_len}.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values.")
    return a


def _reconcile_at_token_cap(
    at_token_cap: bool | None,
    completion_tokens: int | None,
    effective_cap: int | None,
) -> bool | None:
    """Reconcile explicit at_token_cap flag against recorded token counts without masking unknown."""
    count_hit: bool | None = None
    if completion_tokens is not None and effective_cap is not None:
        count_hit = int(completion_tokens) >= int(effective_cap)
    if count_hit is True:
        # Token counts showing cap reached override a stale False flag
        return True
    if at_token_cap is True:
        return True
    if count_hit is False:
        return False
    if at_token_cap is False:
        return False
    return None


def propagate_three_arm_uncertainty(
    r_a_reps: np.ndarray,
    r_b_reps: np.ndarray,
    r_ab_reps: np.ndarray,
    *,
    replicate_design_valid: bool = True,
    replicate_design_reason: str | None = None,
) -> dict[str, Any]:
    """Propagate independent three-arm standard error for Delta_corr = r_AB - r_A - r_B.

    Requires at least 2 validated independent replicates per arm (sample variance ddof=1).
    Returns ``available=False`` and ``se_vector=None`` when any arm lacks >= 2 valid replicates.
    """
    a = np.asarray(r_a_reps, dtype=np.float64)
    b = np.asarray(r_b_reps, dtype=np.float64)
    ab = np.asarray(r_ab_reps, dtype=np.float64)
    for name, mat in (("r_a_reps", a), ("r_b_reps", b), ("r_ab_reps", ab)):
        if mat.ndim != 2:
            raise ValueError(f"{name} must be 2D (n_replicates, n_genes), got shape {mat.shape}.")
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"{name} contains non-finite values.")
    if not (a.shape[1] == b.shape[1] == ab.shape[1]):
        raise ValueError(
            f"Gene dimension mismatch across arm replicates: A={a.shape[1]}, B={b.shape[1]}, AB={ab.shape[1]}."
        )

    n_a, n_b, n_ab = int(a.shape[0]), int(b.shape[0]), int(ab.shape[0])
    if not replicate_design_valid:
        return {
            "available": False,
            "n_replicates": {"A": n_a, "B": n_b, "AB": n_ab},
            "se_vector": None,
            "mean_se": None,
            "max_se": None,
            "reason": replicate_design_reason or "Invalid/non-independent replicate design.",
        }
    if n_a < 2 or n_b < 2 or n_ab < 2:
        return {
            "available": False,
            "n_replicates": {"A": n_a, "B": n_b, "AB": n_ab},
            "se_vector": None,
            "mean_se": None,
            "max_se": None,
            "reason": "Requires >= 2 independent replicates on each arm (A, B, AB) to estimate variance.",
        }

    var_mean_a = np.var(a, axis=0, ddof=1) / n_a
    var_mean_b = np.var(b, axis=0, ddof=1) / n_b
    var_mean_ab = np.var(ab, axis=0, ddof=1) / n_ab
    se_vec = np.sqrt(var_mean_ab + var_mean_a + var_mean_b)
    return {
        "available": True,
        "n_replicates": {"A": n_a, "B": n_b, "AB": n_ab},
        "se_vector": se_vec,
        "mean_se": float(np.mean(se_vec)) if se_vec.size else 0.0,
        "max_se": float(np.max(se_vec)) if se_vec.size else 0.0,
        "reason": None,
    }


def _arm_cap_summary(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {
            "at_token_cap": None,
            "finish_reason": "unknown",
            "completion_tokens": None,
            "effective_max_new_tokens": None,
            "length_truncated": False,
            "cap_or_length_flagged": False,
            "cap_evidence_unknown": True,
        }
    comp = meta.get("completion_tokens")
    cap = meta.get("effective_max_new_tokens")
    raw_at_cap = meta.get("at_token_cap")
    at_cap = _reconcile_at_token_cap(
        None if raw_at_cap is None else bool(raw_at_cap),
        int(comp) if comp is not None else None,
        int(cap) if cap is not None else None,
    )
    raw_fr = meta.get("finish_reason")
    finish_reason = str(raw_fr).strip() if (isinstance(raw_fr, str) and raw_fr.strip()) else "unknown"
    length_trunc = finish_reason == "length"
    return {
        "at_token_cap": at_cap,
        "finish_reason": finish_reason,
        "completion_tokens": int(comp) if comp is not None else None,
        "effective_max_new_tokens": int(cap) if cap is not None else None,
        "length_truncated": length_trunc,
        "cap_or_length_flagged": bool(at_cap is True or length_trunc),
        "cap_evidence_unknown": bool(at_cap is None),
    }


def compute_interaction_contrast(
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab: np.ndarray,
    *,
    measured_mask: np.ndarray | None = None,
    arm_meta: dict[str, dict[str, Any]] | None = None,
    r_a_reps: np.ndarray | None = None,
    r_b_reps: np.ndarray | None = None,
    r_ab_reps: np.ndarray | None = None,
    y_a_reps: np.ndarray | None = None,
    y_b_reps: np.ndarray | None = None,
    y_ab_reps: np.ndarray | None = None,
    replicate_design_valid: bool = True,
    replicate_design_reason: str | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    """Compute signed prior-corrected interaction contrast for a matched (c, b, y_A, y_B, y_AB) quadruple.

    Per-arm zero-floor flags are evaluated on pre-averaged replicate matrices when supplied so a
    positive replicate never hides another replicate that hit the zero floor.
    """
    n_genes = len(genes)
    if n_genes == 0:
        raise ValueError("genes must be non-empty.")
    upper_genes = [g.upper() for g in genes]
    if len(set(upper_genes)) != n_genes:
        raise ValueError("Duplicate gene symbols detected in interaction contrast input.")

    c = _require_1d_finite(ctrl_expr, "ctrl_expr", n_genes)
    b = _require_1d_finite(baseline_expr, "baseline_expr", n_genes)
    ya = _require_1d_finite(y_a, "y_a", n_genes)
    yb = _require_1d_finite(y_b, "y_b", n_genes)
    yab = _require_1d_finite(y_ab, "y_ab", n_genes)

    if measured_mask is not None:
        mask = np.asarray(measured_mask, dtype=np.bool_)
        if mask.ndim != 1 or mask.shape[0] != n_genes:
            raise ValueError(f"measured_mask shape {mask.shape} != ({n_genes},).")
    else:
        mask = np.ones(n_genes, dtype=np.bool_)

    r_a = ya - b
    r_b = yb - b
    r_ab = yab - b
    prior = c - b
    delta_raw = yab - ya - yb + c
    delta_corr = delta_raw - prior
    delta_corr_direct = r_ab - r_a - r_b
    max_algebra_diff = float(np.max(np.abs(delta_corr - delta_corr_direct)))

    # Compute zero-floor flags BEFORE averaging across replicates when replicate expression matrices exist
    m_count = int(np.sum(mask))
    ctrl_zero = (c == 0.0) & mask
    if y_a_reps is not None:
        a_zero = np.any(np.asarray(y_a_reps, dtype=np.float64) == 0.0, axis=0) & mask
    else:
        a_zero = (ya == 0.0) & mask
    if y_b_reps is not None:
        b_zero = np.any(np.asarray(y_b_reps, dtype=np.float64) == 0.0, axis=0) & mask
    else:
        b_zero = (yb == 0.0) & mask
    if y_ab_reps is not None:
        ab_zero = np.any(np.asarray(y_ab_reps, dtype=np.float64) == 0.0, axis=0) & mask
    else:
        ab_zero = (yab == 0.0) & mask

    a_clamped = a_zero & (b > 0.0)
    b_clamped = b_zero & (b > 0.0)
    ab_clamped = ab_zero & (b > 0.0)
    any_arm_zero = a_zero | b_zero | ab_zero

    zero_floor_flags = {
        "n_measured_genes": m_count,
        "computed_before_replicate_averaging": bool(
            y_a_reps is not None or y_b_reps is not None or y_ab_reps is not None
        ),
        "ctrl_zero_count": int(np.sum(ctrl_zero)),
        "arm_A_zero_count": int(np.sum(a_zero)),
        "arm_B_zero_count": int(np.sum(b_zero)),
        "arm_AB_zero_count": int(np.sum(ab_zero)),
        "arm_A_clamped_from_positive_baseline_count": int(np.sum(a_clamped)),
        "arm_B_clamped_from_positive_baseline_count": int(np.sum(b_clamped)),
        "arm_AB_clamped_from_positive_baseline_count": int(np.sum(ab_clamped)),
        "any_arm_zero_fraction": float(np.sum(any_arm_zero) / m_count) if m_count > 0 else 0.0,
    }

    am = arm_meta or {}
    arm_caps = {
        "A": _arm_cap_summary(am.get("A")),
        "B": _arm_cap_summary(am.get("B")),
        "AB": _arm_cap_summary(am.get("AB")),
    }
    any_at_cap = any(arm_caps[k]["at_token_cap"] is True for k in ("A", "B", "AB"))
    any_cap_unknown = any(arm_caps[k]["at_token_cap"] is None for k in ("A", "B", "AB"))
    any_len_trunc = any(arm_caps[k]["length_truncated"] for k in ("A", "B", "AB"))

    uncertainty: dict[str, Any]
    se_vec: np.ndarray | None = None
    if r_a_reps is not None and r_b_reps is not None and r_ab_reps is not None:
        uncertainty = propagate_three_arm_uncertainty(
            r_a_reps,
            r_b_reps,
            r_ab_reps,
            replicate_design_valid=replicate_design_valid,
            replicate_design_reason=replicate_design_reason,
        )
        se_vec = uncertainty.get("se_vector")
        if se_vec is not None and np.any(mask):
            se_masked = se_vec[mask]
            uncertainty["mean_se"] = float(np.mean(se_masked))
            uncertainty["max_se"] = float(np.max(se_masked))
        elif se_vec is not None:
            uncertainty["mean_se"] = None
            uncertainty["max_se"] = None
    else:
        uncertainty = {
            "available": False,
            "n_replicates": {"A": 1, "B": 1, "AB": 1},
            "se_vector": None,
            "mean_se": None,
            "max_se": None,
            "reason": "Single-replicate arms; pass validated multi-seed replicate matrices for 3-arm SE.",
        }

    measured_idx = np.flatnonzero(mask)
    if measured_idx.size > 0:
        dc_m = delta_corr[measured_idx]
        dr_m = delta_raw[measured_idx]
        pr_m = prior[measured_idx]
        l2_corr = float(np.linalg.norm(dc_m))
        l2_raw = float(np.linalg.norm(dr_m))
        l2_prior = float(np.linalg.norm(pr_m))
        max_abs_corr = float(np.max(np.abs(dc_m)))
        max_abs_raw = float(np.max(np.abs(dr_m)))
        max_abs_prior = float(np.max(np.abs(pr_m)))
        order = sorted(
            measured_idx.tolist(),
            key=lambda gi: (-abs(float(delta_corr[gi])), upper_genes[gi]),
        )
    else:
        l2_corr = l2_raw = l2_prior = 0.0
        max_abs_corr = max_abs_raw = max_abs_prior = 0.0
        order = []

    top_genes: list[dict[str, Any]] = []
    for gi in order[:top_k]:
        zf_arms: list[str] = []
        if bool(ctrl_zero[gi]):
            zf_arms.append("ctrl")
        if bool(a_zero[gi]):
            zf_arms.append("A")
        if bool(b_zero[gi]):
            zf_arms.append("B")
        if bool(ab_zero[gi]):
            zf_arms.append("AB")
        entry: dict[str, Any] = {
            "gene": upper_genes[gi],
            "delta_corrected": float(delta_corr[gi]),
            "delta_raw": float(delta_raw[gi]),
            "prior_c_minus_b": float(prior[gi]),
            "r_A": float(r_a[gi]),
            "r_B": float(r_b[gi]),
            "r_AB": float(r_ab[gi]),
            "zero_floor_arms": zf_arms,
        }
        if se_vec is not None:
            se_val = float(se_vec[gi])
            entry["se_delta_corrected"] = se_val
            entry["z_score"] = float(delta_corr[gi] / se_val) if se_val > 0.0 else None
        top_genes.append(entry)

    uncertainty_summary = {k: v for k, v in uncertainty.items() if k != "se_vector"}
    return {
        "genes": upper_genes,
        "measured_mask": mask,
        "delta_raw": delta_raw,
        "prior_c_minus_b": prior,
        "delta_corrected": delta_corr,
        "max_algebra_discrepancy": max_algebra_diff,
        "summary": {
            "n_measured_genes": m_count,
            "l2_delta_corrected": l2_corr,
            "l2_delta_raw": l2_raw,
            "l2_prior_c_minus_b": l2_prior,
            "max_abs_delta_corrected": max_abs_corr,
            "max_abs_delta_raw": max_abs_raw,
            "max_abs_prior_c_minus_b": max_abs_prior,
            "zero_floor_flags": zero_floor_flags,
            "arm_token_cap_flags": arm_caps,
            "any_arm_at_token_cap": any_at_cap,
            "any_arm_cap_evidence_unknown": any_cap_unknown,
            "any_arm_length_truncated": any_len_trunc,
            "excluded_by_cap_or_length": bool(any_at_cap or any_cap_unknown or any_len_trunc),
            "three_arm_uncertainty": uncertainty_summary,
            "top_interaction_genes": top_genes,
        },
        "se_vector": se_vec,
    }


def _component_signature_key(
    comp: PerturbationComponent,
    *,
    dataset: str,
    crispr_direction_mode: str,
    spec_for_single_dose_check: PerturbationSpec | None = None,
) -> tuple[Any, ...]:
    if comp.modality == "small_molecule":
        if spec_for_single_dose_check is not None:
            # Reuse WS-3 typed-dose vs prompted-concentration conflict validator
            dose_um = _resolve_spec_dose_um(spec_for_single_dose_check)
        else:
            parsed_conc = parse_concentration_string(comp.concentration) if comp.concentration else None
            dose_um = (
                normalize_dose_to_um(parsed_conc[0], parsed_conc[1])
                if parsed_conc is not None
                else None
            )
        conc_key: Any = (
            round(dose_um, 9) if dose_um is not None else (comp.concentration or "").strip().lower()
        )
        return (
            "small_molecule",
            (comp.drug_name or "").strip().lower(),
            (comp.smiles or "").strip(),
            conc_key,
        )
    if comp.modality == "crispr":
        if comp.direction is not None:
            eff_dir = comp.direction
        elif crispr_direction_mode == "dataset_aware" and dataset == "norman":
            eff_dir = "activation"
        else:
            eff_dir = "knockdown"
        return ("crispr", (comp.gene or "").strip().upper(), eff_dir, (comp.kg_sentence or "").strip())
    if comp.modality == "cytokine":
        return ("cytokine", (comp.gene or "").strip().upper(), (comp.kg_sentence or "").strip())
    if comp.modality == "clinical":
        return ("clinical", (comp.treatment or "").strip())
    return ("raw", (comp.raw_text or "").strip())


def _exposure_key(spec: PerturbationSpec) -> float | None:
    raw = (spec.metadata or {}).get("exposure_hours")
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError("metadata.exposure_hours cannot be bool.")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid exposure_hours={raw!r}.")
    return round(val, 9)


def _vehicle_key(spec: PerturbationSpec) -> str | None:
    meta = spec.metadata or {}
    for k in ("vehicle", "vehicle_id", "control_vehicle"):
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    return None


def _match_context_key(
    manifest: RunManifest,
    spec: PerturbationSpec,
    rec: ScreenResultRecord,
) -> tuple[Any, ...]:
    eff_gen = manifest.effective_generation_for(spec)
    return (
        manifest.dataset,
        int(rec.cell_idx),
        rec.control_sha256 or manifest.control_pack_sha256 or "",
        rec.decoder_sha256 or "",
        rec.mean_delta_sha256 or "",
        rec.expression_scale or "",
        rec.server_backend or "",
        rec.server_model or "",
        rec.checkpoint_sha256 or "",
        _vehicle_key(spec),
        _exposure_key(spec),
        float(rec.effective_temperature if rec.effective_temperature is not None else eff_gen.temperature),
        int(rec.effective_max_tokens if rec.effective_max_tokens is not None else eff_gen.max_new_tokens),
        float(rec.effective_top_p if rec.effective_top_p is not None else eff_gen.top_p),
        rec.effective_top_k if rec.effective_top_k is not None else (eff_gen.top_k if manifest.send_top_k else None),
        manifest.effective_prompt_sort_mode(),
        rec.parse_mode or manifest.effective_parse_mode(),
        rec.collision_policy or manifest.effective_collision_policy(),
        manifest.effective_crispr_direction_mode(),
    )


def _validate_arm_replicate_design(
    a_list: list[dict[str, Any]],
    b_list: list[dict[str, Any]],
    ab_list: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Verify every arm with >=2 entries has distinct non-null (seed, replicate_tag) identities."""
    for arm_name, entries in (("A", a_list), ("B", b_list), ("AB", ab_list)):
        if len(entries) < 2:
            continue
        identities: set[tuple[Any, Any]] = set()
        for ent in entries:
            rep_id = (ent["effective_seed"], ent["replicate_tag"])
            if rep_id == (None, None):
                return (
                    False,
                    f"Arm {arm_name} has multiple rows lacking distinct seed/replicate_tag identity.",
                )
            if rep_id in identities:
                return (
                    False,
                    f"Arm {arm_name} has duplicate replicate identity {rep_id!r}; cannot treat as independent.",
                )
            identities.add(rep_id)
    return True, None


def _merge_arm_cap_strict(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-replicate cap flags preserving unknown (never turning mixed False+None into False)."""
    reconciled = [
        _reconcile_at_token_cap(
            e["meta"]["at_token_cap"],
            e["meta"]["completion_tokens"],
            e["meta"]["effective_max_new_tokens"],
        )
        for e in entries
    ]
    if any(x is True for x in reconciled):
        merged_at_cap: bool | None = True
    elif any(x is None for x in reconciled):
        merged_at_cap = None
    else:
        merged_at_cap = False

    any_len = any(e["meta"]["finish_reason"] == "length" for e in entries)
    reasons = sorted({e["meta"]["finish_reason"] or "unknown" for e in entries})
    # Preserve unknown aggregate completion_tokens when ANY contributing replicate is missing its count
    if any(e["meta"]["completion_tokens"] is None for e in entries):
        agg_comp_tokens: int | None = None
    else:
        agg_comp_tokens = max(int(e["meta"]["completion_tokens"]) for e in entries)
    return {
        "at_token_cap": merged_at_cap,
        "finish_reason": "length" if any_len else (reasons[0] if len(reasons) == 1 else ",".join(reasons)),
        "completion_tokens": agg_comp_tokens,
        "effective_max_new_tokens": entries[0]["meta"]["effective_max_new_tokens"],
    }


def _collect_matched_run_quadruples(
    run_dir: str | Path,
) -> tuple[RunManifest, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and strictly match combinatorial quadruples (A, B, AB) from a validated run."""
    store = RunStore(run_dir)
    manifest = store.load_manifest()
    eff_fps = (
        store.resolve_expected_fingerprints(manifest)
        if manifest.schema_version != "1.0"
        else None
    )
    eff_ctrls = (
        store.resolve_expected_control_digests(manifest)
        if manifest.schema_version != "1.0"
        else None
    )
    latest = store.load_latest_results(
        require_valid_vectors=True,
        expected_fingerprints=eff_fps,
        expected_control_digests=eff_ctrls,
    )
    spec_by_id = {s.item_id: s for s in manifest.perturbations}
    pack_cells = (
        store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
    )
    require_sha = manifest.schema_version != "1.0"
    dir_mode = manifest.effective_crispr_direction_mode()

    single_arms: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    combo_arms: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    unmatched: list[dict[str, Any]] = []

    for iid, rec in sorted(latest.items()):
        if rec.status != "ok":
            continue
        spec = spec_by_id.get(iid)
        if spec is None:
            continue
        val, arrays = store.load_and_validate_record_vectors(rec, require_sha256=require_sha)
        if not val.is_valid or arrays is None:
            continue

        genes = arrays["genes"]
        gene_sha = rec.gene_order_sha256 or compute_gene_order_sha256(genes)
        measured_mask: np.ndarray | None = None
        if pack_cells is not None:
            if rec.cell_idx not in pack_cells:
                raise ValueError(
                    f"cell_idx={rec.cell_idx} missing from controls pack in '{store.run_dir}'."
                )
            cc = pack_cells[rec.cell_idx]
            if cc.measured_mask is not None:
                m_set = {
                    g.upper()
                    for g, keep in zip(cc.genes, cc.measured_mask, strict=True)
                    if bool(keep)
                }
                measured_mask = np.asarray([g.upper() in m_set for g in genes], dtype=np.bool_)

        ctx = _match_context_key(manifest, spec, rec)
        eff_gen = manifest.effective_generation_for(spec)
        eff_cap = rec.effective_max_tokens or eff_gen.max_new_tokens
        reconciled_cap = _reconcile_at_token_cap(rec.at_token_cap, rec.completion_tokens, eff_cap)
        arm_payload = {
            "item_id": iid,
            "label": rec.label,
            "genes": genes,
            "gene_order_sha256": gene_sha,
            "ctrl_f32": arrays["ctrl_expr"],
            "base_f32": arrays["baseline"],
            "ctrl": arrays["ctrl_expr"].astype(np.float64),
            "base": arrays["baseline"].astype(np.float64),
            "pred": arrays["predicted_expr"].astype(np.float64),
            "measured_mask": measured_mask,
            "effective_seed": rec.effective_seed if rec.effective_seed is not None else eff_gen.seed,
            "replicate_tag": spec.replicate_tag,
            "server_backend": rec.server_backend,
            "server_model": rec.server_model,
            "checkpoint_sha256": rec.checkpoint_sha256,
            "execution_fingerprint": rec.execution_fingerprint,
            "meta": {
                "completion_tokens": rec.completion_tokens,
                "effective_max_new_tokens": eff_cap,
                "at_token_cap": reconciled_cap,
                "finish_reason": rec.finish_reason,
            },
            "context_key": ctx,
            "spec": spec,
        }
        comps = spec.as_components()
        if spec.modality == "combinatorial":
            if len(comps) != 2:
                unmatched.append(
                    {
                        "item_id": iid,
                        "label": rec.label,
                        "reason": f"Only 2-component combinations are supported for pairwise epistasis (got {len(comps)}).",
                    }
                )
                continue
            k_a = _component_signature_key(comps[0], dataset=manifest.dataset, crispr_direction_mode=dir_mode)
            k_b = _component_signature_key(comps[1], dataset=manifest.dataset, crispr_direction_mode=dir_mode)
            if k_a == k_b:
                unmatched.append(
                    {
                        "item_id": iid,
                        "label": rec.label,
                        "reason": "Pairwise epistasis requires two distinct perturbation components.",
                    }
                )
                continue
            combo_arms.setdefault((ctx, k_a, k_b), []).append(arm_payload)
        else:
            k_s = _component_signature_key(
                comps[0],
                dataset=manifest.dataset,
                crispr_direction_mode=dir_mode,
                spec_for_single_dose_check=spec,
            )
            single_arms.setdefault((ctx, k_s), []).append(arm_payload)

    matched_quads: list[dict[str, Any]] = []
    for (ctx, k_a, k_b), ab_list in sorted(combo_arms.items(), key=lambda kv: kv[1][0]["item_id"]):
        a_list = single_arms.get((ctx, k_a))
        b_list = single_arms.get((ctx, k_b))
        missing_arms: list[str] = []
        if not a_list:
            missing_arms.append("arm_A")
        if not b_list:
            missing_arms.append("arm_B")
        if missing_arms:
            unmatched.append(
                {
                    "item_ids": [x["item_id"] for x in ab_list],
                    "label": ab_list[0]["label"],
                    "reason": (
                        f"Missing strictly matched single-arm record(s): {', '.join(missing_arms)} "
                        "(must match cell_idx, control_sha256, decoder, scale, checkpoint/model, "
                        "vehicle, dose/unit, exposure_hours, and generation_policy)."
                    ),
                }
            )
            continue

        assert a_list is not None and b_list is not None
        genes = ab_list[0]["genes"]
        ref_gene_sha = ab_list[0]["gene_order_sha256"]
        ctrl_f32 = ab_list[0]["ctrl_f32"]
        base_f32 = ab_list[0]["base_f32"]
        all_entries = [*a_list, *b_list, *ab_list]
        mismatch_reason: str | None = None
        for ent in all_entries:
            if ent["gene_order_sha256"] != ref_gene_sha or ent["genes"] != genes:
                mismatch_reason = "Gene ordering mismatch across matched arms."
                break
            # Exact float32 identity for control & baseline vectors (not loose allclose)
            if not (np.array_equal(ent["ctrl_f32"], ctrl_f32) and np.array_equal(ent["base_f32"], base_f32)):
                mismatch_reason = "Exact control or baseline vector mismatch across matched arms."
                break
        if mismatch_reason:
            unmatched.append(
                {
                    "item_ids": [x["item_id"] for x in ab_list],
                    "label": ab_list[0]["label"],
                    "reason": mismatch_reason,
                }
            )
            continue

        # Flag missing provenance identities as exploratory (never silently promoted)
        unresolved_identity = not (bool(ctx[2]) and bool(ctx[3]) and bool(ctx[5]))

        shared_mask: np.ndarray | None = None
        for ent in all_entries:
            if ent["measured_mask"] is not None:
                shared_mask = (
                    ent["measured_mask"]
                    if shared_mask is None
                    else (shared_mask & ent["measured_mask"])
                )

        rep_valid, rep_reason = _validate_arm_replicate_design(a_list, b_list, ab_list)
        y_a_reps = np.stack([e["pred"] for e in a_list], axis=0)
        y_b_reps = np.stack([e["pred"] for e in b_list], axis=0)
        y_ab_reps = np.stack([e["pred"] for e in ab_list], axis=0)
        r_a_reps = np.stack([e["pred"] - e["base"] for e in a_list], axis=0)
        r_b_reps = np.stack([e["pred"] - e["base"] for e in b_list], axis=0)
        r_ab_reps = np.stack([e["pred"] - e["base"] for e in ab_list], axis=0)
        base = ab_list[0]["base"]
        ctrl = ab_list[0]["ctrl"]

        matched_quads.append(
            {
                "ctx": ctx,
                "k_a": k_a,
                "k_b": k_b,
                "a_list": a_list,
                "b_list": b_list,
                "ab_list": ab_list,
                "genes": genes,
                "ctrl": ctrl,
                "base": base,
                "y_a_mean": base + np.mean(r_a_reps, axis=0),
                "y_b_mean": base + np.mean(r_b_reps, axis=0),
                "y_ab_mean": base + np.mean(r_ab_reps, axis=0),
                "y_a_reps": y_a_reps,
                "y_b_reps": y_b_reps,
                "y_ab_reps": y_ab_reps,
                "r_a_reps": r_a_reps,
                "r_b_reps": r_b_reps,
                "r_ab_reps": r_ab_reps,
                "rep_valid": rep_valid,
                "rep_reason": rep_reason,
                "shared_mask": shared_mask,
                "unresolved_identity": unresolved_identity,
                "arm_meta": {
                    "A": _merge_arm_cap_strict(a_list),
                    "B": _merge_arm_cap_strict(b_list),
                    "AB": _merge_arm_cap_strict(ab_list),
                },
            }
        )

    return manifest, matched_quads, unmatched


def analyze_run_epistasis(
    run_dir: str | Path,
    *,
    top_k: int = 20,
) -> dict[str, Any]:
    """Match combinatorial quadruples in a CellScreen run and compute signed prior-corrected contrasts."""
    manifest, matched_quads, unmatched = _collect_matched_run_quadruples(run_dir)
    interactions: list[dict[str, Any]] = []

    for q in matched_quads:
        res = compute_interaction_contrast(
            q["genes"],
            q["ctrl"],
            q["base"],
            q["y_a_mean"],
            q["y_b_mean"],
            q["y_ab_mean"],
            measured_mask=q["shared_mask"],
            arm_meta=q["arm_meta"],
            r_a_reps=q["r_a_reps"],
            r_b_reps=q["r_b_reps"],
            r_ab_reps=q["r_ab_reps"],
            y_a_reps=q["y_a_reps"],
            y_b_reps=q["y_b_reps"],
            y_ab_reps=q["y_ab_reps"],
            replicate_design_valid=q["rep_valid"],
            replicate_design_reason=q["rep_reason"],
            top_k=top_k,
        )
        ctx = q["ctx"]
        interactions.append(
            {
                "label": q["ab_list"][0]["label"],
                "arm_item_ids": {
                    "A": [e["item_id"] for e in q["a_list"]],
                    "B": [e["item_id"] for e in q["b_list"]],
                    "AB": [e["item_id"] for e in q["ab_list"]],
                },
                "cell_idx": int(ctx[1]),
                "vehicle": ctx[9],
                "exposure_hours": ctx[10],
                "match_provenance_status": (
                    "unresolved_identity_exploratory" if q["unresolved_identity"] else "verified_match"
                ),
                **res["summary"],
            }
        )

    return {
        "schema_version": "1.0",
        "run_id": manifest.run_id,
        "dataset": manifest.dataset,
        "n_matched_combinations": len(interactions),
        "n_unmatched_combinations": len(unmatched),
        "interactions": interactions,
        "unmatched_combinations": unmatched,
    }


def compute_norman_manifest_sha256(
    unique_singles: list[str],
    expected_combos: list[tuple[str, str]],
    *,
    heldout_fraction: float = DEFAULT_NORMAN_HELDOUT_FRACTION,
    seed: int = DEFAULT_EPISTASIS_BOOTSTRAP_SEED,
    source_accession: str = "Norman2019",
) -> str:
    """Compute canonical SHA-256 digest of a frozen Norman singles + combos split manifest."""
    norm_singles = sorted({s.strip().upper() for s in unique_singles if isinstance(s, str) and s.strip()})
    norm_combos = sorted(
        {
            tuple(sorted((str(a).strip().upper(), str(b).strip().upper())))
            for a, b in expected_combos
        }
    )
    payload = {
        "source_accession": source_accession,
        "seed": int(seed),
        "heldout_fraction": float(heldout_fraction),
        "unique_singles": norm_singles,
        "expected_combos": [list(p) for p in norm_combos],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class NormanSplitManifest:
    """Frozen Norman et al. (2019) singles + combos benchmark manifest required for Endpoint 4 promotion."""

    unique_singles: tuple[str, ...]
    expected_combos: tuple[tuple[str, str], ...]
    manifest_sha256: str
    source_accession: str = "Norman2019"
    heldout_fraction: float = DEFAULT_NORMAN_HELDOUT_FRACTION
    split_seed: int = DEFAULT_EPISTASIS_BOOTSTRAP_SEED
    provenance_verified: bool = False


def generate_norman_epistasis_split(
    unique_singles: list[str] | tuple[str, ...],
    combos: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    *,
    heldout_fraction: float = DEFAULT_NORMAN_HELDOUT_FRACTION,
    seed: int = DEFAULT_EPISTASIS_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Deterministic Norman et al. (2019) held-out singles split into seen0/seen1/seen2."""
    seed = _require_strict_int(seed, "seed", min_value=0)
    hf = _require_finite_float(heldout_fraction, "heldout_fraction", min_value=0.0, max_value=1.0)
    if not unique_singles:
        raise ValueError("unique_singles must be non-empty.")
    norm_singles = [s.strip().upper() for s in unique_singles if isinstance(s, str) and s.strip()]
    if len(norm_singles) != len(unique_singles):
        raise ValueError("unique_singles must contain only non-empty strings.")
    if len(set(norm_singles)) != len(norm_singles):
        raise ValueError("unique_singles contains duplicate perturbation symbols.")
    sorted_singles = sorted(norm_singles)
    singles_set = set(sorted_singles)

    n_heldout = math.floor(hf * len(sorted_singles))
    rng = np.random.default_rng(seed)
    heldout_arr = (
        rng.choice(sorted_singles, size=n_heldout, replace=False).tolist()
        if n_heldout > 0
        else []
    )
    heldout_set = set(heldout_arr)

    seen0: list[tuple[str, str]] = []
    seen1: list[tuple[str, str]] = []
    seen2: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for raw_pair in combos:
        if len(raw_pair) != 2:
            raise ValueError(f"Expected 2-gene combo tuple, got {raw_pair!r}.")
        g1 = str(raw_pair[0]).strip().upper()
        g2 = str(raw_pair[1]).strip().upper()
        if not g1 or not g2 or g1 == g2:
            raise ValueError(f"Invalid two-gene combo {raw_pair!r}.")
        if g1 not in singles_set or g2 not in singles_set:
            raise ValueError(f"Combo {raw_pair!r} references gene(s) outside unique_singles.")
        canon = (g1, g2) if g1 < g2 else (g2, g1)
        if canon in seen_pairs:
            raise ValueError(f"Duplicate combo {canon!r} in combos.")
        seen_pairs.add(canon)
        n_in_heldout = int(canon[0] in heldout_set) + int(canon[1] in heldout_set)
        if n_in_heldout == 0:
            seen0.append(canon)
        elif n_in_heldout == 1:
            seen1.append(canon)
        else:
            seen2.append(canon)

    return {
        "seed": seed,
        "heldout_fraction": hf,
        "n_unique_singles": len(sorted_singles),
        "n_heldout_singles": len(heldout_arr),
        "heldout_singles": sorted(heldout_arr),
        "train_singles": sorted(singles_set - heldout_set),
        "seen0": sorted(seen0),
        "seen1": sorted(seen1),
        "seen2": sorted(seen2),
    }


@dataclass(frozen=True)
class EpistasisComboEvalRecord:
    """One combinatorial evaluation record for Section 4A Endpoint 4."""

    combo_id: str
    gene_a: str
    gene_b: str
    delta_pred: np.ndarray  # signed prior-corrected Delta - (c - b) = r_AB - r_A - r_B
    delta_meas: np.ndarray  # y_meas_AB - y_meas_A - y_meas_B + c_meas
    measured_mask: np.ndarray | None = None
    arm_a_at_token_cap: bool | None = None
    arm_b_at_token_cap: bool | None = None
    arm_ab_at_token_cap: bool | None = None
    arm_a_completion_tokens: int | None = None
    arm_b_completion_tokens: int | None = None
    arm_ab_completion_tokens: int | None = None
    arm_a_effective_cap: int | None = None
    arm_b_effective_cap: int | None = None
    arm_ab_effective_cap: int | None = None
    arm_a_finish_reason: str | None = None
    arm_b_finish_reason: str | None = None
    arm_ab_finish_reason: str | None = None
    subgroup: str | None = None  # exploratory caller label only (cannot promote without frozen manifest)
    server_backend: str | None = None
    server_model: str | None = None
    checkpoint_sha256: str | None = None
    execution_fingerprint: str | None = None


def _evaluate_epistasis_subgroup(
    subgroup_name: str,
    records: list[EpistasisComboEvalRecord],
    *,
    expected_pairs: list[tuple[str, str]] | None,
    n_bootstrap: int,
    bootstrap_seed: int,
    min_valid_combos: int,
    min_valid_rate: float,
) -> dict[str, Any]:
    submitted_pairs = {
        tuple(sorted((r.gene_a.strip().upper(), r.gene_b.strip().upper())))
        for r in records
    }
    missing_expected_pairs: list[list[str]] = []
    if expected_pairs is not None:
        for pair in sorted(expected_pairs):
            if pair not in submitted_pairs:
                missing_expected_pairs.append([pair[0], pair[1]])

    n_total = len(records) + len(missing_expected_pairs)
    excluded_cap_ids: list[str] = []
    excluded_unknown_cap_ids: list[str] = []
    evaluated: list[EpistasisComboEvalRecord] = []

    for rec in sorted(records, key=lambda r: r.combo_id):
        cap_a = _reconcile_at_token_cap(
            rec.arm_a_at_token_cap, rec.arm_a_completion_tokens, rec.arm_a_effective_cap
        )
        cap_b = _reconcile_at_token_cap(
            rec.arm_b_at_token_cap, rec.arm_b_completion_tokens, rec.arm_b_effective_cap
        )
        cap_ab = _reconcile_at_token_cap(
            rec.arm_ab_at_token_cap, rec.arm_ab_completion_tokens, rec.arm_ab_effective_cap
        )
        cap_or_len = (
            cap_a is True
            or cap_b is True
            or cap_ab is True
            or rec.arm_a_finish_reason == "length"
            or rec.arm_b_finish_reason == "length"
            or rec.arm_ab_finish_reason == "length"
        )
        if cap_or_len:
            excluded_cap_ids.append(rec.combo_id)
        elif cap_a is None or cap_b is None or cap_ab is None:
            # Missing/unknown cap evidence cannot silently pass as False
            excluded_unknown_cap_ids.append(rec.combo_id)
        else:
            evaluated.append(rec)

    pearsons: list[float] = []
    rmse_preds: list[float] = []
    rmse_nulls: list[float] = []
    valid_ids: list[str] = []
    invalid_constant_meas_ids: list[str] = []
    per_combo_details: list[dict[str, Any]] = []

    for rec in evaluated:
        dp = _require_1d_finite(rec.delta_pred, f"{rec.combo_id}.delta_pred")
        dm = _require_1d_finite(rec.delta_meas, f"{rec.combo_id}.delta_meas", dp.shape[0])
        if rec.measured_mask is not None:
            m = np.asarray(rec.measured_mask, dtype=np.bool_)
            if m.ndim != 1 or m.shape[0] != dp.shape[0]:
                raise ValueError(f"{rec.combo_id}: measured_mask shape mismatch {m.shape}.")
        else:
            m = np.ones(dp.shape[0], dtype=np.bool_)

        elig = m & ((dm != 0.0) | (dp != 0.0))
        n_elig = int(np.sum(elig))
        if n_elig < 2 or is_all_equal(dm[elig]):
            invalid_constant_meas_ids.append(rec.combo_id)
            continue

        dm_e = dm[elig]
        dp_e = dp[elig]
        if is_all_equal(dp_e):
            p_val = 0.0
        else:
            p_raw = pearson_safe(dp_e, dm_e)
            p_val = 0.0 if p_raw is None else float(p_raw)

        r_pred = float(np.sqrt(np.mean((dp_e - dm_e) ** 2)))
        r_null = float(np.sqrt(np.mean(dm_e ** 2)))
        pearsons.append(p_val)
        rmse_preds.append(r_pred)
        rmse_nulls.append(r_null)
        valid_ids.append(rec.combo_id)
        per_combo_details.append(
            {
                "combo_id": rec.combo_id,
                "genes": [rec.gene_a.upper(), rec.gene_b.upper()],
                "n_eligible_genes": n_elig,
                "pearson": p_val,
                "rmse_pred": r_pred,
                "rmse_additive_null": r_null,
                "rmse_rel_improvement": float((r_null - r_pred) / r_null) if r_null > 0 else 0.0,
            }
        )

    # Denominator includes evaluated combos PLUS missing expected manifest combos PLUS unknown-cap combos
    # (only explicitly token-capped/length-truncated arms are excluded per Section 4A Endpoint 4)
    n_denominator = len(evaluated) + len(missing_expected_pairs) + len(excluded_unknown_cap_ids)
    n_valid = len(valid_ids)
    valid_rate = float(n_valid / n_denominator) if n_denominator > 0 else 0.0

    inconclusive_reasons: list[str] = []
    if n_valid < min_valid_combos:
        inconclusive_reasons.append(f"n_valid_combos={n_valid} < min_valid_combos={min_valid_combos}")
    if valid_rate < min_valid_rate:
        inconclusive_reasons.append(f"valid_rate={valid_rate:.4f} < min_valid_rate={min_valid_rate:.2f}")

    if inconclusive_reasons:
        return {
            "subgroup": subgroup_name,
            "status": "inconclusive",
            "passed": False,
            "inconclusive_reasons": inconclusive_reasons,
            "failure_reasons": [],
            "n_total_combos": n_total,
            "n_missing_expected_combos": len(missing_expected_pairs),
            "missing_expected_combos": missing_expected_pairs,
            "n_excluded_token_cap_or_length": len(excluded_cap_ids),
            "excluded_combo_ids": excluded_cap_ids,
            "n_excluded_unknown_cap_evidence": len(excluded_unknown_cap_ids),
            "excluded_unknown_cap_combo_ids": excluded_unknown_cap_ids,
            "n_evaluated_combos": len(evaluated),
            "n_valid_combos": n_valid,
            "n_invalid_constant_meas": len(invalid_constant_meas_ids),
            "invalid_combo_ids": invalid_constant_meas_ids,
            "valid_rate": valid_rate,
            "mean_pearson": float(np.mean(pearsons)) if pearsons else None,
            "pearson_ci_95": None,
            "mean_rmse_pred": float(np.mean(rmse_preds)) if rmse_preds else None,
            "mean_rmse_additive_null": float(np.mean(rmse_nulls)) if rmse_nulls else None,
            "rmse_rel_improvement": None,
            "rmse_rel_improvement_ci_95": None,
            "per_combo": per_combo_details,
        }

    p_arr = np.asarray(pearsons, dtype=np.float64)
    rp_arr = np.asarray(rmse_preds, dtype=np.float64)
    rn_arr = np.asarray(rmse_nulls, dtype=np.float64)

    mean_p = float(np.mean(p_arr))
    mean_rp = float(np.mean(rp_arr))
    mean_rn = float(np.mean(rn_arr))
    rmse_rel_imp = float((mean_rn - mean_rp) / mean_rn)

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n_valid, size=(n_bootstrap, n_valid))
    boot_p = np.mean(p_arr[idx], axis=1)
    p_ci_low, p_ci_high = [float(x) for x in np.percentile(boot_p, [2.5, 97.5])]

    boot_rn = np.mean(rn_arr[idx], axis=1)
    boot_rp = np.mean(rp_arr[idx], axis=1)
    boot_rel = (boot_rn - boot_rp) / boot_rn
    rel_ci_low, rel_ci_high = [float(x) for x in np.percentile(boot_rel, [2.5, 97.5])]

    failure_reasons: list[str] = []
    if mean_p < 0.15:
        failure_reasons.append(f"mean_pearson={mean_p:.4f} < 0.15")
    if p_ci_low <= 0.0:
        failure_reasons.append(f"pearson_ci_low={p_ci_low:.4f} <= 0.0")
    if rmse_rel_imp < 0.05:
        failure_reasons.append(f"rmse_rel_improvement={rmse_rel_imp:.4f} < 0.05")
    if rel_ci_low <= 0.0:
        failure_reasons.append(f"rmse_rel_improvement_ci_low={rel_ci_low:.4f} <= 0.0")

    passed = len(failure_reasons) == 0
    return {
        "subgroup": subgroup_name,
        "status": "pass" if passed else "fail",
        "passed": passed,
        "inconclusive_reasons": [],
        "failure_reasons": failure_reasons,
        "n_total_combos": n_total,
        "n_missing_expected_combos": len(missing_expected_pairs),
        "missing_expected_combos": missing_expected_pairs,
        "n_excluded_token_cap_or_length": len(excluded_cap_ids),
        "excluded_combo_ids": excluded_cap_ids,
        "n_excluded_unknown_cap_evidence": len(excluded_unknown_cap_ids),
        "excluded_unknown_cap_combo_ids": excluded_unknown_cap_ids,
        "n_evaluated_combos": len(evaluated),
        "n_valid_combos": n_valid,
        "n_invalid_constant_meas": len(invalid_constant_meas_ids),
        "invalid_combo_ids": invalid_constant_meas_ids,
        "valid_rate": valid_rate,
        "mean_pearson": mean_p,
        "pearson_ci_95": [p_ci_low, p_ci_high],
        "mean_rmse_pred": mean_rp,
        "mean_rmse_additive_null": mean_rn,
        "rmse_rel_improvement": rmse_rel_imp,
        "rmse_rel_improvement_ci_95": [rel_ci_low, rel_ci_high],
        "bootstrap_n": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "per_combo": per_combo_details,
    }


def evaluate_norman_epistasis(
    records: list[EpistasisComboEvalRecord],
    *,
    split_manifest: NormanSplitManifest | None = None,
    unique_singles: list[str] | None = None,
    heldout_singles: set[str] | list[str] | None = None,
    n_bootstrap: int = DEFAULT_EPISTASIS_BOOTSTRAP_N,
    bootstrap_seed: int = DEFAULT_EPISTASIS_BOOTSTRAP_SEED,
    min_valid_combos: int = DEFAULT_MIN_VALID_COMBOS,
    min_valid_rate: float = DEFAULT_MIN_VALID_RATE,
    require_real_backend_for_promotion: bool = True,
) -> dict[str, Any]:
    """Evaluate Section 4A Endpoint 4 transcriptional interaction on Norman seen1 & seen2.

    Scientific promotion (``disposition="promoted"``) strictly requires a verified frozen
    ``NormanSplitManifest`` (complete singles + combos manifest matching canonical seed=42
    split) plus recorded non-mock backend/model/64-hex checkpoint/execution_fingerprint
    provenance. Caller-labelled or manifest-less evaluations remain ``exploratory_only``.
    """
    n_bootstrap = _require_strict_int(n_bootstrap, "n_bootstrap", min_value=10)
    bootstrap_seed = _require_strict_int(bootstrap_seed, "bootstrap_seed", min_value=0)
    min_valid_combos = _require_strict_int(min_valid_combos, "min_valid_combos", min_value=1)
    min_valid_rate = _require_finite_float(
        min_valid_rate, "min_valid_rate", min_value=0.0, max_value=1.0
    )

    split_info: dict[str, Any] | None = None
    heldout_set: set[str] | None = None
    expected_seen1: list[tuple[str, str]] | None = None
    expected_seen2: list[tuple[str, str]] | None = None
    manifest_verified_ok = False
    manifest_blockers: list[str] = []

    if split_manifest is not None:
        recomputed_sha = compute_norman_manifest_sha256(
            list(split_manifest.unique_singles),
            list(split_manifest.expected_combos),
            heldout_fraction=split_manifest.heldout_fraction,
            seed=split_manifest.split_seed,
            source_accession=split_manifest.source_accession,
        )
        if not _is_valid_sha256(split_manifest.manifest_sha256) or split_manifest.manifest_sha256.lower() != recomputed_sha:
            raise ValueError(
                "NormanSplitManifest.manifest_sha256 does not match canonical singles+combos digest."
            )
        split_info = generate_norman_epistasis_split(
            split_manifest.unique_singles,
            split_manifest.expected_combos,
            heldout_fraction=split_manifest.heldout_fraction,
            seed=split_manifest.split_seed,
        )
        heldout_set = set(split_info["heldout_singles"])
        expected_seen1 = list(split_info["seen1"])
        expected_seen2 = list(split_info["seen2"])
        expected_all = set(split_info["seen0"]) | set(expected_seen1) | set(expected_seen2)
        for rec in records:
            pair = tuple(sorted((rec.gene_a.strip().upper(), rec.gene_b.strip().upper())))
            if pair not in expected_all:
                raise ValueError(
                    f"Combo '{rec.combo_id}' ({pair}) is not in the frozen NormanSplitManifest."
                )
        if split_manifest.source_accession.strip().lower() not in {"norman2019", "gse133344"}:
            manifest_blockers.append(
                f"invalid_norman_source_accession={split_manifest.source_accession!r} "
                "(requires 'Norman2019' or 'GSE133344')"
            )
        if not isinstance(split_manifest.provenance_verified, bool) or not split_manifest.provenance_verified:
            manifest_blockers.append("split_manifest_provenance_unverified")
        if (
            split_manifest.split_seed != DEFAULT_EPISTASIS_BOOTSTRAP_SEED
            or abs(split_manifest.heldout_fraction - DEFAULT_NORMAN_HELDOUT_FRACTION) > 1e-12
        ):
            manifest_blockers.append("non_canonical_norman_split_parameters")
        manifest_verified_ok = len(manifest_blockers) == 0
    elif heldout_singles is not None:
        heldout_set = {s.strip().upper() for s in heldout_singles if str(s).strip()}
        manifest_blockers.append(
            "missing_frozen_norman_split_manifest (caller-supplied heldout_singles is exploratory only)"
        )
    elif unique_singles is not None:
        split_info = generate_norman_epistasis_split(
            unique_singles,
            [(r.gene_a, r.gene_b) for r in records],
            seed=bootstrap_seed,
        )
        heldout_set = set(split_info["heldout_singles"])
        manifest_blockers.append(
            "missing_frozen_norman_split_manifest (unpinned singles list is exploratory only)"
        )
    else:
        manifest_blockers.append(
            "missing_frozen_norman_split_manifest (caller-supplied subgroup labels are exploratory only)"
        )

    seen1_recs: list[EpistasisComboEvalRecord] = []
    seen2_recs: list[EpistasisComboEvalRecord] = []
    seen0_count = 0
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for rec in records:
        if not rec.combo_id or not rec.combo_id.strip():
            raise ValueError("combo_id must be a non-empty string.")
        if rec.combo_id in seen_ids:
            raise ValueError(f"Duplicate combo_id '{rec.combo_id}'.")
        seen_ids.add(rec.combo_id)
        ga = rec.gene_a.strip().upper()
        gb = rec.gene_b.strip().upper()
        if not ga or not gb or ga == gb:
            raise ValueError(f"Combo '{rec.combo_id}' requires two distinct non-empty genes.")
        pair = (ga, gb) if ga < gb else (gb, ga)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate gene pair {pair!r} in epistasis evaluation records.")
        seen_pairs.add(pair)

        if heldout_set is not None:
            n_held = int(ga in heldout_set) + int(gb in heldout_set)
            derived = "seen0" if n_held == 0 else ("seen1" if n_held == 1 else "seen2")
            if rec.subgroup is not None and rec.subgroup != derived:
                raise ValueError(
                    f"Combo '{rec.combo_id}' subgroup={rec.subgroup!r} contradicts split ({derived!r})."
                )
            sg = derived
        elif rec.subgroup in {"seen0", "seen1", "seen2"}:
            sg = rec.subgroup
        else:
            raise ValueError(
                f"Combo '{rec.combo_id}' requires subgroup in {{'seen0','seen1','seen2'}} "
                "or a split_manifest / unique_singles / heldout_singles."
            )

        if sg == "seen1":
            seen1_recs.append(rec)
        elif sg == "seen2":
            seen2_recs.append(rec)
        else:
            seen0_count += 1

    res_seen1 = _evaluate_epistasis_subgroup(
        "seen1",
        seen1_recs,
        expected_pairs=expected_seen1,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        min_valid_combos=min_valid_combos,
        min_valid_rate=min_valid_rate,
    )
    res_seen2 = _evaluate_epistasis_subgroup(
        "seen2",
        seen2_recs,
        expected_pairs=expected_seen2,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        min_valid_combos=min_valid_combos,
        min_valid_rate=min_valid_rate,
    )

    overall_metric_passed = bool(res_seen1["passed"] and res_seen2["passed"])
    if res_seen1["status"] == "inconclusive" or res_seen2["status"] == "inconclusive":
        overall_status = "inconclusive"
    elif overall_metric_passed:
        overall_status = "pass"
    else:
        overall_status = "fail"

    promotion_blockers: list[str] = list(manifest_blockers)
    if not overall_metric_passed:
        promotion_blockers.append(
            f"subgroups: seen1={res_seen1['status']}, seen2={res_seen2['status']}"
        )
    if (
        n_bootstrap != DEFAULT_EPISTASIS_BOOTSTRAP_N
        or bootstrap_seed != DEFAULT_EPISTASIS_BOOTSTRAP_SEED
        or min_valid_combos != DEFAULT_MIN_VALID_COMBOS
        or abs(min_valid_rate - DEFAULT_MIN_VALID_RATE) > 1e-12
    ):
        promotion_blockers.append(
            "non_canonical_endpoint4_parameters (requires B=1000, seed=42, >=10 valid, >=0.90 rate)"
        )
    if not require_real_backend_for_promotion:
        promotion_blockers.append(
            "exploratory_only: require_real_backend_for_promotion=False blocks scientific promotion"
        )
    else:
        for rec in (*seen1_recs, *seen2_recs):
            be = (rec.server_backend or "").strip().lower()
            sm = (rec.server_model or "").strip()
            ckpt = (rec.checkpoint_sha256 or "").strip().lower()
            if be in {"", "mock", "unknown"}:
                promotion_blockers.append(f"invalid_or_mock_server_backend={be!r}")
                break
            if not sm or "mock" in sm.lower() or sm.lower() == "unknown":
                promotion_blockers.append(f"invalid_or_mock_server_model={sm!r}")
                break
            if not _is_valid_sha256(ckpt):
                promotion_blockers.append("invalid_or_missing_checkpoint_sha256")
                break
            if not (rec.execution_fingerprint and rec.execution_fingerprint.strip()):
                promotion_blockers.append("missing_execution_fingerprint")
                break

    promotion_eligible = bool(
        overall_metric_passed and manifest_verified_ok and len(promotion_blockers) == 0
    )
    disposition = "promoted" if promotion_eligible else "exploratory_only"

    return {
        "schema_version": "1.0",
        "endpoint": "4A.4_transcriptional_interaction",
        "status": overall_status,
        "overall_metric_passed": overall_metric_passed,
        "promotion_eligible": promotion_eligible,
        "disposition": disposition,
        "promotion_blockers": promotion_blockers,
        "n_seen0_training_combos_ignored": seen0_count,
        "split": split_info,
        "subgroups": {
            "seen1": res_seen1,
            "seen2": res_seen2,
        },
    }


def evaluate_run_norman_epistasis(
    run_dir: str | Path,
    measured_arms_by_pair: dict[tuple[str, str], dict[str, Any]],
    *,
    split_manifest: NormanSplitManifest | None = None,
    unique_singles: list[str] | None = None,
    heldout_singles: set[str] | list[str] | None = None,
    n_bootstrap: int = DEFAULT_EPISTASIS_BOOTSTRAP_N,
    bootstrap_seed: int = DEFAULT_EPISTASIS_BOOTSTRAP_SEED,
    min_valid_combos: int = DEFAULT_MIN_VALID_COMBOS,
    min_valid_rate: float = DEFAULT_MIN_VALID_RATE,
) -> dict[str, Any]:
    """Reproducible run-to-truth Endpoint 4 evaluator joining matched run arms to measured arms.

    ``measured_arms_by_pair`` maps canonical uppercase ``(GENE_A, GENE_B)`` (alphabetical) to
    ``{"genes": [...], "c_meas": [...], "y_meas_A": [...], "y_meas_B": [...], "y_meas_AB": [...]}``.
    Computes aligned signed ``Delta - (c - b)`` and ``Delta_meas`` over strictly verified genes
    and emits separate ``seen1`` and ``seen2`` Endpoint 4 decisions.
    """
    manifest, matched_quads, unmatched = _collect_matched_run_quadruples(run_dir)
    norm_measured: dict[tuple[str, str], dict[str, Any]] = {
        tuple(sorted((str(k[0]).strip().upper(), str(k[1]).strip().upper()))): v
        for k, v in measured_arms_by_pair.items()
    }

    eval_records: list[EpistasisComboEvalRecord] = []
    missing_truth_combos: list[list[str]] = []
    run_provenance_blockers: list[str] = []
    if manifest.dataset.strip().lower() != "norman":
        run_provenance_blockers.append(
            f"unexpected_dataset={manifest.dataset!r} (Endpoint 4 requires 'norman' CRISPRa)"
        )

    for q in matched_quads:
        k_a, k_b = q["k_a"], q["k_b"]
        if k_a[0] != "crispr" or k_b[0] != "crispr":
            continue
        if k_a[2] != "activation" or k_b[2] != "activation":
            run_provenance_blockers.append(
                f"non_crispra_direction on combo ({k_a[1]}, {k_b[1]}): got ({k_a[2]}, {k_b[2]}), "
                "Endpoint 4 requires Norman CRISPRa ('activation')"
            )
            continue
        if q["unresolved_identity"]:
            run_provenance_blockers.append(
                f"unresolved_arm_identity on combo ({k_a[1]}, {k_b[1]})"
            )
        ga = str(k_a[1]).upper()
        gb = str(k_b[1]).upper()
        pair = (ga, gb) if ga < gb else (gb, ga)
        truth = norm_measured.get(pair)
        if truth is None:
            missing_truth_combos.append([pair[0], pair[1]])
            continue

        t_genes = [str(g).upper() for g in truth["genes"]]
        run_genes = [str(g).upper() for g in q["genes"]]
        if len(set(t_genes)) != len(t_genes):
            raise ValueError(f"Duplicate gene symbols in measured truth for combo {pair}.")
        t_idx = {g: i for i, g in enumerate(t_genes)}
        shared_run_idx: list[int] = []
        shared_truth_idx: list[int] = []
        for ri, g in enumerate(run_genes):
            ti = t_idx.get(g)
            if ti is not None:
                shared_run_idx.append(ri)
                shared_truth_idx.append(ti)
        if not shared_run_idx:
            raise ValueError(f"Zero aligned genes between run and measured truth for combo {pair}.")

        c_m = _require_1d_finite(np.asarray(truth["c_meas"]), f"{pair}.c_meas", len(t_genes))
        ya_m = _require_1d_finite(np.asarray(truth["y_meas_A"]), f"{pair}.y_meas_A", len(t_genes))
        yb_m = _require_1d_finite(np.asarray(truth["y_meas_B"]), f"{pair}.y_meas_B", len(t_genes))
        yab_m = _require_1d_finite(np.asarray(truth["y_meas_AB"]), f"{pair}.y_meas_AB", len(t_genes))
        delta_meas_full = yab_m - ya_m - yb_m + c_m

        contrast = compute_interaction_contrast(
            q["genes"],
            q["ctrl"],
            q["base"],
            q["y_a_mean"],
            q["y_b_mean"],
            q["y_ab_mean"],
            measured_mask=q["shared_mask"],
            arm_meta=q["arm_meta"],
        )
        dp_aligned = contrast["delta_corrected"][shared_run_idx]
        dm_aligned = delta_meas_full[shared_truth_idx]
        mask_aligned = contrast["measured_mask"][shared_run_idx]

        am = q["arm_meta"]
        rep_ab = q["ab_list"][0]
        eval_records.append(
            EpistasisComboEvalRecord(
                combo_id=f"{pair[0]}+{pair[1]}",
                gene_a=pair[0],
                gene_b=pair[1],
                delta_pred=dp_aligned,
                delta_meas=dm_aligned,
                measured_mask=mask_aligned,
                arm_a_at_token_cap=am["A"]["at_token_cap"],
                arm_b_at_token_cap=am["B"]["at_token_cap"],
                arm_ab_at_token_cap=am["AB"]["at_token_cap"],
                arm_a_completion_tokens=am["A"]["completion_tokens"],
                arm_b_completion_tokens=am["B"]["completion_tokens"],
                arm_ab_completion_tokens=am["AB"]["completion_tokens"],
                arm_a_effective_cap=am["A"]["effective_max_new_tokens"],
                arm_b_effective_cap=am["B"]["effective_max_new_tokens"],
                arm_ab_effective_cap=am["AB"]["effective_max_new_tokens"],
                arm_a_finish_reason=am["A"]["finish_reason"],
                arm_b_finish_reason=am["B"]["finish_reason"],
                arm_ab_finish_reason=am["AB"]["finish_reason"],
                server_backend=rep_ab["server_backend"],
                server_model=rep_ab["server_model"],
                checkpoint_sha256=rep_ab["checkpoint_sha256"],
                execution_fingerprint=rep_ab["execution_fingerprint"],
            )
        )

    report = evaluate_norman_epistasis(
        eval_records,
        split_manifest=split_manifest,
        unique_singles=unique_singles,
        heldout_singles=heldout_singles,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        min_valid_combos=min_valid_combos,
        min_valid_rate=min_valid_rate,
    )
    if run_provenance_blockers:
        report["promotion_blockers"] = list(report.get("promotion_blockers") or []) + sorted(
            set(run_provenance_blockers)
        )
        report["promotion_eligible"] = False
        report["disposition"] = "exploratory_only"
    report["run_id"] = manifest.run_id
    report["dataset"] = manifest.dataset
    report["n_unmatched_run_combos"] = len(unmatched)
    report["missing_truth_combos"] = missing_truth_combos
    return report


def write_epistasis_json(result: dict[str, Any], path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out

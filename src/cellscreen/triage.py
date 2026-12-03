"""WS-4 calibrated two-stage short-cap triage gate (Section 4A, Endpoint 5).

Retains ``max_new_tokens=8192`` as the validated default and gates any ``--fast-max-tokens``
preset (e.g. ``2048``) on stratified ``early_stop (<8192)`` vs ``at_cap (==8192)`` calibration
with a frozen item universe, common checkpoint/model/policy pairing, and explicit separation
between retrospective stratum calibration evidence and prospective operational shortlists.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import (
    DEFAULT_TARGET_SIGNATURE,
    LinearSignature,
    decompose_linear_program,
)
from cellscreen.constants import DEFAULT_MAX_NEW_TOKENS
from cellscreen.eval import spearman_average_rank
from cellscreen.panels import compute_seedless_condition_key
from cellscreen.schemas import PerturbationSpec, RunManifest, ScreenResultRecord
from cellscreen.store import RunStore, compute_gene_order_sha256

DEFAULT_TRIAGE_SHORT_CAP = 2048
DEFAULT_TRIAGE_FULL_CAP = DEFAULT_MAX_NEW_TOKENS  # 8192
DEFAULT_MIN_STRATUM_N = 25
DEFAULT_STAGE1_TOP_K = 10
DEFAULT_REJECTED_SAMPLE_SIZE = 15
DEFAULT_TRIAGE_SEED = 42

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


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fval


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value.strip()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


@dataclass(frozen=True)
class TriageCalibrationItem:
    """Paired short-cap (e.g. 2048) and full-cap (8192) perturbation scores with measured truth."""

    item_id: str
    compound_id: str
    short_cap_score: float
    full_cap_score: float
    measured_score: float
    short_cap_tokens: int
    full_cap_tokens: int
    label: str = ""
    short_finish_reason: str | None = None
    full_finish_reason: str | None = None
    full_at_token_cap: bool | None = None
    short_server_backend: str | None = None
    full_server_backend: str | None = None
    short_server_model: str | None = None
    full_server_model: str | None = None
    short_checkpoint_sha256: str | None = None
    full_checkpoint_sha256: str | None = None
    short_execution_fingerprint: str | None = None
    full_execution_fingerprint: str | None = None
    short_policy_signature: str | None = None
    full_policy_signature: str | None = None
    biological_condition_id: str | None = None


def _evaluate_stratum(
    stratum_name: str,
    items: list[TriageCalibrationItem],
    *,
    min_stratum_n: int,
    stage1_top_k: int,
    rejected_sample_size: int,
    seed: int,
    max_token_budget_ratio: float = 0.50,
    min_spearman: float = 0.85,
    min_recall: float = 0.85,
    max_rejected_hit_fraction: float = 0.15,
) -> dict[str, Any]:
    n = len(items)
    total_hits = math.floor(0.20 * n)

    # Hit reference: descending measured shift, tie-break compound_id asc, then item_id asc
    ranked_measured = sorted(
        items,
        key=lambda it: (-it.measured_score, it.compound_id, it.item_id),
    )
    hit_items = ranked_measured[:total_hits]
    hit_ids = {it.item_id for it in hit_items}

    # Retrospective stratum Stage-1 top-K: descending short-cap predicted score, tie-break item_id asc
    ranked_stage1 = sorted(
        items,
        key=lambda it: (-it.short_cap_score, it.item_id),
    )
    top_k_items = ranked_stage1[:stage1_top_k]
    top_k_ids = [it.item_id for it in top_k_items]
    top_k_set = set(top_k_ids)

    stage1_tokens = sum(it.short_cap_tokens for it in items)
    stage2_tokens = sum(it.full_cap_tokens for it in top_k_items)
    full_sweep_tokens = sum(it.full_cap_tokens for it in items)

    inconclusive_reasons: list[str] = []
    if n < min_stratum_n:
        inconclusive_reasons.append(f"n={n} < required min_stratum_n={min_stratum_n}")
    if total_hits == 0:
        inconclusive_reasons.append("total_stratum_hits == 0")
    if n - len(top_k_items) < rejected_sample_size:
        inconclusive_reasons.append(
            f"remaining_after_top{stage1_top_k}={max(0, n - len(top_k_items))} "
            f"< rejected_sample_size={rejected_sample_size}"
        )
    if full_sweep_tokens <= 0:
        inconclusive_reasons.append("full_sweep_tokens <= 0")

    if inconclusive_reasons:
        return {
            "stratum": stratum_name,
            "status": "inconclusive",
            "passed": False,
            "inconclusive_reasons": inconclusive_reasons,
            "failure_reasons": [],
            "n": n,
            "total_stratum_hits": total_hits,
            "hit_reference_item_ids": [it.item_id for it in hit_items],
            "stage1_top10_item_ids": top_k_ids,
            "rejected_sample_item_ids": [],
            "stage1_tokens": stage1_tokens,
            "stage2_tokens": stage2_tokens,
            "two_pass_tokens": stage1_tokens + stage2_tokens,
            "full_sweep_tokens": full_sweep_tokens,
            "two_pass_token_ratio": (
                (stage1_tokens + stage2_tokens) / full_sweep_tokens
                if full_sweep_tokens > 0
                else None
            ),
            "two_pass_calls": n + len(top_k_items),
            "single_pass_calls": n,
            "two_pass_calls_ratio": (n + len(top_k_items)) / n if n > 0 else None,
            "spearman_2048_vs_8192": None,
            "hits_in_top10": sum(1 for iid in top_k_ids if iid in hit_ids),
            "top10_hit_recall": None,
            "hits_in_rejected_sample": None,
            "rejected_hit_fraction": None,
        }

    remaining_sorted = sorted(
        (it for it in items if it.item_id not in top_k_set),
        key=lambda it: it.item_id,
    )
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(remaining_sorted), size=rejected_sample_size, replace=False)
    rejected_sample = [remaining_sorted[int(i)] for i in chosen_indices.tolist()]

    two_pass_tokens = stage1_tokens + stage2_tokens
    two_pass_token_ratio = float(two_pass_tokens / full_sweep_tokens)
    two_pass_calls = n + stage1_top_k
    two_pass_calls_ratio = float(two_pass_calls / n)

    aligned = sorted(items, key=lambda it: it.item_id)
    short_arr = np.asarray([it.short_cap_score for it in aligned], dtype=np.float64)
    full_arr = np.asarray([it.full_cap_score for it in aligned], dtype=np.float64)
    spearman_val = spearman_average_rank(short_arr, full_arr)

    hits_in_top10 = sum(1 for it in top_k_items if it.item_id in hit_ids)
    recall_val = float(hits_in_top10 / total_hits)

    hits_in_rejected = sum(1 for it in rejected_sample if it.item_id in hit_ids)
    rejected_hit_frac = float(hits_in_rejected / rejected_sample_size)

    failure_reasons: list[str] = []
    if two_pass_token_ratio > max_token_budget_ratio:
        failure_reasons.append(
            f"two_pass_token_ratio={two_pass_token_ratio:.4f} > {max_token_budget_ratio:.2f}"
        )
    if spearman_val is None:
        failure_reasons.append("spearman_2048_vs_8192 is undefined (constant score vector)")
    elif spearman_val < min_spearman:
        failure_reasons.append(f"spearman_2048_vs_8192={spearman_val:.4f} < {min_spearman:.2f}")
    if recall_val < min_recall:
        failure_reasons.append(f"top10_hit_recall={recall_val:.4f} < {min_recall:.2f}")
    if rejected_hit_frac > max_rejected_hit_fraction:
        failure_reasons.append(
            f"rejected_hit_fraction={rejected_hit_frac:.4f} > {max_rejected_hit_fraction:.2f}"
        )

    passed = len(failure_reasons) == 0
    return {
        "stratum": stratum_name,
        "status": "pass" if passed else "fail",
        "passed": passed,
        "inconclusive_reasons": [],
        "failure_reasons": failure_reasons,
        "n": n,
        "total_stratum_hits": total_hits,
        "hit_reference_item_ids": [it.item_id for it in hit_items],
        "stage1_top10_item_ids": top_k_ids,
        "rejected_sample_item_ids": [it.item_id for it in rejected_sample],
        "stage1_tokens": stage1_tokens,
        "stage2_tokens": stage2_tokens,
        "two_pass_tokens": two_pass_tokens,
        "full_sweep_tokens": full_sweep_tokens,
        "two_pass_token_ratio": two_pass_token_ratio,
        "two_pass_calls": two_pass_calls,
        "single_pass_calls": n,
        "two_pass_calls_ratio": two_pass_calls_ratio,
        "spearman_2048_vs_8192": spearman_val,
        "hits_in_top10": hits_in_top10,
        "top10_hit_recall": recall_val,
        "hits_in_rejected_sample": hits_in_rejected,
        "rejected_hit_fraction": rejected_hit_frac,
    }


def evaluate_short_cap_triage(
    items: list[TriageCalibrationItem],
    *,
    short_cap: int = DEFAULT_TRIAGE_SHORT_CAP,
    full_cap: int = DEFAULT_TRIAGE_FULL_CAP,
    min_stratum_n: int = DEFAULT_MIN_STRATUM_N,
    stage1_top_k: int = DEFAULT_STAGE1_TOP_K,
    rejected_sample_size: int = DEFAULT_REJECTED_SAMPLE_SIZE,
    seed: int = DEFAULT_TRIAGE_SEED,
    require_real_backend_for_promotion: bool = True,
    missing_by_source: dict[str, list[str]] | None = None,
    prospective_top_k: int | None = None,
) -> dict[str, Any]:
    """Evaluate Section 4A Endpoint 5 short-cap triage calibration across both strata.

    Stratifies items strictly by ``full_cap_tokens < full_cap`` (``early_stop``) vs
    ``full_cap_tokens == full_cap`` (``at_cap``). Verifies common non-mock backend, model,
    checkpoint digest, and non-cap execution policy across short vs full runs for promotion.
    """
    short_cap = _require_strict_int(short_cap, "short_cap", min_value=16)
    full_cap = _require_strict_int(full_cap, "full_cap", min_value=short_cap + 1)
    min_stratum_n = _require_strict_int(min_stratum_n, "min_stratum_n", min_value=1)
    stage1_top_k = _require_strict_int(stage1_top_k, "stage1_top_k", min_value=1)
    rejected_sample_size = _require_strict_int(
        rejected_sample_size, "rejected_sample_size", min_value=1
    )
    seed = _require_strict_int(seed, "seed", min_value=0)
    prosp_k = (
        _require_strict_int(prospective_top_k, "prospective_top_k", min_value=1)
        if prospective_top_k is not None
        else stage1_top_k
    )

    seen_ids: set[str] = set()
    seen_bio_conditions: set[str] = set()
    early_stop_items: list[TriageCalibrationItem] = []
    at_cap_items: list[TriageCalibrationItem] = []
    validated_items: list[TriageCalibrationItem] = []

    for idx, item in enumerate(items):
        iid = _require_nonempty_str(item.item_id, f"items[{idx}].item_id")
        if iid in seen_ids:
            raise ValueError(f"Duplicate item_id '{iid}' in triage calibration items.")
        seen_ids.add(iid)
        cid = _require_nonempty_str(item.compound_id, f"items[{idx}].compound_id")
        bio_id = (
            item.biological_condition_id.strip()
            if isinstance(item.biological_condition_id, str) and item.biological_condition_id.strip()
            else cid.lower()
        )
        if bio_id in seen_bio_conditions:
            raise ValueError(
                f"Duplicate biological perturbation '{bio_id}' (item '{iid}'): Endpoint 5 "
                "requires distinct biological perturbations (repeated sampling seeds cannot "
                "be counted as separate perturbations)."
            )
        seen_bio_conditions.add(bio_id)
        s_score = _require_finite_float(item.short_cap_score, f"items[{idx}].short_cap_score")
        f_score = _require_finite_float(item.full_cap_score, f"items[{idx}].full_cap_score")
        m_score = _require_finite_float(item.measured_score, f"items[{idx}].measured_score")
        s_tok = _require_strict_int(item.short_cap_tokens, f"items[{idx}].short_cap_tokens")
        f_tok = _require_strict_int(item.full_cap_tokens, f"items[{idx}].full_cap_tokens")
        if s_tok > short_cap:
            raise ValueError(
                f"items[{idx}] ({iid}): short_cap_tokens={s_tok} exceeds short_cap={short_cap}."
            )
        if f_tok > full_cap:
            raise ValueError(
                f"items[{idx}] ({iid}): full_cap_tokens={f_tok} exceeds full_cap={full_cap}."
            )
        if item.full_at_token_cap is True and f_tok < full_cap:
            raise ValueError(
                f"items[{idx}] ({iid}): full_at_token_cap=True contradicts "
                f"full_cap_tokens={f_tok} < full_cap={full_cap}."
            )
        if item.full_at_token_cap is False and f_tok == full_cap:
            raise ValueError(
                f"items[{idx}] ({iid}): full_at_token_cap=False contradicts "
                f"full_cap_tokens={f_tok} == full_cap={full_cap}."
            )

        clean = TriageCalibrationItem(
            item_id=iid,
            compound_id=cid,
            short_cap_score=s_score,
            full_cap_score=f_score,
            measured_score=m_score,
            short_cap_tokens=s_tok,
            full_cap_tokens=f_tok,
            label=item.label or iid,
            short_finish_reason=item.short_finish_reason,
            full_finish_reason=item.full_finish_reason,
            full_at_token_cap=(f_tok == full_cap),
            short_server_backend=item.short_server_backend,
            full_server_backend=item.full_server_backend,
            short_server_model=item.short_server_model,
            full_server_model=item.full_server_model,
            short_checkpoint_sha256=item.short_checkpoint_sha256,
            full_checkpoint_sha256=item.full_checkpoint_sha256,
            short_execution_fingerprint=item.short_execution_fingerprint,
            full_execution_fingerprint=item.full_execution_fingerprint,
            short_policy_signature=item.short_policy_signature,
            full_policy_signature=item.full_policy_signature,
            biological_condition_id=bio_id,
        )
        validated_items.append(clean)
        if f_tok == full_cap:
            at_cap_items.append(clean)
        else:
            early_stop_items.append(clean)

    early_res = _evaluate_stratum(
        "early_stop",
        early_stop_items,
        min_stratum_n=min_stratum_n,
        stage1_top_k=stage1_top_k,
        rejected_sample_size=rejected_sample_size,
        seed=seed,
    )
    at_cap_res = _evaluate_stratum(
        "at_cap",
        at_cap_items,
        min_stratum_n=min_stratum_n,
        stage1_top_k=stage1_top_k,
        rejected_sample_size=rejected_sample_size,
        seed=seed,
    )

    if early_res["status"] == "inconclusive" or at_cap_res["status"] == "inconclusive":
        overall_status = "inconclusive"
        overall_passed = False
    elif early_res["passed"] and at_cap_res["passed"]:
        overall_status = "pass"
        overall_passed = True
    else:
        overall_status = "fail"
        overall_passed = False

    promotion_blockers: list[str] = []
    if not overall_passed:
        promotion_blockers.append(f"triage_gate_status={overall_status}")
    if short_cap != DEFAULT_TRIAGE_SHORT_CAP or full_cap != DEFAULT_TRIAGE_FULL_CAP:
        promotion_blockers.append(
            f"non_canonical_caps: short_cap={short_cap}, full_cap={full_cap} "
            f"(Endpoint 5 requires 2048 vs 8192)"
        )
    if (
        min_stratum_n != DEFAULT_MIN_STRATUM_N
        or stage1_top_k != DEFAULT_STAGE1_TOP_K
        or rejected_sample_size != DEFAULT_REJECTED_SAMPLE_SIZE
        or seed != DEFAULT_TRIAGE_SEED
    ):
        promotion_blockers.append(
            "non_canonical_endpoint5_parameters (requires min_stratum_n=25, top_k=10, "
            "rejected_sample=15, seed=42)"
        )

    # Incomplete frozen calibration universe blocks promotion
    miss_map = missing_by_source or {}
    for src_name, miss_ids in sorted(miss_map.items()):
        if miss_ids:
            promotion_blockers.append(
                f"incomplete_calibration_universe: {len(miss_ids)} item(s) missing from {src_name}"
            )

    if not require_real_backend_for_promotion:
        promotion_blockers.append(
            "exploratory_only: require_real_backend_for_promotion=False blocks scientific promotion"
        )
    else:
        backends_seen: set[str] = set()
        models_seen: set[str] = set()
        ckpts_seen: set[str] = set()
        for it in validated_items:
            s_be = (it.short_server_backend or "").strip().lower()
            f_be = (it.full_server_backend or "").strip().lower()
            s_mod = (it.short_server_model or "").strip()
            f_mod = (it.full_server_model or "").strip()
            s_ckpt = (it.short_checkpoint_sha256 or "").strip().lower()
            f_ckpt = (it.full_checkpoint_sha256 or "").strip().lower()
            if s_be in {"", "mock", "unknown"} or f_be in {"", "mock", "unknown"}:
                promotion_blockers.append(
                    "invalid_or_mock_server_backend: promotion requires recorded non-mock backend"
                )
                break
            if s_be != f_be:
                promotion_blockers.append(
                    f"mismatched_server_backend: short={s_be!r} != full={f_be!r}"
                )
                break
            if (
                not s_mod
                or not f_mod
                or "mock" in s_mod.lower()
                or "mock" in f_mod.lower()
                or s_mod.lower() == "unknown"
                or f_mod.lower() == "unknown"
            ):
                promotion_blockers.append(
                    "invalid_or_mock_server_model: promotion requires recorded non-mock server_model"
                )
                break
            if s_mod != f_mod:
                promotion_blockers.append(
                    f"mismatched_server_model: short={s_mod!r} != full={f_mod!r}"
                )
                break
            if not _is_valid_sha256(s_ckpt) or not _is_valid_sha256(f_ckpt):
                promotion_blockers.append(
                    "invalid_or_missing_checkpoint_sha256: requires 64-hex SHA-256 on both runs"
                )
                break
            if s_ckpt != f_ckpt:
                promotion_blockers.append(
                    f"mismatched_checkpoint_sha256: short={s_ckpt[:12]} != full={f_ckpt[:12]}"
                )
                break
            if not it.short_execution_fingerprint or not it.full_execution_fingerprint:
                promotion_blockers.append(
                    "missing_execution_fingerprint: promotion requires pinned execution fingerprints"
                )
                break
            s_pol = (it.short_policy_signature or "").strip()
            f_pol = (it.full_policy_signature or "").strip()
            if not s_pol or not f_pol:
                promotion_blockers.append(
                    "missing_execution_policy_signature: promotion requires affirmative matching "
                    "non-cap policy evidence on both short and full runs"
                )
                break
            if s_pol != f_pol:
                promotion_blockers.append(
                    "mismatched_execution_policy: short and full runs differ outside max_new_tokens"
                )
                break
            backends_seen.add(s_be)
            models_seen.add(s_mod)
            ckpts_seen.add(s_ckpt)
        if len(backends_seen) > 1 or len(models_seen) > 1 or len(ckpts_seen) > 1:
            promotion_blockers.append(
                "mixed_checkpoint_or_model_across_items: calibration requires one frozen model/checkpoint"
            )

    promotion_eligible = overall_passed and len(promotion_blockers) == 0

    by_id = {it.item_id: it for it in validated_items}
    # Retrospective stratum calibration evidence (NOT an operational shortlist because strata
    # are defined retrospectively from full-cap 8192 token counts)
    calibration_evidence_by_stratum = {
        sname: [
            {
                "item_id": iid,
                "compound_id": by_id[iid].compound_id,
                "label": by_id[iid].label,
                "stratum": sname,
                "short_cap_score": by_id[iid].short_cap_score,
                "short_cap_tokens": by_id[iid].short_cap_tokens,
                "full_cap_score": by_id[iid].full_cap_score,
                "full_cap_tokens": by_id[iid].full_cap_tokens,
            }
            for iid in sres["stage1_top10_item_ids"]
            if iid in by_id
        ]
        for sname, sres in (("early_stop", early_res), ("at_cap", at_cap_res))
    }

    # Prospective operational shortlist policy (global top-K using Stage-1 2048 scores alone)
    prospective_ranked = sorted(
        validated_items,
        key=lambda it: (-it.short_cap_score, it.item_id),
    )[:prosp_k]
    prospective_shortlist = [
        {
            "item_id": it.item_id,
            "compound_id": it.compound_id,
            "label": it.label,
            "short_cap_score": it.short_cap_score,
            "short_cap_tokens": it.short_cap_tokens,
        }
        for it in prospective_ranked
    ]

    return {
        "schema_version": "1.0",
        "endpoint": "4A.5_short_cap_triage",
        "validated_default_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "candidate_short_cap": short_cap,
        "full_cap": full_cap,
        "status": overall_status,
        "overall_passed": overall_passed,
        "promotion_eligible": promotion_eligible,
        "fast_max_tokens_promoted": promotion_eligible,
        "promotion_blockers": promotion_blockers,
        "missing_by_source": miss_map,
        "two_pass_calls_note": (
            "Two-pass triage increases total HTTP calls (N + Stage-2 confirmations) even when "
            "total generated tokens stay <= 50% of a full 8,192-token sweep."
        ),
        "prospective_policy_note": (
            "Stratum-specific top-10 lists are retrospective calibration evidence conditioned on "
            "full-cap (8192) token strata; operational Stage-1 shortlisting selects globally by "
            "short-cap score (tie-break item_id ascending) without knowledge of full-cap strata."
        ),
        "strata": {
            "early_stop": early_res,
            "at_cap": at_cap_res,
        },
        "calibration_evidence_by_stratum": calibration_evidence_by_stratum,
        "operational_prospective_shortlist": prospective_shortlist,
        "shortlist": prospective_shortlist,
    }


def _extract_stable_compound_id(spec: PerturbationSpec | None, rec: ScreenResultRecord) -> str:
    """Resolve a stable, non-mutable compound/perturbation identifier (never falling back to rec.label)."""
    if spec is not None:
        meta_cid = (spec.metadata or {}).get("compound_id")
        if isinstance(meta_cid, str) and meta_cid.strip():
            return meta_cid.strip()
        if spec.drug_name and spec.drug_name.strip():
            return spec.drug_name.strip()
        if spec.gene and spec.gene.strip():
            return spec.gene.strip().upper()
    raise ValueError(
        f"Item '{rec.item_id}' lacks a stable compound_id (set metadata.compound_id, "
        "drug_name, or gene rather than relying on mutable display label)."
    )


def _policy_signature_without_cap(
    manifest: RunManifest,
    spec: PerturbationSpec | None,
    rec: ScreenResultRecord,
    gene_order_sha: str,
) -> str:
    eff_gen = manifest.effective_generation_for(spec) if spec is not None else manifest.generation
    policy = {
        "dataset": manifest.dataset,
        "cell_idx": int(rec.cell_idx),
        "control_sha256": rec.control_sha256 or manifest.control_pack_sha256 or "",
        "gene_order_sha256": gene_order_sha,
        "decoder_sha256": rec.decoder_sha256 or "",
        "mean_delta_sha256": rec.mean_delta_sha256 or "",
        "prompt_sha256": rec.prompt_sha256 or "",
        "tokenizer_sha256": rec.tokenizer_sha256 or "",
        "prompt_sort_mode": manifest.effective_prompt_sort_mode(),
        "parse_mode": rec.parse_mode or manifest.effective_parse_mode(),
        "collision_policy": rec.collision_policy or manifest.effective_collision_policy(),
        "crispr_direction_mode": manifest.effective_crispr_direction_mode(),
        "temperature": (
            rec.effective_temperature
            if rec.effective_temperature is not None
            else eff_gen.temperature
        ),
        "top_p": rec.effective_top_p if rec.effective_top_p is not None else eff_gen.top_p,
        "top_k": (
            rec.effective_top_k
            if rec.effective_top_k is not None
            else (eff_gen.top_k if manifest.send_top_k else None)
        ),
        "seed": rec.effective_seed if rec.effective_seed is not None else eff_gen.seed,
    }
    return json.dumps(policy, sort_keys=True, separators=(",", ":"))


def _load_validated_run_scores(
    store: RunStore,
    *,
    signature: LinearSignature,
    expected_cap: int,
) -> tuple[RunManifest, dict[str, tuple[ScreenResultRecord, PerturbationSpec | None, float, str]]]:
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

    scored: dict[str, tuple[ScreenResultRecord, PerturbationSpec | None, float, str]] = {}
    for item_id, rec in latest.items():
        if rec.status != "ok":
            continue
        spec = spec_by_id.get(item_id)
        eff_gen = manifest.effective_generation_for(spec) if spec is not None else manifest.generation
        actual_cap = rec.effective_max_tokens or eff_gen.max_new_tokens
        if actual_cap != expected_cap:
            raise ValueError(
                f"Run '{store.run_dir}' item '{item_id}' used max_new_tokens={actual_cap}, "
                f"expected {expected_cap}."
            )
        if rec.completion_tokens is None:
            raise ValueError(
                f"Run '{store.run_dir}' item '{item_id}' is missing completion_tokens."
            )
        val, arrays = store.load_and_validate_record_vectors(rec, require_sha256=require_sha)
        if not val.is_valid or arrays is None:
            raise ValueError(f"Invalid vector for '{item_id}' in '{store.run_dir}': {val.error}")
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
        prog = decompose_linear_program(
            arrays["ctrl_expr"],
            arrays["baseline"],
            arrays["predicted_expr"],
            genes,
            signature,
            measured_mask=measured_mask,
        )
        if prog.score_model_increment is None:
            raise ValueError(
                f"Signature '{signature.name}' has zero measured coverage on item '{item_id}' "
                f"in '{store.run_dir}'."
            )
        pol_sig = _policy_signature_without_cap(manifest, spec, rec, gene_sha)
        scored[item_id] = (rec, spec, float(prog.score_model_increment), pol_sig)
    return manifest, scored


def calibrate_triage_runs(
    short_run_dir: str | Path,
    full_run_dir: str | Path,
    measured_scores_by_item: dict[str, float],
    *,
    signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    short_cap: int = DEFAULT_TRIAGE_SHORT_CAP,
    full_cap: int = DEFAULT_TRIAGE_FULL_CAP,
    min_stratum_n: int = DEFAULT_MIN_STRATUM_N,
    stage1_top_k: int = DEFAULT_STAGE1_TOP_K,
    rejected_sample_size: int = DEFAULT_REJECTED_SAMPLE_SIZE,
    seed: int = DEFAULT_TRIAGE_SEED,
    expected_item_ids: set[str] | list[str] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate a short-cap run against a full-cap run on a frozen item universe."""
    short_store = RunStore(short_run_dir)
    full_store = RunStore(full_run_dir)

    short_manifest, short_scored = _load_validated_run_scores(
        short_store, signature=signature, expected_cap=short_cap
    )
    full_manifest, full_scored = _load_validated_run_scores(
        full_store, signature=signature, expected_cap=full_cap
    )
    if short_manifest.dataset != full_manifest.dataset:
        raise ValueError(
            f"Dataset mismatch between short run ({short_manifest.dataset}) and "
            f"full run ({full_manifest.dataset})."
        )

    # Freeze calibration universe BEFORE scoring so missing/failed items cannot vanish silently
    if expected_item_ids is not None:
        frozen_universe = {str(x).strip() for x in expected_item_ids if str(x).strip()}
    else:
        frozen_universe = (
            {s.item_id for s in short_manifest.perturbations}
            | {s.item_id for s in full_manifest.perturbations}
            | set(measured_scores_by_item.keys())
        )
    if not frozen_universe:
        raise ValueError("Frozen calibration universe is empty.")

    missing_by_source = {
        "short_run": sorted(frozen_universe - set(short_scored)),
        "full_run": sorted(frozen_universe - set(full_scored)),
        "measured_scores": sorted(frozen_universe - set(measured_scores_by_item)),
    }
    shared_ids = sorted(
        frozen_universe & set(short_scored) & set(full_scored) & set(measured_scores_by_item)
    )
    if not shared_ids:
        raise ValueError(
            "No overlapping completed items found across short run, full run, and measured_scores_by_item."
        )

    calib_items: list[TriageCalibrationItem] = []
    for iid in shared_ids:
        s_rec, s_spec, s_score, s_pol = short_scored[iid]
        f_rec, f_spec, f_score, f_pol = full_scored[iid]
        if (
            s_rec.condition_sha256
            and f_rec.condition_sha256
            and s_rec.condition_sha256 != f_rec.condition_sha256
        ):
            raise ValueError(
                f"Condition digest mismatch on item '{iid}' between short run and full run."
            )
        if s_pol != f_pol:
            raise ValueError(
                f"Non-cap execution policy mismatch on item '{iid}' between short run and full run."
            )
        cid = _extract_stable_compound_id(f_spec or s_spec, f_rec)
        bio_cond_id = (
            compute_seedless_condition_key(
                full_manifest.dataset,
                f_spec or s_spec,
                cell_idx=f_rec.cell_idx,
                control_digest=f_rec.control_sha256 or full_manifest.control_pack_sha256,
            )
            if (f_spec or s_spec) is not None
            else cid.lower()
        )
        assert s_rec.completion_tokens is not None and f_rec.completion_tokens is not None
        calib_items.append(
            TriageCalibrationItem(
                item_id=iid,
                compound_id=cid,
                label=f_rec.label or s_rec.label or iid,
                short_cap_score=s_score,
                full_cap_score=f_score,
                measured_score=_require_finite_float(
                    measured_scores_by_item[iid], f"measured_scores_by_item[{iid!r}]"
                ),
                short_cap_tokens=s_rec.completion_tokens,
                full_cap_tokens=f_rec.completion_tokens,
                short_finish_reason=s_rec.finish_reason,
                full_finish_reason=f_rec.finish_reason,
                full_at_token_cap=f_rec.at_token_cap,
                short_server_backend=s_rec.server_backend,
                full_server_backend=f_rec.server_backend,
                short_server_model=s_rec.server_model,
                full_server_model=f_rec.server_model,
                short_checkpoint_sha256=s_rec.checkpoint_sha256,
                full_checkpoint_sha256=f_rec.checkpoint_sha256,
                short_execution_fingerprint=s_rec.execution_fingerprint,
                full_execution_fingerprint=f_rec.execution_fingerprint,
                short_policy_signature=s_pol,
                full_policy_signature=f_pol,
                biological_condition_id=bio_cond_id,
            )
        )

    result = evaluate_short_cap_triage(
        calib_items,
        short_cap=short_cap,
        full_cap=full_cap,
        min_stratum_n=min_stratum_n,
        stage1_top_k=stage1_top_k,
        rejected_sample_size=rejected_sample_size,
        seed=seed,
        missing_by_source=missing_by_source,
    )
    # Build operational prospective shortlist from ALL scored short-run items (independently of
    # full-run confirmation or measured availability so top Stage-1 hits never vanish!)
    prospective_all_short = sorted(
        (
            {
                "item_id": iid,
                "compound_id": _extract_stable_compound_id(s_spec, s_rec),
                "label": s_rec.label or iid,
                "short_cap_score": s_score,
                "short_cap_tokens": s_rec.completion_tokens,
            }
            for iid, (s_rec, s_spec, s_score, _) in short_scored.items()
        ),
        key=lambda r: (-r["short_cap_score"], r["item_id"]),
    )[:stage1_top_k]
    result["operational_prospective_shortlist"] = prospective_all_short
    result["shortlist"] = prospective_all_short
    result["frozen_universe_size"] = len(frozen_universe)
    result["paired_items_evaluated"] = len(shared_ids)
    result["short_run_id"] = short_manifest.run_id
    result["full_run_id"] = full_manifest.run_id
    result["dataset"] = full_manifest.dataset
    result["signature_name"] = signature.name

    out = Path(output_path).expanduser().resolve() if output_path else (short_store.run_dir / "shortlist.json")
    _atomic_write_json(out, result)
    result["shortlist_path"] = str(out)
    return result


def build_stage1_shortlist(
    run_dir: str | Path,
    *,
    top_k: int = DEFAULT_STAGE1_TOP_K,
    expected_short_cap: int = DEFAULT_TRIAGE_SHORT_CAP,
    signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export an uncalibrated prospective Stage-1 shortlist.json sidecar enforcing expected_short_cap."""
    top_k = _require_strict_int(top_k, "top_k", min_value=1)
    expected_short_cap = _require_strict_int(expected_short_cap, "expected_short_cap", min_value=16)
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

    scored_rows: list[dict[str, Any]] = []
    for iid, rec in sorted(latest.items()):
        if rec.status != "ok":
            continue
        spec = spec_by_id.get(iid)
        eff_gen = manifest.effective_generation_for(spec) if spec is not None else manifest.generation
        actual_cap = rec.effective_max_tokens or eff_gen.max_new_tokens
        if actual_cap != expected_short_cap:
            raise ValueError(
                f"Stage-1 shortlist requires uniform max_new_tokens={expected_short_cap}, "
                f"but item '{iid}' used {actual_cap}."
            )
        val, arrays = store.load_and_validate_record_vectors(rec, require_sha256=require_sha)
        if not val.is_valid or arrays is None:
            continue
        genes = arrays["genes"]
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
        prog = decompose_linear_program(
            arrays["ctrl_expr"],
            arrays["baseline"],
            arrays["predicted_expr"],
            genes,
            signature,
            measured_mask=measured_mask,
        )
        if prog.score_model_increment is None:
            continue
        cid = _extract_stable_compound_id(spec, rec)
        scored_rows.append(
            {
                "item_id": iid,
                "compound_id": cid,
                "label": rec.label or iid,
                "score_model_increment": float(prog.score_model_increment),
                "completion_tokens": rec.completion_tokens,
                "effective_max_tokens": actual_cap,
                "at_token_cap": rec.at_token_cap,
                "finish_reason": rec.finish_reason,
            }
        )

    scored_rows.sort(key=lambda r: (-r["score_model_increment"], r["item_id"]))
    selected = scored_rows[:top_k]
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": manifest.run_id,
        "dataset": manifest.dataset,
        "signature_name": signature.name,
        "expected_short_cap": expected_short_cap,
        "triage_calibration_status": "uncalibrated",
        "fast_max_tokens_promoted": False,
        "validated_default_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "top_k": top_k,
        "n_candidates_scored": len(scored_rows),
        "operational_prospective_shortlist": selected,
        "shortlist": selected,
    }
    out = Path(output_path).expanduser().resolve() if output_path else (store.run_dir / "shortlist.json")
    _atomic_write_json(out, payload)
    payload["shortlist_path"] = str(out)
    return payload

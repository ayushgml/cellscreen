"""WS-5 multi-context panel expansion and sampling stability evaluator (Section 4A, Endpoint 3).

Distinguishes technical control-cell indices within a single line (e.g. 100 A549 profiles)
from independent biological donors/preparations/lines, and evaluates K=5 sampling stability
at T=0.7 per frozen ``(backend, checkpoint_sha256, control_cell_id, execution_policy)``
configuration while logging ``T=0.0`` descriptively (never gating promotion or suppressing
a valid T=0.7 decision).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import (
    _resolve_spec_dose_um,
    cosine_similarity_safe,
    normalize_dose_to_um,
    parse_concentration_string,
)
from cellscreen.constants import CURRENT_MANIFEST_SCHEMA_VERSION
from cellscreen.schemas import (
    GenerationOverride,
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
)
from cellscreen.store import RunStore, compute_gene_order_sha256

DEFAULT_STABILITY_K = 5
DEFAULT_MIN_VALID_CONDITIONS = 10
DEFAULT_TARGET_TEMPERATURE = 0.7
DEFAULT_STABILITY_BOOTSTRAP_N = 1000
DEFAULT_STABILITY_BOOTSTRAP_SEED = 42

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _is_valid_sha256(value: str | None) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value.strip().lower()) is not None


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    return ival


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fval


def _normalize_exposure_hours(raw: Any) -> float | None:
    """Normalize exposure_hours matching RunManifest/compute_condition_digest (accepts numeric strings)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError("metadata.exposure_hours must be a finite non-negative number, not bool.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"metadata.exposure_hours must be a finite non-negative number, got {raw!r}."
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"metadata.exposure_hours must be finite and >= 0, got {val!r}.")
    return val


def _canonicalize_component_for_condition(
    comp: Any,
    *,
    dataset: str,
    spec_for_single_dose: PerturbationSpec | None = None,
) -> dict[str, Any]:
    d = comp.model_dump(exclude_none=True)
    if comp.modality == "small_molecule":
        if spec_for_single_dose is not None:
            dose_um = _resolve_spec_dose_um(spec_for_single_dose)
        else:
            parsed = parse_concentration_string(comp.concentration) if comp.concentration else None
            dose_um = normalize_dose_to_um(parsed[0], parsed[1]) if parsed is not None else None
        if dose_um is not None:
            d["concentration"] = f"{round(dose_um, 9)} uM"
        if "drug_name" in d and isinstance(d["drug_name"], str):
            d["drug_name"] = d["drug_name"].strip().lower()
    elif comp.modality in ("crispr", "cytokine") and isinstance(d.get("gene"), str):
        d["gene"] = d["gene"].strip().upper()
    return d


def compute_seedless_condition_key(
    dataset: str,
    spec: PerturbationSpec,
    *,
    cell_idx: int,
    control_digest: str | None = None,
    bio_prep_id: str | None = None,
) -> str:
    """Deterministic SHA-256 of canonical physical biological condition (excluding seed & execution policy).

    Normalizes equivalent small-molecule doses (e.g. ``1 uM`` == ``1000 nM``), retains
    ``vehicle`` / ``vehicle_id``, ``exposure_hours``, and ``bio_prep_id`` so distinct
    treatments never merge while equivalent unit notations map to one physical condition.
    """
    raw_comps = spec.as_components()
    if len(raw_comps) == 1:
        comps = [
            _canonicalize_component_for_condition(
                raw_comps[0], dataset=dataset, spec_for_single_dose=spec
            )
        ]
    else:
        comps = [
            _canonicalize_component_for_condition(c, dataset=dataset) for c in raw_comps
        ]
    meta = spec.metadata or {}
    payload: dict[str, Any] = {
        "dataset": dataset,
        "cell_idx": int(cell_idx),
        "control_digest": control_digest,
        "modality": spec.modality,
        "components": comps,
    }
    exp_val = _normalize_exposure_hours(meta.get("exposure_hours"))
    if exp_val is not None:
        payload["exposure_hours"] = exp_val
    for vk in ("vehicle", "vehicle_id", "control_vehicle"):
        vv = meta.get(vk)
        if isinstance(vv, str) and vv.strip():
            payload["vehicle"] = vv.strip().lower()
            break
    eff_bp = bio_prep_id or (meta.get("bio_prep_id") if isinstance(meta.get("bio_prep_id"), str) else None)
    if eff_bp and eff_bp.strip():
        payload["bio_prep_id"] = eff_bp.strip()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def expand_panel_manifest(
    base_manifest: RunManifest,
    *,
    cell_indices: list[int] | None = None,
    seeds: list[int] | None = None,
    cell_metadata: dict[int, dict[str, Any]] | None = None,
    temperature: float | None = None,
    run_id: str | None = None,
) -> tuple[RunManifest, dict[str, Any]]:
    """Expand a manifest across control cell indices and/or sampling seeds.

    Always produces a current-schema (``v1.1``) manifest with explicit prompt/parser/collision/
    direction modes, clears cell-specific metadata/digests when ``cell_idx`` changes (resolving
    destination cell identity cleanly), and distinguishes technical ``cell_idx`` profiles within
    one cell line from independent biological preparations (``bio_prep_id``) or cell lines.
    """
    if not base_manifest.perturbations:
        raise ValueError("base_manifest.perturbations must be non-empty to expand a panel.")

    eff_cells = (
        [_require_strict_int(c, "cell_indices[]", min_value=0) for c in cell_indices]
        if cell_indices is not None
        else None
    )
    if eff_cells is not None:
        if not eff_cells:
            raise ValueError("cell_indices must be non-empty when provided.")
        if len(set(eff_cells)) != len(eff_cells):
            raise ValueError(f"Duplicate entries in cell_indices: {eff_cells}.")

    eff_seeds = (
        [_require_strict_int(s, "seeds[]") for s in seeds]
        if seeds is not None
        else None
    )
    if eff_seeds is not None:
        if not eff_seeds:
            raise ValueError("seeds must be non-empty when provided.")
        if len(set(eff_seeds)) != len(eff_seeds):
            raise ValueError(f"Duplicate entries in seeds: {eff_seeds}.")

    if temperature is not None:
        temp_val = _require_finite_float(temperature, "temperature")
        if temp_val < 0.0 or temp_val > 2.0:
            raise ValueError(f"temperature must be in [0.0, 2.0], got {temp_val}.")
    else:
        temp_val = None

    meta_map = cell_metadata or {}
    panel_cell_list = (
        eff_cells
        if eff_cells is not None
        else sorted(
            {
                s.cell_idx if s.cell_idx is not None else base_manifest.cell_idx
                for s in base_manifest.perturbations
            }
        )
    )
    bio_preps: set[str] = set()
    cell_line_ids: set[str] = set()
    for cidx in panel_cell_list:
        cm = meta_map.get(cidx) or {}
        bp = cm.get("bio_prep_id")
        cl = cm.get("cell_line_id") or cm.get("cell_line")
        if isinstance(bp, str) and bp.strip():
            bio_preps.add(bp.strip())
        if isinstance(cl, str) and cl.strip():
            cell_line_ids.add(cl.strip())

    # Technical vs independent biological unit classification
    if len(panel_cell_list) > 1 and (
        len(bio_preps) >= len(panel_cell_list) or len(cell_line_ids) >= len(panel_cell_list)
    ):
        panel_unit_type = "independent_biological_unit"
    elif len(panel_cell_list) == 1:
        panel_unit_type = "single_control_profile"
    else:
        panel_unit_type = "technical_cell_index"

    cell_specific_meta_keys = ("cell_line", "cell_line_id", "bio_prep_id", "cell_id")
    expanded_specs: list[PerturbationSpec] = []
    for base_spec in base_manifest.perturbations:
        orig_cidx = base_spec.cell_idx if base_spec.cell_idx is not None else base_manifest.cell_idx
        spec_cells = eff_cells if eff_cells is not None else [orig_cidx]
        spec_seeds: list[int | None]
        if eff_seeds is not None:
            spec_seeds = list(eff_seeds)
        else:
            existing_seed = (
                base_spec.seed
                if base_spec.seed is not None
                else (
                    base_spec.generation.seed
                    if base_spec.generation is not None
                    else base_manifest.generation.seed
                )
            )
            spec_seeds = [existing_seed]

        for cidx in spec_cells:
            cm = dict(meta_map.get(cidx) or {})
            cell_changed = cidx != orig_cidx
            # Never inherit a prior cell's digest or metadata when moving to a different cell_idx
            if cm.get("control_digest"):
                resolved_c_digest: str | None = str(cm["control_digest"])
            elif cell_changed:
                resolved_c_digest = None
            else:
                resolved_c_digest = base_spec.control_digest

            cond_key = compute_seedless_condition_key(
                base_manifest.dataset,
                base_spec,
                cell_idx=cidx,
                control_digest=resolved_c_digest or base_manifest.control_pack_sha256,
            )
            for s_val in spec_seeds:
                new_meta = dict(base_spec.metadata or {})
                if cell_changed:
                    for k in cell_specific_meta_keys:
                        new_meta.pop(k, None)
                new_meta["panel_condition_key"] = cond_key
                new_meta["panel_unit_type"] = panel_unit_type
                for k in cell_specific_meta_keys:
                    if cm.get(k):
                        new_meta[k] = cm[k]

                gen_override = base_spec.generation
                if temp_val is not None:
                    gen_data = (
                        gen_override.model_dump(exclude_none=True)
                        if gen_override is not None
                        else {}
                    )
                    if gen_override is not None and gen_override.disable_top_k:
                        gen_data["disable_top_k"] = True
                    gen_data["temperature"] = temp_val
                    gen_override = GenerationOverride(**gen_data)

                raw_spec = base_spec.model_dump(
                    exclude={
                        "item_id",
                        "item_id_user_supplied",
                        "item_id_provenance_explicit",
                    }
                )
                raw_spec["item_id"] = ""
                raw_spec["item_id_user_supplied"] = False
                raw_spec["cell_idx"] = cidx
                raw_spec["seed"] = s_val
                raw_spec["control_digest"] = resolved_c_digest
                raw_spec["generation"] = gen_override
                raw_spec["metadata"] = new_meta
                expanded_specs.append(PerturbationSpec(**raw_spec))

    # Always emit a current-schema manifest with explicit prompt/parser/collision/direction modes
    manifest_data = base_manifest.model_dump()
    manifest_data["schema_version"] = CURRENT_MANIFEST_SCHEMA_VERSION
    manifest_data["prompt_sort_mode"] = base_manifest.effective_prompt_sort_mode()
    manifest_data["parse_mode"] = base_manifest.effective_parse_mode()
    manifest_data["collision_policy"] = base_manifest.effective_collision_policy()
    manifest_data["crispr_direction_mode"] = base_manifest.effective_crispr_direction_mode()
    if run_id is not None:
        manifest_data["run_id"] = run_id
    manifest_data["perturbations"] = expanded_specs
    expanded_manifest = RunManifest(**manifest_data)

    n_effective_bio = max(len(bio_preps), len(cell_line_ids), 1 if panel_cell_list else 0)
    summary = {
        "schema_version": expanded_manifest.schema_version,
        "panel_unit_type": panel_unit_type,
        "n_base_perturbations": len(base_manifest.perturbations),
        "n_cell_indices": len(panel_cell_list),
        "n_distinct_bio_preps": len(bio_preps),
        "n_distinct_cell_lines": len(cell_line_ids),
        "n_seeds": len(eff_seeds) if eff_seeds is not None else 1,
        "total_expanded_items": len(expanded_manifest.perturbations),
        "technical_vs_biological_warning": (
            f"Panel spans {len(panel_cell_list)} control indices across only {n_effective_bio} "
            "distinct biological unit(s); treat repeated cell indices within one cell line as "
            "technical profiles rather than independent biological donors/lines."
            if len(panel_cell_list) > n_effective_bio
            else None
        ),
    }
    return expanded_manifest, summary


@dataclass(frozen=True)
class StabilityObservation:
    """One seeded prediction vector for sampling-stability evaluation (Section 4A, Endpoint 3)."""

    item_id: str
    condition_key: str
    seed: int
    temperature: float
    p_minus_b: np.ndarray
    backend: str
    checkpoint_sha256: str
    control_cell_id: str
    measured_mask: np.ndarray | None = None
    gene_order_sha256: str | None = None
    execution_policy_key: str = "default"
    server_model: str | None = None
    execution_fingerprint: str | None = None


def _evaluate_temperature_slice(
    obs_list: list[StabilityObservation],
    *,
    required_k: int,
    min_valid_conditions: int,
    n_bootstrap: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    by_condition: dict[str, list[StabilityObservation]] = {}
    for ob in obs_list:
        by_condition.setdefault(ob.condition_key, []).append(ob)

    valid_conditions: list[dict[str, Any]] = []
    excluded_zero_residual: list[str] = []
    excluded_incomplete_seeds: list[dict[str, Any]] = []

    for cond_key in sorted(by_condition):
        group = by_condition[cond_key]
        seeds_seen: set[int] = set()
        for ob in group:
            if ob.seed in seeds_seen:
                raise ValueError(
                    f"Duplicate seed={ob.seed} for condition '{cond_key}' in frozen configuration."
                )
            seeds_seen.add(ob.seed)
        if len(group) != required_k:
            excluded_incomplete_seeds.append(
                {
                    "condition_key": cond_key,
                    "n_seeds": len(group),
                    "required_k": required_k,
                }
            )
            continue

        group_sorted = sorted(group, key=lambda o: o.seed)
        vec_len = group_sorted[0].p_minus_b.shape[0]
        ref_gene_sha = group_sorted[0].gene_order_sha256
        shared_mask: np.ndarray | None = None
        for ob in group_sorted:
            if ob.p_minus_b.ndim != 1 or ob.p_minus_b.shape[0] != vec_len:
                raise ValueError(
                    f"Vector length mismatch in condition '{cond_key}': "
                    f"expected 1D length {vec_len}, got shape {ob.p_minus_b.shape}."
                )
            if not np.all(np.isfinite(ob.p_minus_b)):
                raise ValueError(f"Non-finite p_minus_b in item '{ob.item_id}'.")
            if (ref_gene_sha is not None or ob.gene_order_sha256 is not None) and (
                ob.gene_order_sha256 != ref_gene_sha
            ):
                    raise ValueError(
                        f"Ordered gene identity mismatch in condition '{cond_key}': "
                        f"item '{ob.item_id}' gene_order_sha256={ob.gene_order_sha256!r} != {ref_gene_sha!r}."
                    )
            if ob.measured_mask is not None:
                m = np.asarray(ob.measured_mask, dtype=np.bool_)
                if m.ndim != 1 or m.shape[0] != vec_len:
                    raise ValueError(
                        f"measured_mask shape mismatch in item '{ob.item_id}': {m.shape}."
                    )
                shared_mask = m if shared_mask is None else (shared_mask & m)

        vecs = [
            ob.p_minus_b[shared_mask] if shared_mask is not None else ob.p_minus_b
            for ob in group_sorted
        ]
        pairwise_cos: list[float] = []
        has_zero_residual = False
        for a, b in combinations(vecs, 2):
            c = cosine_similarity_safe(a, b)
            if c is None:
                has_zero_residual = True
                break
            pairwise_cos.append(float(c))

        if has_zero_residual:
            excluded_zero_residual.append(cond_key)
            continue

        cond_med = float(np.median(np.asarray(pairwise_cos, dtype=np.float64)))
        valid_conditions.append(
            {
                "condition_key": cond_key,
                "seeds": [ob.seed for ob in group_sorted],
                "item_ids": [ob.item_id for ob in group_sorted],
                "n_pairs": len(pairwise_cos),
                "median_pairwise_cos": cond_med,
                "min_pairwise_cos": float(min(pairwise_cos)),
                "max_pairwise_cos": float(max(pairwise_cos)),
            }
        )

    n_valid = len(valid_conditions)
    if n_valid == 0:
        return {
            "n_conditions_total": len(by_condition),
            "n_valid_conditions": 0,
            "n_excluded_zero_residual": len(excluded_zero_residual),
            "excluded_zero_residual_conditions": excluded_zero_residual,
            "excluded_incomplete_seed_conditions": excluded_incomplete_seeds,
            "across_condition_median": None,
            "across_condition_iqr": None,
            "bootstrap_ci_95": None,
            "per_condition": [],
            "status": "inconclusive",
            "metric_passed": False,
        }

    medians_arr = np.asarray(
        [vc["median_pairwise_cos"] for vc in valid_conditions], dtype=np.float64
    )
    across_median = float(np.median(medians_arr))
    q25, q75 = [float(x) for x in np.percentile(medians_arr, [25.0, 75.0])]
    iqr = float(q75 - q25)

    rng = np.random.default_rng(bootstrap_seed)
    draw_idx = rng.integers(0, n_valid, size=(n_bootstrap, n_valid))
    boot_medians = np.median(medians_arr[draw_idx], axis=1)
    ci_low, ci_high = [float(x) for x in np.percentile(boot_medians, [2.5, 97.5])]

    if n_valid < min_valid_conditions:
        status = "inconclusive"
        metric_passed = False
    else:
        metric_passed = (across_median >= 0.80) and (iqr <= 0.10) and (ci_low >= 0.75)
        status = "pass" if metric_passed else "fail"

    return {
        "n_conditions_total": len(by_condition),
        "n_valid_conditions": n_valid,
        "n_excluded_zero_residual": len(excluded_zero_residual),
        "excluded_zero_residual_conditions": excluded_zero_residual,
        "excluded_incomplete_seed_conditions": excluded_incomplete_seeds,
        "across_condition_median": across_median,
        "across_condition_q25": q25,
        "across_condition_q75": q75,
        "across_condition_iqr": iqr,
        "bootstrap_n": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_ci_95": [ci_low, ci_high],
        "per_condition": valid_conditions,
        "status": status,
        "metric_passed": metric_passed,
    }


def evaluate_sampling_stability(
    observations: list[StabilityObservation],
    *,
    required_k: int = DEFAULT_STABILITY_K,
    min_valid_conditions: int = DEFAULT_MIN_VALID_CONDITIONS,
    target_temperature: float = DEFAULT_TARGET_TEMPERATURE,
    n_bootstrap: int = DEFAULT_STABILITY_BOOTSTRAP_N,
    bootstrap_seed: int = DEFAULT_STABILITY_BOOTSTRAP_SEED,
    require_real_backend_for_promotion: bool = True,
) -> dict[str, Any]:
    """Evaluate Section 4A Endpoint 3 sampling stability per frozen configuration.

    Groups strictly by ``(backend, checkpoint_sha256, control_cell_id, execution_policy_key)``
    so multiple generation policies applied to one biological perturbation cannot inflate the
    distinct-condition count. ``T = 0.7`` gates promotion (``stability_high``); ``T = 0.0``
    is logged descriptively and never gates promotion or suppresses a valid T=0.7 decision.
    """
    required_k = _require_strict_int(required_k, "required_k", min_value=2)
    min_valid_conditions = _require_strict_int(
        min_valid_conditions, "min_valid_conditions", min_value=1
    )
    target_temperature = _require_finite_float(target_temperature, "target_temperature")
    n_bootstrap = _require_strict_int(n_bootstrap, "n_bootstrap", min_value=10)
    bootstrap_seed = _require_strict_int(bootstrap_seed, "bootstrap_seed", min_value=0)

    grouped: dict[tuple[str, str, str, str], list[StabilityObservation]] = {}
    for idx, ob in enumerate(observations):
        _require_strict_int(ob.seed, f"observations[{idx}].seed")
        _require_finite_float(ob.temperature, f"observations[{idx}].temperature")
        if not ob.condition_key or not ob.condition_key.strip():
            raise ValueError(f"observations[{idx}].condition_key must be non-empty.")
        cfg_key = (
            (ob.backend or "unknown").strip(),
            (ob.checkpoint_sha256 or "unknown").strip(),
            (ob.control_cell_id or "unknown").strip(),
            (ob.execution_policy_key or "default").strip(),
        )
        grouped.setdefault(cfg_key, []).append(ob)

    config_results: list[dict[str, Any]] = []
    for cfg_key in sorted(grouped):
        backend, ckpt_sha, ctrl_cell_id, policy_key = cfg_key
        cfg_obs = grouped[cfg_key]
        t_gate_obs = [o for o in cfg_obs if abs(o.temperature - target_temperature) <= 1e-9]
        t_zero_obs = [o for o in cfg_obs if abs(o.temperature) <= 1e-9]
        t_other_obs = [
            o
            for o in cfg_obs
            if abs(o.temperature - target_temperature) > 1e-9 and abs(o.temperature) > 1e-9
        ]

        gate_slice = _evaluate_temperature_slice(
            t_gate_obs,
            required_k=required_k,
            min_valid_conditions=min_valid_conditions,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
        )
        t0_descriptive: dict[str, Any] | None = None
        if t_zero_obs:
            try:
                t0_raw = _evaluate_temperature_slice(
                    t_zero_obs,
                    required_k=required_k,
                    min_valid_conditions=min_valid_conditions,
                    n_bootstrap=n_bootstrap,
                    bootstrap_seed=bootstrap_seed,
                )
                t0_raw["gates_promotion"] = False
                t0_descriptive = t0_raw
            except ValueError as exc:
                # Never allow descriptive T=0.0 issues to suppress a valid T=0.7 decision
                t0_descriptive = {
                    "gates_promotion": False,
                    "status": "diagnostic_error",
                    "error": str(exc),
                }

        promotion_blockers: list[str] = []
        if not gate_slice["metric_passed"]:
            promotion_blockers.append(f"t_0_7_status={gate_slice['status']}")
        if (
            required_k != DEFAULT_STABILITY_K
            or min_valid_conditions != DEFAULT_MIN_VALID_CONDITIONS
            or abs(target_temperature - DEFAULT_TARGET_TEMPERATURE) > 1e-9
            or n_bootstrap != DEFAULT_STABILITY_BOOTSTRAP_N
            or bootstrap_seed != DEFAULT_STABILITY_BOOTSTRAP_SEED
        ):
            promotion_blockers.append(
                "non_canonical_endpoint3_parameters (requires K=5, >=10 valid conditions, "
                "T=0.7, B=1000, seed=42)"
            )
        if not require_real_backend_for_promotion:
            promotion_blockers.append(
                "exploratory_only: require_real_backend_for_promotion=False blocks scientific promotion"
            )
        else:
            be_low = backend.lower()
            if not be_low or be_low in {"mock", "unknown"}:
                promotion_blockers.append(f"invalid_backend_for_promotion={backend!r}")
            if not _is_valid_sha256(ckpt_sha):
                promotion_blockers.append(
                    f"invalid_checkpoint_sha256={ckpt_sha!r} (requires 64-hex SHA-256 digest)"
                )
            if not ctrl_cell_id or ctrl_cell_id.lower() == "unknown":
                promotion_blockers.append("missing_control_cell_id")
            if not t_gate_obs or any(
                not (o.server_model and o.server_model.strip())
                or "mock" in o.server_model.lower()
                or o.server_model.strip().lower() == "unknown"
                for o in t_gate_obs
            ):
                promotion_blockers.append(
                    "missing_or_mock_server_model: promotion requires recorded non-mock server_model"
                )
            if not t_gate_obs or any(
                not (o.execution_fingerprint and o.execution_fingerprint.strip())
                for o in t_gate_obs
            ):
                promotion_blockers.append(
                    "missing_execution_fingerprint: promotion requires recorded execution_fingerprint"
                )

        stability_high = bool(gate_slice["metric_passed"] and len(promotion_blockers) == 0)
        has_target_temp = len(t_gate_obs) > 0
        config_results.append(
            {
                "frozen_configuration": {
                    "backend": backend,
                    "checkpoint_sha256": ckpt_sha,
                    "control_cell_id": ctrl_cell_id,
                    "execution_policy_key": policy_key,
                },
                "has_target_temperature_evidence": has_target_temp,
                "target_temperature": target_temperature,
                "required_k": required_k,
                "min_valid_conditions": min_valid_conditions,
                "status": gate_slice["status"] if has_target_temp else "descriptive_only",
                "metric_passed": gate_slice["metric_passed"] if has_target_temp else False,
                "stability_high": stability_high if has_target_temp else False,
                "promotion_eligible": stability_high if has_target_temp else False,
                "promotion_blockers": promotion_blockers if has_target_temp else ["descriptive_only_no_t_0_7"],
                "temperature_0_7": gate_slice,
                "temperature_0_descriptive": t0_descriptive,
                "other_temperature_observation_count": len(t_other_obs),
            }
        )

    # Keep descriptive-only (T=0.0 only) configurations out of the gating promotion aggregate
    gating_configs = [c for c in config_results if c["has_target_temperature_evidence"]]
    descriptive_only_configs = [c for c in config_results if not c["has_target_temperature_evidence"]]

    any_inconclusive = any(c["status"] == "inconclusive" for c in gating_configs)
    all_passed = bool(gating_configs) and all(c["metric_passed"] for c in gating_configs)
    all_promoted = bool(gating_configs) and all(c["stability_high"] for c in gating_configs)
    if not gating_configs or any_inconclusive:
        overall_status = "inconclusive"
    elif all_passed:
        overall_status = "pass"
    else:
        overall_status = "fail"

    return {
        "schema_version": "1.0",
        "endpoint": "4A.3_sampling_stability",
        "status": overall_status,
        "overall_metric_passed": all_passed,
        "all_configurations_stability_high": all_promoted,
        "n_frozen_configurations": len(gating_configs),
        "n_descriptive_only_configurations": len(descriptive_only_configs),
        "configurations": gating_configs,
        "descriptive_only_configurations": descriptive_only_configs,
    }


def _resolve_control_cell_id(
    manifest: RunManifest,
    rec: ScreenResultRecord,
    spec: PerturbationSpec | None,
    pack_cells: dict[int, Any] | None,
) -> str:
    full_ctrl_sha = rec.control_sha256 or (
        pack_cells[rec.cell_idx].compute_digest()
        if (pack_cells is not None and rec.cell_idx in pack_cells)
        else (manifest.control_pack_sha256 or "noctrl")
    )
    if pack_cells is not None and rec.cell_idx in pack_cells:
        cc = pack_cells[rec.cell_idx]
        if getattr(cc, "cell_id", None):
            return f"{cc.cell_id}@{full_ctrl_sha}"
    if spec is not None and (spec.metadata or {}).get("cell_id"):
        return f"{spec.metadata['cell_id']}@{full_ctrl_sha}"
    return f"{manifest.dataset}:cell_{rec.cell_idx}@{full_ctrl_sha}"


def _compute_execution_policy_key(
    manifest: RunManifest,
    spec: PerturbationSpec,
    rec: ScreenResultRecord,
) -> str:
    eff_gen = manifest.effective_generation_for(spec)
    policy = {
        "dataset": manifest.dataset,
        "max_new_tokens": rec.effective_max_tokens or eff_gen.max_new_tokens,
        "top_p": rec.effective_top_p if rec.effective_top_p is not None else eff_gen.top_p,
        "top_k": (
            rec.effective_top_k
            if rec.effective_top_k is not None
            else (eff_gen.top_k if manifest.send_top_k else None)
        ),
        "prompt_sort_mode": manifest.effective_prompt_sort_mode(),
        "parse_mode": rec.parse_mode or manifest.effective_parse_mode(),
        "collision_policy": rec.collision_policy or manifest.effective_collision_policy(),
        "crispr_direction_mode": manifest.effective_crispr_direction_mode(),
        "decoder_sha256": rec.decoder_sha256 or "",
        "mean_delta_sha256": rec.mean_delta_sha256 or "",
    }
    return hashlib.sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]


def evaluate_run_sampling_stability(
    run_dirs: list[str | Path] | str | Path,
    *,
    required_k: int = DEFAULT_STABILITY_K,
    min_valid_conditions: int = DEFAULT_MIN_VALID_CONDITIONS,
    target_temperature: float = DEFAULT_TARGET_TEMPERATURE,
    n_bootstrap: int = DEFAULT_STABILITY_BOOTSTRAP_N,
    bootstrap_seed: int = DEFAULT_STABILITY_BOOTSTRAP_SEED,
    require_real_backend_for_promotion: bool = True,
    backend_override: str | None = None,
    checkpoint_sha256_override: str | None = None,
) -> dict[str, Any]:
    """Load validated vectors from one or more CellScreen runs and evaluate Endpoint 3 stability.

    For external OpenAI/vLLM runs whose server does not emit ``cellscreen_metrics``, callers
    may supply a verified ``backend_override`` (e.g. ``"vllm"``) and 64-hex
    ``checkpoint_sha256_override`` (never overriding an already-recorded conflicting value).
    """
    paths = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
    if not paths:
        raise ValueError("At least one run directory is required.")
    if checkpoint_sha256_override is not None and not _is_valid_sha256(checkpoint_sha256_override):
        raise ValueError(
            "checkpoint_sha256_override must be a valid 64-hex lowercase SHA-256 digest."
        )

    observations: list[StabilityObservation] = []
    for rdir in paths:
        store = RunStore(rdir)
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

        for iid, rec in sorted(latest.items()):
            if rec.status != "ok":
                continue
            spec = spec_by_id.get(iid)
            if spec is None:
                continue
            eff_gen = manifest.effective_generation_for(spec)
            temp_val = (
                rec.effective_temperature
                if rec.effective_temperature is not None
                else eff_gen.temperature
            )
            seed_val = rec.effective_seed if rec.effective_seed is not None else eff_gen.seed
            if seed_val is None:
                if abs(float(temp_val)) <= 1e-9:
                    # Descriptive T=0.0 observation without explicit seed: skip without failing T=0.7
                    continue
                raise ValueError(
                    f"Run '{store.run_dir}' item '{iid}' at T={temp_val} has no recorded seed; "
                    "sampling stability requires explicit integer seeds."
                )
            val, arrays = store.load_and_validate_record_vectors(rec, require_sha256=require_sha)
            if not val.is_valid or arrays is None:
                raise ValueError(f"Invalid vector for '{iid}' in '{store.run_dir}': {val.error}")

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

            # Resolve verified backend / checkpoint without allowing override of conflicting recorded values
            eff_backend = rec.server_backend
            if eff_backend is None and backend_override is not None:
                eff_backend = backend_override
            elif eff_backend is not None and backend_override is not None and eff_backend != backend_override:
                raise ValueError(
                    f"Run '{store.run_dir}' item '{iid}' recorded server_backend={eff_backend!r} "
                    f"contradicts backend_override={backend_override!r}."
                )

            eff_ckpt = rec.checkpoint_sha256
            if eff_ckpt is None and checkpoint_sha256_override is not None:
                eff_ckpt = checkpoint_sha256_override
            elif eff_ckpt is not None and checkpoint_sha256_override is not None and eff_ckpt != checkpoint_sha256_override:
                raise ValueError(
                    f"Run '{store.run_dir}' item '{iid}' recorded checkpoint_sha256={eff_ckpt!r} "
                    f"contradicts checkpoint_sha256_override={checkpoint_sha256_override!r}."
                )

            cond_key = compute_seedless_condition_key(
                manifest.dataset,
                spec,
                cell_idx=rec.cell_idx,
                control_digest=rec.control_sha256 or manifest.control_pack_sha256,
            )
            policy_key = _compute_execution_policy_key(manifest, spec, rec)
            p_minus_b = (
                arrays["predicted_expr"].astype(np.float64) - arrays["baseline"].astype(np.float64)
            )
            observations.append(
                StabilityObservation(
                    item_id=iid,
                    condition_key=cond_key,
                    seed=int(seed_val),
                    temperature=float(temp_val),
                    p_minus_b=p_minus_b,
                    measured_mask=measured_mask,
                    gene_order_sha256=gene_sha,
                    execution_policy_key=policy_key,
                    backend=eff_backend or "unknown",
                    checkpoint_sha256=eff_ckpt or "unknown",
                    control_cell_id=_resolve_control_cell_id(manifest, rec, spec, pack_cells),
                    server_model=rec.server_model,
                    execution_fingerprint=rec.execution_fingerprint,
                )
            )

    return evaluate_sampling_stability(
        observations,
        required_k=required_k,
        min_valid_conditions=min_valid_conditions,
        target_temperature=target_temperature,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        require_real_backend_for_promotion=require_real_backend_for_promotion,
    )

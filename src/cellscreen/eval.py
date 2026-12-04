"""Measured benchmark evaluator (`cellscreen eval`, Section 4A Endpoint 2, Gate 3).

Evaluates held-out CellGemma predictions against three baselines on declared,
deduplicated `compound x cell_line` biological units, separately per dataset:
1. `identity` (`p = c`, zero predicted delta)
2. `mean_shift` (`p = b`, dataset baseline mean shift)
3. `ridge_linear` (training-only Ridge regression fitted strictly on disjoint training units)

Implements the exact pre-registered Section 4A Endpoint 2 decision rules:
- Pinned signature: `HALLMARK_INTERFERON_ALPHA_RESPONSE` (97 genes, +1.0 weights).
- Full-precision unrounded numerical comparisons; strict finiteness checks on all inputs/metrics.
- 1,000-draw two-sided 95% percentile bootstrap (`np.random.default_rng(42)`).
- Undefined-Spearman bootstrap rule: >5% invalid draws marks comparison inconclusive/fail.
- Exact full-sample equality (`ptp == 0.0`) for `N/A (all-equal)` + signature RMSE >= 5% fallback.
- Constant measured or CellGemma full-sample signature marks dataset `inconclusive` / fail.
- Disjoint non-empty training set required (zero compound overlap even across cell lines).
- Promotion (`overall_passed`) requires independent PASS on BOTH `tahoe` and `sciplex` cohorts
  with zero missing/invalid predictions and verified truth gene identity + measured masks.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import (
    DEFAULT_TARGET_SIGNATURE,
    MSIGDB_RELEASE,
    LinearSignature,
    decode_gene_array,
    score_linear_signature,
)
from cellscreen.store import RunStore, compute_gene_order_sha256

BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 42
MAX_INVALID_BOOTSTRAP_FRAC = 0.05
DEFAULT_ENDPOINT2_DATASETS: tuple[str, ...] = ("tahoe", "sciplex")
SCIPLEX_REQUIRED_CELL_LINES_EVAL: tuple[str, ...] = ("A549", "K562", "MCF7")
SCIPLEX_MIN_COMPOUNDS_EVAL: int = 30


@dataclass
class HeldOutUnit:
    """One held-out biological evaluation unit (`compound x cell_line`) with measured & predicted vectors."""

    unit_id: str
    dataset: str
    compound_id: str
    cell_line: str
    genes: list[str]
    ctrl_expr: np.ndarray
    baseline: np.ndarray
    predicted_expr: np.ndarray
    measured_expr: np.ndarray
    measured_mask: np.ndarray | None = None
    features: np.ndarray | None = None


@dataclass
class TrainingUnit:
    """One training-only unit used exclusively to fit the Ridge linear baseline (zero test leakage)."""

    unit_id: str
    ctrl_expr: np.ndarray
    measured_expr: np.ndarray
    dataset: str | None = None
    compound_id: str | None = None
    genes: list[str] | None = None
    gene_order_sha256: str | None = None
    features: np.ndarray | None = None


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks (handling ties identically to scipy.stats.rankdata)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def pearson_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    """Finite Pearson correlation returning None if either vector is constant, nonfinite, or len < 2."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or x.size != y.size:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    # Test exact constancy BEFORE subtracting mean so float rounding residuals
    # (e.g. np.full(18947, 0.1) - mean) never yield spurious correlation 1.0!
    if float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return None
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx == 0.0 or ny == 0.0:
        return None
    val = float(np.dot(xc, yc) / (nx * ny))
    return val if math.isfinite(val) else None


def spearman_average_rank(a: np.ndarray, b: np.ndarray) -> float | None:
    """Exact average-rank Spearman rho; returns None when either vector is constant or nonfinite."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.size < 2 or x.size != y.size:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    if float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return None
    return pearson_safe(average_ranks(x), average_ranks(y))


def is_all_equal(values: np.ndarray) -> bool:
    """Exact full-sample equality check (`ptp == 0.0`, no tolerance masking non-constant vectors)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return True
    if not np.all(np.isfinite(arr)):
        return False
    return bool(float(np.ptp(arr)) == 0.0)


def bootstrap_percentile_ci(
    diffs: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Two-sided 95% percentile bootstrap CI over per-unit paired differences (full precision)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {"point": None, "ci_low": None, "ci_high": None, "invalid_frac": 1.0, "inconclusive": True}
    point = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_draws, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "invalid_frac": 0.0,
        "inconclusive": False,
    }


def bootstrap_relative_improvement_ci(
    baseline_errors: np.ndarray,
    model_errors: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap relative error reduction `(mean(base) - mean(model)) / mean(base)` (full precision)."""
    b = np.asarray(baseline_errors, dtype=np.float64)
    m = np.asarray(model_errors, dtype=np.float64)
    if (
        b.size == 0
        or b.size != m.size
        or not (np.all(np.isfinite(b)) and np.all(np.isfinite(m)))
    ):
        return {"point": None, "ci_low": None, "ci_high": None, "invalid_frac": 1.0, "inconclusive": True}
    b_mean = float(np.mean(b))
    m_mean = float(np.mean(m))
    if not (math.isfinite(b_mean) and math.isfinite(m_mean)) or b_mean <= 0.0:
        return {"point": None, "ci_low": None, "ci_high": None, "invalid_frac": 1.0, "inconclusive": True}
    point = (b_mean - m_mean) / b_mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, b.size, size=(n_draws, b.size))
    b_boot = np.mean(b[idx], axis=1)
    m_boot = np.mean(m[idx], axis=1)
    valid = (b_boot > 0.0) & np.isfinite(b_boot) & np.isfinite(m_boot)
    invalid_frac = float(np.mean(~valid))
    if invalid_frac > MAX_INVALID_BOOTSTRAP_FRAC or not np.any(valid):
        return {
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "invalid_frac": invalid_frac,
            "inconclusive": True,
        }
    rel_boot = (b_boot[valid] - m_boot[valid]) / b_boot[valid]
    ci_low, ci_high = np.percentile(rel_boot, [2.5, 97.5])
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "invalid_frac": invalid_frac,
        "inconclusive": False,
    }


def bootstrap_spearman_diff_ci(
    measured: np.ndarray,
    model_pred: np.ndarray,
    comp_pred: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of `Spearman(model, meas) - Spearman(comp, meas)` with >5% invalid rule."""
    y = np.asarray(measured, dtype=np.float64)
    m = np.asarray(model_pred, dtype=np.float64)
    c = np.asarray(comp_pred, dtype=np.float64)
    rho_m = spearman_average_rank(m, y)
    rho_c = spearman_average_rank(c, y)
    if rho_m is None or rho_c is None:
        return {
            "model_spearman": rho_m,
            "comparator_spearman": rho_c,
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "invalid_frac": 1.0,
            "inconclusive": True,
        }
    point = rho_m - rho_c
    rng = np.random.default_rng(seed)
    n = y.size
    valid_diffs: list[float] = []
    invalid_count = 0
    for _ in range(n_draws):
        idx = rng.integers(0, n, size=n)
        rm = spearman_average_rank(m[idx], y[idx])
        rc = spearman_average_rank(c[idx], y[idx])
        if rm is None or rc is None:
            invalid_count += 1
        else:
            valid_diffs.append(rm - rc)

    invalid_frac = invalid_count / n_draws
    if invalid_frac > MAX_INVALID_BOOTSTRAP_FRAC or not valid_diffs:
        return {
            "model_spearman": rho_m,
            "comparator_spearman": rho_c,
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "invalid_frac": invalid_frac,
            "inconclusive": True,
        }
    ci_low, ci_high = np.percentile(np.asarray(valid_diffs, dtype=np.float64), [2.5, 97.5])
    return {
        "model_spearman": rho_m,
        "comparator_spearman": rho_c,
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "invalid_frac": invalid_frac,
        "inconclusive": False,
    }


def _validate_train_test_disjoint(
    train_units: Sequence[TrainingUnit],
    test_units: Sequence[HeldOutUnit],
    *,
    expected_dataset: str,
    expected_genes_sha: str,
    expected_n_genes: int,
) -> list[str]:
    """Verify training units are non-empty, dataset-matched, finite, gene-verified, feature-aligned, and disjoint."""
    errors: list[str] = []
    if not train_units:
        return ["Training-only ridge_linear baseline requires non-empty train_units (cannot fall back to identity)."]

    exp_ds = expected_dataset.strip().lower()
    test_compounds = {u.compound_id.strip().lower() for u in test_units if u.compound_id.strip()}
    test_unit_ids = {u.unit_id.strip() for u in test_units if u.unit_id.strip()}
    overlapping_compounds: set[str] = set()
    overlapping_ids: set[str] = set()

    expected_feat_dim: int | None = None
    has_any_feat = any(tu.features is not None for tu in train_units) or any(
        u.features is not None for u in test_units
    )
    if has_any_feat:
        for u in test_units:
            if u.features is None:
                errors.append(f"Held-out unit '{u.unit_id}' missing features while other units provide features.")
                return errors
            f_arr = np.asarray(u.features, dtype=np.float64)
            if f_arr.ndim != 1 or f_arr.size == 0 or not np.all(np.isfinite(f_arr)):
                errors.append(f"Held-out unit '{u.unit_id}' has invalid or non-finite feature vector.")
                return errors
            if expected_feat_dim is None:
                expected_feat_dim = int(f_arr.size)
            elif int(f_arr.size) != expected_feat_dim:
                errors.append(
                    f"Held-out unit '{u.unit_id}' feature width ({f_arr.size}) != expected ({expected_feat_dim})."
                )
                return errors

    for tu in train_units:
        if not isinstance(tu.unit_id, str) or not tu.unit_id.strip():
            errors.append(f"Training unit must declare a non-empty string 'unit_id' (got {tu.unit_id!r}).")
            break
        uid = tu.unit_id.strip()
        if uid in test_unit_ids:
            overlapping_ids.add(uid)
        if not isinstance(tu.dataset, str) or not tu.dataset.strip() or tu.dataset.strip().lower() != exp_ds:
            errors.append(
                f"Training unit '{uid}' declares dataset {tu.dataset!r} != expected '{exp_ds}'."
            )
            break
        if not isinstance(tu.compound_id, str) or not tu.compound_id.strip():
            errors.append(
                f"Training unit '{uid}' must declare a non-empty string 'compound_id' to verify train/test disjointness "
                f"(got {tu.compound_id!r})."
            )
            break
        comp_clean = tu.compound_id.strip()
        if comp_clean.lower() in test_compounds:
            overlapping_compounds.add(comp_clean)

        c_arr = np.asarray(tu.ctrl_expr, dtype=np.float64)
        y_arr = np.asarray(tu.measured_expr, dtype=np.float64)
        if c_arr.shape != (expected_n_genes,) or y_arr.shape != (expected_n_genes,):
            errors.append(
                f"Training unit '{uid}' vector shape disagrees with held-out gene count ({expected_n_genes})."
            )
            break
        if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(y_arr))):
            errors.append(f"Training unit '{uid}' contains non-finite values.")
            break

        if tu.genes is not None:
            g_up = [str(g).strip().upper() for g in tu.genes]
            if len(set(g_up)) != len(g_up):
                errors.append(f"Training unit '{uid}' contains duplicate gene symbols.")
                break
            if compute_gene_order_sha256(tu.genes) != expected_genes_sha:
                errors.append(f"Training unit '{uid}' gene order disagrees with held-out units.")
                break
        elif tu.gene_order_sha256 is not None:
            if str(tu.gene_order_sha256) != expected_genes_sha:
                errors.append(
                    f"Training unit '{uid}' gene_order_sha256 disagrees with held-out units."
                )
                break
        else:
            errors.append(
                f"Training unit '{uid}' must supply either 'genes' or 'gene_order_sha256' to verify alignment."
            )
            break

        if has_any_feat:
            if tu.features is None:
                errors.append(f"Training unit '{uid}' missing features while other units provide features.")
                break
            tf = np.asarray(tu.features, dtype=np.float64)
            if tf.ndim != 1 or tf.size != expected_feat_dim or not np.all(np.isfinite(tf)):
                errors.append(
                    f"Training unit '{uid}' has invalid, non-finite, or width-mismatched features."
                )
                break

    if overlapping_ids:
        errors.append(
            f"Train/test unit_id leakage detected: held-out unit_id(s) appear in training data: "
            f"{sorted(overlapping_ids)[:10]}."
        )
    if overlapping_compounds:
        errors.append(
            f"Train/test compound leakage detected: held-out compound(s) appear in training data: "
            f"{sorted(overlapping_compounds)[:10]}."
        )
    return errors


def fit_predict_ridge_baseline(
    train_units: Sequence[TrainingUnit],
    test_units: Sequence[HeldOutUnit],
    *,
    alpha: float = 10.0,
) -> list[np.ndarray]:
    """Fit a training-only Ridge regression baseline predicting expression delta `y - c` with zero test leakage.

    Raises `ValueError` if `train_units` is empty (never silently substitutes identity).
    """
    if not test_units:
        return []
    if not train_units:
        raise ValueError(
            "fit_predict_ridge_baseline requires non-empty training units; refusing to substitute identity."
        )

    def _design_row(ctrl: np.ndarray, feats: np.ndarray | None) -> np.ndarray:
        if feats is not None:
            f = np.asarray(feats, dtype=np.float64).reshape(-1)
            return np.concatenate([np.array([1.0], dtype=np.float64), f])
        c = np.asarray(ctrl, dtype=np.float64)
        return np.array([1.0, float(np.mean(c)), float(np.std(c))], dtype=np.float64)

    x_train = np.vstack([_design_row(u.ctrl_expr, u.features) for u in train_units])
    y_train = np.vstack(
        [(u.measured_expr.astype(np.float64) - u.ctrl_expr.astype(np.float64)) for u in train_units]
    )

    p = x_train.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(alpha)
    reg[0, 0] = 0.0  # Do not penalize intercept
    weights = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y_train)

    preds: list[np.ndarray] = []
    for u in test_units:
        x_t = _design_row(u.ctrl_expr, u.features)
        pred_delta = x_t @ weights
        preds.append(np.maximum(0.0, u.ctrl_expr.astype(np.float64) + pred_delta))
    return preds


def _unit_metrics(
    pred: np.ndarray,
    meas: np.ndarray,
    ctrl: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[float, float, float | None]:
    if mask is not None:
        m = np.asarray(mask, dtype=np.bool_)
        p = pred[m]
        y = meas[m]
        c = ctrl[m]
    else:
        p, y, c = pred, meas, ctrl
    if p.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(y)) and np.all(np.isfinite(c))):
        return float("nan"), float("nan"), None
    diff = p - y
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    r_delta = pearson_safe(p - c, y - c)
    return rmse, mae, r_delta


def _unit_signature_score(
    genes: list[str],
    pred_delta: np.ndarray,
    mask: np.ndarray | None,
    signature: LinearSignature,
) -> float | None:
    if mask is not None:
        m = np.asarray(mask, dtype=np.bool_)
        eff_genes = [g for g, keep in zip(genes, m, strict=True) if bool(keep)]
        eff_delta = pred_delta[m]
    else:
        eff_genes = genes
        eff_delta = pred_delta
    if eff_delta.size == 0 or not np.all(np.isfinite(eff_delta)):
        return None
    res = score_linear_signature(
        eff_genes,
        eff_delta,
        np.zeros_like(eff_delta),
        signature,
    )
    score = res["score_total"]
    return float(score) if (score is not None and math.isfinite(float(score))) else None


@dataclass
class DatasetEvalReport:
    """Section 4A Endpoint 2 evaluation outcome for one dataset."""

    dataset: str
    n_units: int
    signature_name: str
    passed: bool
    status: str  # "pass" | "fail" | "inconclusive"
    ridge_provenance: str = "fitted_disjoint"  # "fitted_disjoint" | "external_unverified"
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    comparisons: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_heldout_dataset(
    dataset: str,
    units: Sequence[HeldOutUnit],
    *,
    train_units: Sequence[TrainingUnit] = (),
    ridge_predictions: Sequence[np.ndarray] | None = None,
    signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    ridge_alpha: float = 10.0,
    n_bootstrap: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> DatasetEvalReport:
    """Run Section 4A Endpoint 2 evaluation on one dataset's held-out `compound x cell_line` units."""
    if len(units) < 2:
        return DatasetEvalReport(
            dataset=dataset,
            n_units=len(units),
            signature_name=signature.name,
            passed=False,
            status="inconclusive",
            reasons=["At least 2 held-out compound x cell_line units are required for Endpoint 2."],
        )

    # Reject duplicate biological units (compound x cell_line) before bootstrapping!
    seen_bio_units: set[tuple[str, str]] = set()
    dup_bio_units: list[str] = []
    expected_genes_sha = compute_gene_order_sha256(units[0].genes)
    expected_n_genes = len(units[0].genes)
    for u in units:
        if u.dataset.strip().lower() != dataset.strip().lower():
            return DatasetEvalReport(
                dataset=dataset,
                n_units=len(units),
                signature_name=signature.name,
                passed=False,
                status="fail",
                reasons=[f"Unit '{u.unit_id}' declares dataset '{u.dataset}' != '{dataset}'."],
            )
        if compute_gene_order_sha256(u.genes) != expected_genes_sha:
            return DatasetEvalReport(
                dataset=dataset,
                n_units=len(units),
                signature_name=signature.name,
                passed=False,
                status="fail",
                reasons=[f"Unit '{u.unit_id}' has mismatched gene order."],
            )
        bio_key = (u.compound_id.strip().lower(), u.cell_line.strip().lower())
        if bio_key in seen_bio_units:
            dup_bio_units.append(f"{u.compound_id}@{u.cell_line}")
        seen_bio_units.add(bio_key)
    if dup_bio_units:
        return DatasetEvalReport(
            dataset=dataset,
            n_units=len(units),
            signature_name=signature.name,
            passed=False,
            status="fail",
            reasons=[
                (
                    "Duplicate compound x cell_line biological units detected (cannot inflate bootstrap units): "
                    f"{sorted(set(dup_bio_units))[:10]}."
                )
            ],
        )

    # Validate strict finiteness of ALL held-out input vectors before scoring
    for u in units:
        for arr_name, arr in (
            ("ctrl_expr", u.ctrl_expr),
            ("baseline", u.baseline),
            ("predicted_expr", u.predicted_expr),
            ("measured_expr", u.measured_expr),
        ):
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (expected_n_genes,) or not np.all(np.isfinite(a)):
                return DatasetEvalReport(
                    dataset=dataset,
                    n_units=len(units),
                    signature_name=signature.name,
                    passed=False,
                    status="fail",
                    reasons=[f"Unit '{u.unit_id}' has non-finite or shape-mismatched '{arr_name}'."],
                )

    # ALWAYS validate disjoint training units (never let external ridge_predictions skip training checks!)
    tr_errors = _validate_train_test_disjoint(
        train_units,
        units,
        expected_dataset=dataset,
        expected_genes_sha=expected_genes_sha,
        expected_n_genes=expected_n_genes,
    )
    if tr_errors:
        return DatasetEvalReport(
            dataset=dataset,
            n_units=len(units),
            signature_name=signature.name,
            passed=False,
            status="fail",
            ridge_provenance="external_unverified" if ridge_predictions is not None else "fitted_disjoint",
            reasons=tr_errors,
        )

    ridge_provenance = "fitted_disjoint"
    if ridge_predictions is not None:
        ridge_provenance = "external_unverified"
        ridge_preds = [np.asarray(p, dtype=np.float64) for p in ridge_predictions]
        if len(ridge_preds) != len(units):
            raise ValueError("ridge_predictions length must match units length")
        for u, rp in zip(units, ridge_preds, strict=True):
            if rp.shape != (expected_n_genes,) or not np.all(np.isfinite(rp)):
                return DatasetEvalReport(
                    dataset=dataset,
                    n_units=len(units),
                    signature_name=signature.name,
                    passed=False,
                    status="fail",
                    ridge_provenance=ridge_provenance,
                    reasons=[f"Non-finite or shape-mismatched ridge prediction for unit '{u.unit_id}'."],
                )
    else:
        ridge_preds = fit_predict_ridge_baseline(train_units, units, alpha=ridge_alpha)

    method_names = ("cellgemma", "identity", "mean_shift", "ridge_linear")
    rmse_by: dict[str, list[float]] = {k: [] for k in method_names}
    mae_by: dict[str, list[float]] = {k: [] for k in method_names}
    pdelta_by: dict[str, list[float | None]] = {k: [] for k in method_names}
    sig_by: dict[str, list[float]] = {k: [] for k in (*method_names, "measured")}

    for u, r_pred in zip(units, ridge_preds, strict=True):
        c = u.ctrl_expr.astype(np.float64)
        b = u.baseline.astype(np.float64)
        p = u.predicted_expr.astype(np.float64)
        y = u.measured_expr.astype(np.float64)

        preds_map = {
            "cellgemma": p,
            "identity": c,
            "mean_shift": b,
            "ridge_linear": r_pred,
        }
        s_meas = _unit_signature_score(u.genes, y - c, u.measured_mask, signature)
        if s_meas is None:
            return DatasetEvalReport(
                dataset=dataset,
                n_units=len(units),
                signature_name=signature.name,
                passed=False,
                status="inconclusive",
                reasons=[f"Zero or non-finite signature coverage for {signature.name} on unit '{u.unit_id}'."],
            )
        sig_by["measured"].append(s_meas)

        for mname, mpred in preds_map.items():
            rmse, mae, pdelta = _unit_metrics(mpred, y, c, u.measured_mask)
            if not (math.isfinite(rmse) and math.isfinite(mae)):
                return DatasetEvalReport(
                    dataset=dataset,
                    n_units=len(units),
                    signature_name=signature.name,
                    passed=False,
                    status="fail",
                    reasons=[f"Non-finite gene RMSE/MAE for '{mname}' on unit '{u.unit_id}'."],
                )
            rmse_by[mname].append(rmse)
            mae_by[mname].append(mae)
            pdelta_by[mname].append(pdelta)
            s_m = _unit_signature_score(u.genes, mpred - c, u.measured_mask, signature)
            if s_m is None:
                return DatasetEvalReport(
                    dataset=dataset,
                    n_units=len(units),
                    signature_name=signature.name,
                    passed=False,
                    status="inconclusive",
                    reasons=[f"Zero or non-finite signature coverage for '{mname}' on unit '{u.unit_id}'."],
                )
            sig_by[mname].append(s_m)

    sig_meas = np.asarray(sig_by["measured"], dtype=np.float64)
    sig_cg = np.asarray(sig_by["cellgemma"], dtype=np.float64)

    reasons: list[str] = []
    inconclusive = False

    if is_all_equal(sig_meas):
        reasons.append("Measured full-sample signature is constant across held-out units (Spearman undefined).")
        inconclusive = True
    if is_all_equal(sig_cg):
        reasons.append("CellGemma full-sample signature is constant across held-out units (Spearman undefined).")
        inconclusive = True

    cg_rmse = np.asarray(rmse_by["cellgemma"], dtype=np.float64)
    cg_mae = np.asarray(mae_by["cellgemma"], dtype=np.float64)
    id_rmse = np.asarray(rmse_by["identity"], dtype=np.float64)
    id_mae = np.asarray(mae_by["identity"], dtype=np.float64)

    # Full-precision unrounded threshold checks (>= 0.05 and ci_low > 0.0)
    id_rmse_ci = bootstrap_relative_improvement_ci(id_rmse, cg_rmse, n_draws=n_bootstrap, seed=seed)
    id_mae_ci = bootstrap_relative_improvement_ci(id_mae, cg_mae, n_draws=n_bootstrap, seed=seed)
    if (
        id_rmse_ci["inconclusive"]
        or id_rmse_ci["point"] is None
        or id_rmse_ci["point"] < 0.05
        or id_rmse_ci["ci_low"] is None
        or id_rmse_ci["ci_low"] <= 0.0
    ):
        reasons.append(
            f"Did not beat identity on mean per-unit gene RMSE by >=5% (rel={id_rmse_ci['point']}, CI_low={id_rmse_ci['ci_low']})."
        )
    if (
        id_mae_ci["inconclusive"]
        or id_mae_ci["point"] is None
        or id_mae_ci["point"] < 0.05
        or id_mae_ci["ci_low"] is None
        or id_mae_ci["ci_low"] <= 0.0
    ):
        reasons.append(
            f"Did not beat identity on mean per-unit gene MAE by >=5% (rel={id_mae_ci['point']}, CI_low={id_mae_ci['ci_low']})."
        )

    comparisons: dict[str, Any] = {
        "vs_identity": {
            "gene_rmse_rel_improvement": id_rmse_ci,
            "gene_mae_rel_improvement": id_mae_ci,
            "pearson_delta": "N/A (identity delta is zero)",
        }
    }

    cg_sig_sq = (sig_cg - sig_meas) ** 2
    for comp in ("identity", "mean_shift", "ridge_linear"):
        sig_c = np.asarray(sig_by[comp], dtype=np.float64)
        comp_all_eq = is_all_equal(sig_c)
        comp_entry = comparisons.setdefault(f"vs_{comp}", {})

        if comp_all_eq:
            comp_sig_sq = (sig_c - sig_meas) ** 2
            rng = np.random.default_rng(seed)
            n_u = sig_meas.size
            base_srmse = float(np.sqrt(np.mean(comp_sig_sq)))
            cg_srmse = float(np.sqrt(np.mean(cg_sig_sq)))
            if base_srmse > 0.0:
                rel_pt = (base_srmse - cg_srmse) / base_srmse
                idx = rng.integers(0, n_u, size=(n_bootstrap, n_u))
                b_boot = np.sqrt(np.mean(comp_sig_sq[idx], axis=1))
                m_boot = np.sqrt(np.mean(cg_sig_sq[idx], axis=1))
                valid = (b_boot > 0.0) & np.isfinite(b_boot) & np.isfinite(m_boot)
                inv_f = float(np.mean(~valid))
                if inv_f <= MAX_INVALID_BOOTSTRAP_FRAC and np.any(valid):
                    rel_boot = (b_boot[valid] - m_boot[valid]) / b_boot[valid]
                    lo, hi = np.percentile(rel_boot, [2.5, 97.5])
                    sig_rmse_ci = {
                        "point": rel_pt,
                        "ci_low": float(lo),
                        "ci_high": float(hi),
                        "invalid_frac": inv_f,
                        "inconclusive": False,
                    }
                else:
                    sig_rmse_ci = {
                        "point": rel_pt,
                        "ci_low": None,
                        "ci_high": None,
                        "invalid_frac": inv_f,
                        "inconclusive": True,
                    }
            else:
                sig_rmse_ci = {"point": None, "ci_low": None, "ci_high": None, "invalid_frac": 1.0, "inconclusive": True}

            comp_entry["signature_spearman"] = "N/A (all-equal)"
            comp_entry["signature_rmse_rel_improvement"] = sig_rmse_ci
            if (
                sig_rmse_ci["inconclusive"]
                or sig_rmse_ci["point"] is None
                or sig_rmse_ci["point"] < 0.05
                or sig_rmse_ci["ci_low"] is None
                or sig_rmse_ci["ci_low"] <= 0.0
            ):
                reasons.append(
                    f"Did not beat all-equal comparator '{comp}' on signature RMSE by >=5% "
                    f"(rel={sig_rmse_ci['point']}, CI_low={sig_rmse_ci['ci_low']})."
                )

        if comp in ("mean_shift", "ridge_linear"):
            cg_pd = pdelta_by["cellgemma"]
            cp_pd = pdelta_by[comp]
            if any(v is None for v in cg_pd) or any(v is None for v in cp_pd):
                pd_ci = {"point": None, "ci_low": None, "ci_high": None, "invalid_frac": 1.0, "inconclusive": True}
            else:
                diffs = np.asarray(cg_pd, dtype=np.float64) - np.asarray(cp_pd, dtype=np.float64)
                pd_ci = bootstrap_percentile_ci(diffs, n_draws=n_bootstrap, seed=seed)
            comp_entry["pearson_delta_diff"] = pd_ci

            if not comp_all_eq:
                sp_ci = bootstrap_spearman_diff_ci(
                    sig_meas, sig_cg, sig_c, n_draws=n_bootstrap, seed=seed
                )
                comp_entry["signature_spearman_diff"] = sp_ci
                if (
                    pd_ci["inconclusive"]
                    or pd_ci["point"] is None
                    or pd_ci["point"] < 0.02
                    or pd_ci["ci_low"] is None
                    or pd_ci["ci_low"] <= 0.0
                ):
                    reasons.append(
                        f"Did not beat '{comp}' on mean Pearson-delta by >=+0.02 "
                        f"(diff={pd_ci['point']}, CI_low={pd_ci['ci_low']})."
                    )
                if sp_ci["inconclusive"]:
                    inconclusive = True
                    reasons.append(
                        f"Spearman bootstrap vs '{comp}' exceeded 5% invalid draws "
                        f"(invalid_frac={sp_ci['invalid_frac']})."
                    )
                elif (
                    sp_ci["point"] is None
                    or sp_ci["point"] < 0.02
                    or sp_ci["ci_low"] is None
                    or sp_ci["ci_low"] <= 0.0
                ):
                    reasons.append(
                        f"Did not beat '{comp}' on average-rank Spearman rho by >=+0.02 "
                        f"(diff={sp_ci['point']}, CI_low={sp_ci['ci_low']})."
                    )

    summary_metrics: dict[str, Any] = {}
    for mname in method_names:
        valid_pd = [v for v in pdelta_by[mname] if v is not None]
        s_vec = np.asarray(sig_by[mname], dtype=np.float64)
        summary_metrics[mname] = {
            "mean_gene_rmse": float(np.mean(rmse_by[mname])),
            "mean_gene_mae": float(np.mean(mae_by[mname])),
            "mean_pearson_delta": (
                float(np.mean(valid_pd)) if len(valid_pd) == len(units) else None
            ),
            "signature_spearman": (
                "N/A (all-equal)"
                if is_all_equal(s_vec)
                else spearman_average_rank(s_vec, sig_meas)
            ),
            "signature_rmse": float(np.sqrt(np.mean((s_vec - sig_meas) ** 2))),
        }

    passed = len(reasons) == 0
    status = "pass" if passed else ("inconclusive" if inconclusive else "fail")
    return DatasetEvalReport(
        dataset=dataset,
        n_units=len(units),
        signature_name=signature.name,
        passed=passed,
        status=status,
        ridge_provenance=ridge_provenance,
        reasons=reasons,
        metrics=summary_metrics,
        comparisons=comparisons,
    )


def _validate_strict_bool_mask(raw_mask: Any, expected_len: int, label: str) -> np.ndarray:
    if not isinstance(raw_mask, (list, tuple, np.ndarray)):
        raise TypeError(f"{label} must be a sequence of booleans.")
    items = raw_mask.tolist() if isinstance(raw_mask, np.ndarray) else list(raw_mask)
    if len(items) != expected_len:
        raise ValueError(f"{label} length ({len(items)}) != expected ({expected_len}).")
    if not all(isinstance(v, (bool, np.bool_)) for v in items):
        raise ValueError(f"{label} entries must be strict booleans (not strings or ints).")
    return np.asarray(items, dtype=np.bool_)


def _align_truth_vector_and_mask(
    truth_entry: dict[str, Any],
    *,
    npz_genes: list[str],
    npz_genes_sha: str,
    control_mask: np.ndarray | None,
    item_id: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Verify truth gene identity (by explicit gene list alignment or gene_order_sha256) and intersect masks."""
    raw_meas_in = truth_entry["measured_expr"]
    raw_meas = np.asarray(raw_meas_in, dtype=np.float64)
    if raw_meas.ndim != 1:
        raise ValueError(f"Truth measured_expr for '{item_id}' must be 1D, got shape {raw_meas.shape}.")
    if not np.all(np.isfinite(raw_meas)):
        raise ValueError(f"Truth measured_expr for '{item_id}' contains non-finite values.")
    truth_genes = truth_entry.get("genes")
    truth_sha = truth_entry.get("gene_order_sha256")
    truth_mask_raw = truth_entry.get("measured_mask")

    if truth_genes is not None:
        t_genes_up = [str(g).strip().upper() for g in truth_genes]
        if len(t_genes_up) != len(raw_meas):
            raise ValueError(
                f"Truth genes length ({len(t_genes_up)}) != measured_expr length ({len(raw_meas)}) for '{item_id}'."
            )
        if len(set(t_genes_up)) != len(t_genes_up):
            raise ValueError(f"Duplicate gene symbols in truth genes for '{item_id}'.")
        raw_t_mask = (
            _validate_strict_bool_mask(truth_mask_raw, len(raw_meas), f"Truth measured_mask for '{item_id}'")
            if truth_mask_raw is not None
            else None
        )
        t_map = {g: i for i, g in enumerate(t_genes_up)}
        aligned_meas = np.zeros(len(npz_genes), dtype=np.float64)
        aligned_truth_mask = np.zeros(len(npz_genes), dtype=np.bool_)
        for idx, g in enumerate(npz_genes):
            pos = t_map.get(g.upper())
            if pos is not None:
                aligned_meas[idx] = raw_meas[pos]
                aligned_truth_mask[idx] = bool(raw_t_mask[pos]) if raw_t_mask is not None else True
        eff_mask = (
            (aligned_truth_mask & control_mask)
            if control_mask is not None
            else aligned_truth_mask
        )
        return aligned_meas, eff_mask

    if truth_sha is None:
        raise ValueError(
            f"Truth entry for '{item_id}' must supply either 'genes' or 'gene_order_sha256' "
            "to verify gene identity (refusing unverified positional scoring)."
        )
    if str(truth_sha) != npz_genes_sha:
        raise ValueError(
            f"Truth gene_order_sha256 ({truth_sha}) != NPZ gene_order_sha256 ({npz_genes_sha}) for '{item_id}'."
        )
    if len(raw_meas) != len(npz_genes):
        raise ValueError(
            f"Truth measured_expr length ({len(raw_meas)}) != NPZ gene count ({len(npz_genes)}) for '{item_id}'."
        )
    if truth_mask_raw is not None:
        t_mask = _validate_strict_bool_mask(
            truth_mask_raw, len(npz_genes), f"Truth measured_mask for '{item_id}'"
        )
        eff_mask = (t_mask & control_mask) if control_mask is not None else t_mask
    else:
        eff_mask = control_mask
    return raw_meas, eff_mask


def _is_canonical_endpoint2_signature(signature: LinearSignature) -> bool:
    if signature.name != DEFAULT_TARGET_SIGNATURE.name or signature.release != MSIGDB_RELEASE:
        return False
    return dict(signature.weights) == dict(DEFAULT_TARGET_SIGNATURE.weights)


def _is_mock_or_synthetic_identifier(value: str | None) -> bool:
    if not value:
        return True
    low = value.strip().lower()
    return (
        low == "mock"
        or low.startswith(("mock/", "mock-"))
        or "synthetic" in low
        or "cellgemma-mock" in low
    )


def load_training_units(train_file: str | Path | None) -> dict[str, list[TrainingUnit]]:
    """Read the training-only JSON format accepted by the evaluation CLI."""
    train_by_dataset: dict[str, list[TrainingUnit]] = {}
    if train_file is not None:
        tr_raw = json.loads(Path(train_file).expanduser().read_text(encoding="utf-8"))
        tr_items = tr_raw.get("units", tr_raw) if isinstance(tr_raw, dict) else tr_raw
        top_tr_genes = tr_raw.get("genes") if isinstance(tr_raw, dict) else None
        top_tr_sha = tr_raw.get("gene_order_sha256") if isinstance(tr_raw, dict) else None
        for tu in tr_items:
            raw_uid = tu.get("unit_id") if "unit_id" in tu and tu.get("unit_id") is not None else tu.get("item_id")
            if not isinstance(raw_uid, str) or not raw_uid.strip():
                raise ValueError(
                    f"Every training unit must declare a non-empty string 'unit_id' or 'item_id' (got {raw_uid!r})."
                )
            uid_str = raw_uid.strip()
            raw_ds = tu.get("dataset")
            if not isinstance(raw_ds, str) or not raw_ds.strip():
                raise ValueError(f"Training unit '{uid_str}' must declare a non-empty string 'dataset'.")
            ds_t = raw_ds.strip().lower()
            raw_comp = tu.get("compound_id")
            if not isinstance(raw_comp, str) or not raw_comp.strip():
                raise ValueError(
                    f"Training unit '{uid_str}' must declare a non-empty string 'compound_id' for leakage checks."
                )
            comp_t = raw_comp.strip()
            train_by_dataset.setdefault(ds_t, []).append(
                TrainingUnit(
                    unit_id=uid_str,
                    dataset=ds_t,
                    compound_id=comp_t,
                    ctrl_expr=np.asarray(tu["ctrl_expr"], dtype=np.float64),
                    measured_expr=np.asarray(tu["measured_expr"], dtype=np.float64),
                    genes=tu.get("genes") or top_tr_genes,
                    gene_order_sha256=tu.get("gene_order_sha256") or top_tr_sha,
                    features=(
                        np.asarray(tu["features"], dtype=np.float64)
                        if tu.get("features") is not None
                        else None
                    ),
                )
            )
    return train_by_dataset


def evaluate_run_against_truth(
    run_dirs: str | Path | Sequence[str | Path],
    truth_file: str | Path,
    *,
    train_file: str | Path | None = None,
    signature: LinearSignature = DEFAULT_TARGET_SIGNATURE,
    required_datasets: Sequence[str] | None = DEFAULT_ENDPOINT2_DATASETS,
    allow_single_dataset: bool = False,
    allow_mixed_provenance: bool = False,
    truth_provenance_verified: bool | None = None,
    n_bootstrap: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate one or more run directories against held-out measured truth JSON under Section 4A Endpoint 2.

    - Supports multiple run directories per dataset (never overwriting earlier runs), indexing
      by `(dataset, run_id, item_id)`, rejecting ambiguous item matches and repeated predictions.
    - Cross-checks truth `compound_id` and `cell_line` against manifest/record/controls-pack identity.
    - Verifies truth gene identity (`genes` or `gene_order_sha256`), raw finiteness, strict bool
      masks, and fails closed when a declared controls pack is missing the item's `cell_idx`.
    - `overall_passed` ALWAYS requires independent PASS on BOTH `tahoe` and `sciplex`.
    - `promotion_eligible` additionally requires canonical pinned Hallmark IFN-alpha signature,
      all 3 SciPlex lines (`A549`, `K562`, `MCF7`) with >= 30 unique compounds, verified measured
      truth provenance, prescribed bootstrap `(1000, seed=42)`, and real-weight (non-mock) runs.
    """
    dir_list = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
    truth_raw = json.loads(Path(truth_file).expanduser().read_text(encoding="utf-8"))
    truth_items = truth_raw.get("units", truth_raw) if isinstance(truth_raw, dict) else truth_raw
    top_truth_genes = truth_raw.get("genes") if isinstance(truth_raw, dict) else None
    top_truth_sha = truth_raw.get("gene_order_sha256") if isinstance(truth_raw, dict) else None
    truth_prov_obj = truth_raw.get("provenance") if isinstance(truth_raw, dict) else None
    eff_truth_prov_verified = (
        bool(truth_provenance_verified)
        if truth_provenance_verified is not None
        else bool(isinstance(truth_prov_obj, dict) and truth_prov_obj.get("provenance_verified") is True)
    )

    train_by_dataset = load_training_units(train_file)

    # Index ALL supplied runs per dataset (never overwrite earlier runs for the same dataset!)
    runs_by_ds: dict[str, list[tuple[RunStore, Any, dict[str, Any], dict[int, Any] | None]]] = {}
    run_ids: list[str] = []
    real_weight_issues: list[str] = []
    for rdir in dir_list:
        store = RunStore(rdir)
        manifest = store.load_manifest()
        run_ids.append(manifest.run_id)
        if _is_mock_or_synthetic_identifier(manifest.model_id) or _is_mock_or_synthetic_identifier(
            manifest.effective_asset_repo_id()
        ):
            real_weight_issues.append(
                f"Run '{manifest.run_id}' uses mock/synthetic weights or assets "
                f"(model_id='{manifest.model_id}', asset_repo_id='{manifest.asset_repo_id}')."
            )
        ds_key = manifest.dataset.strip().lower()
        latest = store.load_latest_results(
            require_valid_vectors=False,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        pack_cells = (
            store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
        )
        runs_by_ds.setdefault(ds_key, []).append((store, manifest, latest, pack_cells))

    units_by_dataset: dict[str, list[HeldOutUnit]] = {}
    missing_by_dataset: dict[str, list[str]] = {}
    errors_by_dataset: dict[str, list[str]] = {}
    used_predictions: set[tuple[str, str, str]] = set()
    pred_identity_issues: list[str] = []

    for tu in truth_items:
        item_id = str(tu["item_id"])
        ds_declared = str(tu.get("dataset") or "").strip().lower()
        if not ds_declared:
            if len(runs_by_ds) == 1:
                ds_declared = next(iter(runs_by_ds))
            else:
                raise ValueError(f"Truth item '{item_id}' must declare 'dataset' when evaluating multiple runs.")
        ds_runs = runs_by_ds.get(ds_declared)
        if not ds_runs:
            missing_by_dataset.setdefault(ds_declared, []).append(item_id)
            continue

        req_run_id = str(tu.get("run_id") or "").strip() or None
        matches = []
        for entry in ds_runs:
            _st, _man, _lat, _pc = entry
            if req_run_id is not None and _man.run_id != req_run_id:
                continue
            if item_id in _lat:
                matches.append(entry)

        if not matches:
            missing_by_dataset.setdefault(ds_declared, []).append(item_id)
            continue
        if len(matches) > 1:
            matched_rids = [m[1].run_id for m in matches]
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Ambiguous truth item '{item_id}' matches multiple runs in dataset '{ds_declared}': "
                f"{matched_rids}; specify truth 'run_id' explicitly."
            )
            continue

        store, manifest, latest, pack_cells = matches[0]
        pred_key = (ds_declared, manifest.run_id, item_id)
        if pred_key in used_predictions:
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Duplicate reuse of prediction ({ds_declared}, {manifest.run_id}, {item_id}) across multiple truth rows."
            )
            continue
        used_predictions.add(pred_key)

        spec_map = {s.item_id: s for s in manifest.perturbations}
        rec = latest.get(item_id)
        if rec is None or rec.status != "ok":
            missing_by_dataset.setdefault(ds_declared, []).append(item_id)
            continue
        val = store.validate_record_vector(rec, require_sha256=manifest.schema_version != "1.0")
        if not val.is_valid:
            missing_by_dataset.setdefault(ds_declared, []).append(item_id)
            continue
        # Real-weight promotion requires persisted rec.server_backend (NEVER spec/record metadata fallback!)
        # and non-blank non-mock rec.server_model!
        rec_backend = (rec.server_backend or "").strip().lower()
        rec_server_model = (rec.server_model or "").strip()
        if (
            not rec.execution_fingerprint
            or not rec_server_model
            or _is_mock_or_synthetic_identifier(rec_server_model)
            or rec_backend not in ("mlx", "vllm", "huggingface", "cuda")
        ):
            real_weight_issues.append(
                f"Item '{rec.item_id}' in run '{manifest.run_id}' lacks verified persisted non-mock backend/model evidence "
                f"(server_backend={rec.server_backend!r}, server_model={rec.server_model!r})."
            )

        # Fail closed when a manifest declares controls_pack_file and cell_idx is missing!
        ctrl_mask: np.ndarray | None = None
        ctrl_cell = None
        if manifest.controls_pack_file:
            if pack_cells is None or rec.cell_idx not in pack_cells:
                errors_by_dataset.setdefault(ds_declared, []).append(
                    f"cell_idx={rec.cell_idx} for item '{item_id}' missing from controls pack "
                    f"'{manifest.controls_pack_file}'."
                )
                continue
            ctrl_cell = pack_cells[rec.cell_idx]
            if ctrl_cell.measured_mask is not None:
                ctrl_mask = np.asarray(ctrl_cell.measured_mask, dtype=np.bool_)

        # Cross-check manifest spec compound_id against prediction record compound_id AND truth compound_id!
        spec = spec_map.get(item_id)
        spec_meta_comp = str((spec.metadata or {}).get("compound_id") or "").strip() or None if spec else None
        spec_drug_comp = str(spec.drug_name or "").strip() or None if spec else None
        rec_meta_comp = str((rec.metadata or {}).get("compound_id") or "").strip() or None
        # Detect post-hoc mutation of spec.metadata['compound_id'] vs what was saved with the prediction record!
        if spec_meta_comp and rec_meta_comp and spec_meta_comp.lower() != rec_meta_comp.lower():
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Manifest spec metadata compound_id '{spec_meta_comp}' disagrees with compound_id "
                f"saved on prediction record '{rec_meta_comp}' for '{item_id}'."
            )
            continue
        if spec_meta_comp and spec_drug_comp and spec_meta_comp.lower() != spec_drug_comp.lower():
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Manifest spec metadata compound_id '{spec_meta_comp}' disagrees with prompted "
                f"drug_name '{spec_drug_comp}' for '{item_id}'."
            )
            continue
        if rec_meta_comp and spec_drug_comp and rec_meta_comp.lower() != spec_drug_comp.lower():
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Prediction record compound_id '{rec_meta_comp}' disagrees with prompted "
                f"drug_name '{spec_drug_comp}' for '{item_id}'."
            )
            continue
        # Prefer immutable execution-time identity (rec_meta_comp or spec_drug_comp) over editable manifest metadata
        pred_comp = rec_meta_comp or spec_drug_comp or spec_meta_comp
        truth_comp = str(tu.get("compound_id") or "").strip() or None
        if not (rec_meta_comp or spec_drug_comp):
            pred_identity_issues.append(
                f"Prediction '{item_id}' in run '{manifest.run_id}' lacks execution-saved compound_id or prompted drug_name."
            )
        if truth_comp and pred_comp and truth_comp.lower() != pred_comp.lower():
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Truth compound_id '{truth_comp}' disagrees with prediction compound '{pred_comp}' for '{item_id}'."
            )
            continue
        # For raw items (no immutable drug_name), ALWAYS cross-check rec.label against compound_id & truth!
        if rec.modality == "raw" and rec.label:
            rec_label_clean = rec.label.strip()
            if pred_comp and rec_label_clean.lower() != pred_comp.lower():
                errors_by_dataset.setdefault(ds_declared, []).append(
                    f"Raw prediction record label '{rec_label_clean}' disagrees with compound_id '{pred_comp}' for '{item_id}'."
                )
                continue
            if truth_comp and rec_label_clean.lower() != truth_comp.lower():
                errors_by_dataset.setdefault(ds_declared, []).append(
                    f"Truth compound_id '{truth_comp}' disagrees with raw prediction record label '{rec_label_clean}' for '{item_id}'."
                )
                continue
        pred_line = (ctrl_cell.cell_line if (ctrl_cell and ctrl_cell.cell_line) else rec.cell_line) or None
        truth_line = str(tu.get("cell_line") or "").strip() or None
        if not pred_line:
            pred_identity_issues.append(
                f"Prediction '{item_id}' in run '{manifest.run_id}' lacks established prediction-side cell_line."
            )
        if truth_line and pred_line and truth_line.lower() != str(pred_line).strip().lower():
            errors_by_dataset.setdefault(ds_declared, []).append(
                f"Truth cell_line '{truth_line}' disagrees with prediction cell_line '{pred_line}' for '{item_id}'."
            )
            continue

        vecs = store.load_vectors(rec.item_id, record=rec)
        genes = decode_gene_array(vecs["genes"])
        genes_sha = compute_gene_order_sha256(genes)

        tu_enriched = dict(tu)
        if "genes" not in tu_enriched and top_truth_genes is not None:
            tu_enriched["genes"] = top_truth_genes
        if "gene_order_sha256" not in tu_enriched and top_truth_sha is not None:
            tu_enriched["gene_order_sha256"] = top_truth_sha

        aligned_meas, eff_mask = _align_truth_vector_and_mask(
            tu_enriched,
            npz_genes=genes,
            npz_genes_sha=genes_sha,
            control_mask=ctrl_mask,
            item_id=item_id,
        )
        comp_id = str(truth_comp or pred_comp or rec.label)
        units_by_dataset.setdefault(ds_declared, []).append(
            HeldOutUnit(
                unit_id=str(tu.get("unit_id") or item_id),
                dataset=ds_declared,
                compound_id=comp_id,
                cell_line=str(truth_line or pred_line or "unknown"),
                genes=genes,
                ctrl_expr=vecs["ctrl_expr"].astype(np.float64),
                baseline=vecs["baseline"].astype(np.float64),
                predicted_expr=vecs["predicted_expr"].astype(np.float64),
                measured_expr=aligned_meas,
                measured_mask=eff_mask,
                features=(
                    np.asarray(tu["features"], dtype=np.float64)
                    if tu.get("features") is not None
                    else None
                ),
            )
        )

    eff_req_datasets = (
        tuple(DEFAULT_ENDPOINT2_DATASETS)
        if (required_datasets is None and not allow_single_dataset)
        else tuple(required_datasets or ())
    )
    all_datasets = sorted(
        set(units_by_dataset)
        | set(missing_by_dataset)
        | set(errors_by_dataset)
        | {d.strip().lower() for d in eff_req_datasets}
    )
    dataset_reports: dict[str, dict[str, Any]] = {}
    for ds in all_datasets:
        miss = missing_by_dataset.get(ds, [])
        errs = errors_by_dataset.get(ds, [])
        ds_units = units_by_dataset.get(ds, [])
        if miss or errs:
            reasons = list(errs)
            if miss:
                reasons.append(
                    f"Missing or invalid predictions for {len(miss)} declared truth item(s): {miss[:10]}."
                )
            dataset_reports[ds] = DatasetEvalReport(
                dataset=ds,
                n_units=len(ds_units),
                signature_name=signature.name,
                passed=False,
                status="fail",
                reasons=reasons,
            ).to_dict()
            continue
        if not ds_units:
            dataset_reports[ds] = DatasetEvalReport(
                dataset=ds,
                n_units=0,
                signature_name=signature.name,
                passed=False,
                status="fail",
                reasons=[f"Required dataset '{ds}' has zero evaluated held-out units."],
            ).to_dict()
            continue
        rep = evaluate_heldout_dataset(
            ds,
            ds_units,
            train_units=train_by_dataset.get(ds, ()),
            signature=signature,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        dataset_reports[ds] = rep.to_dict()

    # Endpoint 2 overall_passed ALWAYS requires BOTH tahoe and sciplex independently passing!
    overall_passed = all(
        ds in dataset_reports and bool(dataset_reports[ds]["passed"])
        for ds in DEFAULT_ENDPOINT2_DATASETS
    )
    exploratory_req = (
        {d.strip().lower() for d in eff_req_datasets} if eff_req_datasets else set(dataset_reports)
    )
    exploratory_passed = bool(exploratory_req) and all(
        ds in dataset_reports and bool(dataset_reports[ds]["passed"]) for ds in exploratory_req
    )

    promotion_blockers: list[str] = []
    if not overall_passed:
        promotion_blockers.append("Both 'tahoe' and 'sciplex' datasets must independently pass Endpoint 2.")
    if n_bootstrap != BOOTSTRAP_DRAWS or seed != BOOTSTRAP_SEED:
        promotion_blockers.append(
            f"Promotion requires exact bootstrap settings (n_bootstrap={BOOTSTRAP_DRAWS}, seed={BOOTSTRAP_SEED})."
        )
    if not _is_canonical_endpoint2_signature(signature):
        promotion_blockers.append(
            f"Promotion requires pinned canonical signature '{DEFAULT_TARGET_SIGNATURE.name}' ({MSIGDB_RELEASE}); "
            f"got '{signature.name}' ({len(signature.weights)} genes)."
        )
    if not eff_truth_prov_verified:
        promotion_blockers.append(
            "Measured truth provenance is not verified (require verified measured-reference provenance)."
        )
    if real_weight_issues:
        promotion_blockers.extend(sorted(set(real_weight_issues))[:5])
    if pred_identity_issues:
        promotion_blockers.extend(sorted(set(pred_identity_issues))[:5])
    # Prescribed Tahoe cohort cell line (A549) & exact SciPlex cell-line set ({A549, K562, MCF7})
    tahoe_units = units_by_dataset.get("tahoe", [])
    tahoe_lines = {u.cell_line.strip().upper() for u in tahoe_units}
    if tahoe_units and tahoe_lines != {"A549"}:
        promotion_blockers.append(
            f"Tahoe Endpoint 2 cohort must be strictly on A549 (found cell lines: {sorted(tahoe_lines)})."
        )
    sciplex_units = units_by_dataset.get("sciplex", [])
    sciplex_lines = {u.cell_line.strip().upper() for u in sciplex_units}
    req_sc_set = set(SCIPLEX_REQUIRED_CELL_LINES_EVAL)
    if sciplex_lines != req_sc_set:
        missing_sc = sorted(req_sc_set - sciplex_lines)
        extra_sc = sorted(sciplex_lines - req_sc_set)
        promotion_blockers.append(
            f"SciPlex Endpoint 2 cohort cell lines must equal {sorted(req_sc_set)} "
            f"(missing={missing_sc}, extra={extra_sc})."
        )
    sciplex_compounds = {u.compound_id.strip().lower() for u in sciplex_units if u.compound_id.strip()}
    if len(sciplex_compounds) < SCIPLEX_MIN_COMPOUNDS_EVAL:
        promotion_blockers.append(
            f"SciPlex Endpoint 2 cohort has {len(sciplex_compounds)} unique compounds "
            f"(< {SCIPLEX_MIN_COMPOUNDS_EVAL} required)."
        )
    for ds in DEFAULT_ENDPOINT2_DATASETS:
        if ds in dataset_reports and dataset_reports[ds].get("ridge_provenance") != "fitted_disjoint":
            promotion_blockers.append(f"Dataset '{ds}' used external unverified ridge predictions.")

    promotion_eligible = len(promotion_blockers) == 0

    return {
        "run_ids": run_ids,
        "run_id": run_ids[0] if len(run_ids) == 1 else ",".join(run_ids),
        "signature": signature.name,
        "required_datasets": list(DEFAULT_ENDPOINT2_DATASETS),
        "exploratory_passed": exploratory_passed,
        "overall_passed": overall_passed,
        "promotion_eligible": promotion_eligible,
        "promotion_blockers": promotion_blockers,
        "datasets": dataset_reports,
    }

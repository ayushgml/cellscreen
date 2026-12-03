"""Pure-NumPy Stage-2 CellGemma ExpressionDecoder (zero PyTorch dependency).

Implements the exact MLP architecture from google/cellgemma-e4b/README.md:
    BatchNorm1d(input_dim + 1) -> [Linear -> ReLU] * len(hidden_dims) -> Linear(h, 1)
    followed by the ELU-like activation scaled by control/baseline expression so that
    predicted_expr = baseline + delta >= 0 everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from cellscreen.constants import CollisionPolicy, ParseMode
from cellscreen.prompts import parse_residual_genes_detailed
from cellscreen.schemas import GeneEffect


def within_sign_rank_percentile(rank: int, total: int) -> float | None:
    """Compute bounded within-sign rank percentile in [0.0, 1.0].

    Rank 0 (highest-ranked predicted gene in its sign) maps to 1.0; the lowest-ranked
    gene maps to 0.0. A singleton list maps to 1.0. Empty lists return None.
    """
    if total <= 0 or rank < 0 or rank >= total:
        return None
    if total == 1:
        return 1.0
    return max(0.0, min(1.0, 1.0 - (rank / (total - 1))))


@dataclass
class ReconstructionResult:
    """Continuous Stage-2 expression reconstruction and parse/collision diagnostics."""

    up_genes: list[str]
    down_genes: list[str]
    predicted_expr: np.ndarray
    predicted_lfc: np.ndarray
    residual_vec: np.ndarray
    top_up: list[GeneEffect]
    top_down: list[GeneEffect]
    max_abs_lfc: float
    mean_abs_lfc: float
    l2_lfc: float
    max_abs_model_increment: float = 0.0
    l2_model_increment: float = 0.0
    parse_mode: ParseMode = "legacy_dedup_v1"
    collision_policy: CollisionPolicy = "first_occurrence"
    repeated_tokens_ignored: int = 0
    unknown_tokens: list[str] = field(default_factory=list)
    dual_sign_genes: list[str] = field(default_factory=list)
    empty_completion: bool = False
    zero_valid_tokens: bool = False
    parse_diagnostics: dict[str, Any] = field(default_factory=dict)


class ExpressionDecoder:
    """Lightweight dataset-specific MLP mapping ranked (+GENE / -GENE) tokens to continuous LFC."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        weights: dict[str, np.ndarray],
        *,
        bn_eps: float = 1e-5,
        max_exp_arg: float = 88.0,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.bn_eps = float(bn_eps)
        self.max_exp_arg = float(max_exp_arg)

        # BatchNorm1d parameters (either bn0.* or mlp.0.*)
        bn_prefix = "bn0" if "bn0.weight" in weights else "mlp.0"
        self.bn_weight = weights[f"{bn_prefix}.weight"].astype(np.float32)
        self.bn_bias = weights[f"{bn_prefix}.bias"].astype(np.float32)
        self.bn_mean = weights[f"{bn_prefix}.running_mean"].astype(np.float32)
        self.bn_var = weights[f"{bn_prefix}.running_var"].astype(np.float32)
        self._bn_inv_std = (1.0 / np.sqrt(self.bn_var + self.bn_eps)).astype(np.float32)

        # Linear layers live at indices 1, 3, 5, ..., 2*len(hidden_dims)+1 in nn.Sequential
        self.linear_layers: list[tuple[np.ndarray, np.ndarray]] = []
        n_linear = len(self.hidden_dims) + 1
        for i in range(n_linear):
            seq_idx = 2 * i + 1
            w = weights[f"mlp.{seq_idx}.weight"].astype(np.float32)
            b = weights[f"mlp.{seq_idx}.bias"].astype(np.float32)
            self.linear_layers.append((w, b))

    @classmethod
    def from_safetensors(
        cls,
        config: dict[str, Any],
        weights_path: str | Path,
    ) -> ExpressionDecoder:
        weights: dict[str, np.ndarray] = {}
        with safe_open(str(weights_path), framework="numpy") as f:
            for key in f.keys():  # noqa: SIM118
                weights[key] = f.get_tensor(key)
        return cls(
            input_dim=int(config["input_dim"]),
            hidden_dims=[int(h) for h in config["hidden_dims"]],
            weights=weights,
        )

    def forward(
        self,
        features: np.ndarray,
        control_expression: np.ndarray,
    ) -> np.ndarray:
        """Compute residual expression delta relative to the mean-shift baseline.

        Matches DeepMind's reference PyTorch implementation:
            eps = 1e-6
            x = mlp(concat([features, ctrl], dim=1))
            ctrl_safe = ctrl - where(x >= 0, eps, -eps)
            exp_term = clamp(x / ctrl_safe, max=88.0)
            neg_delta = ctrl_safe * (exp(exp_term) - 1.0)
            return where(x > 0, x, neg_delta) + eps
        """
        feats = np.asarray(features, dtype=np.float32)
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        if feats.ndim != 2 or feats.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected features shape (N, {self.input_dim}), got {feats.shape}"
            )
        if ctrl.shape[0] != feats.shape[0]:
            raise ValueError(
                f"Batch size mismatch: features={feats.shape[0]}, control={ctrl.shape[0]}"
            )

        x = np.concatenate([feats, ctrl], axis=1)
        # Eval-mode BatchNorm1d
        x = (x - self.bn_mean) * self._bn_inv_std * self.bn_weight + self.bn_bias

        # Hidden Linear + ReLU layers
        for w, b in self.linear_layers[:-1]:
            x = np.maximum(0.0, x @ w.T + b)

        # Output Linear layer
        w_out, b_out = self.linear_layers[-1]
        x = x @ w_out.T + b_out

        eps = np.float32(1e-6)
        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, np.float32(self.max_exp_arg))
        neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
        out = np.where(x > 0.0, x, neg_delta) + eps
        return out.reshape(-1).astype(np.float32)

    def reconstruct(
        self,
        raw_text: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        *,
        top_n_summary: int = 25,
        parse_mode: ParseMode = "legacy_dedup_v1",
        collision_policy: CollisionPolicy = "first_occurrence",
        clamp_nonnegative: bool = True,
    ) -> ReconstructionResult:
        """Map Stage-1 (+GENE / -GENE) text to continuous expression, LFC, and diagnostics.

        Collision policies handle genes appearing more than once (either repeated same-sign
        tokens under ``upstream_repeats`` or dual-sign ``+G`` and ``-G``):
        - ``first_occurrence``: assigns the delta from the gene's earliest raw token occurrence.
        - ``drop_ambiguous``: excludes dual-sign genes (residual stays 0.0); earliest occurrence
          for same-sign repeats.
        - ``legacy_last_write``: exact v1.0 behavior (assigns ``up`` then ``down`` sequentially).
        """
        if collision_policy not in ("first_occurrence", "drop_ambiguous", "legacy_last_write"):
            raise ValueError(f"Unsupported collision_policy: {collision_policy}")

        gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
        parsed = parse_residual_genes_detailed(raw_text, gene_to_idx, parse_mode=parse_mode)
        up, down = parsed.up, parsed.down
        dual_set = set(parsed.dual_sign_genes)

        ctrl_arr = np.asarray(ctrl_expr, dtype=np.float32)
        base_arr = np.asarray(baseline, dtype=np.float32)
        residual_vec = np.zeros_like(base_arr, dtype=np.float32)

        # Track winning sign/rank per gene for summary tables
        resolved_up: list[tuple[int, str]] = []
        resolved_down: list[tuple[int, str]] = []

        if parsed.events:
            # 8-dim one-hot task vector for mean_global residual reconstruction (index 7 = 1.0)
            task_oh = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            n_up = float(len(up))
            n_down = float(len(down))

            if collision_policy == "legacy_last_write":
                feats: list[list[float]] = []
                ctrl_vals: list[float] = []
                idxs: list[int] = []
                for is_up, g_list in ((1.0, up), (0.0, down)):
                    for rank, g in enumerate(g_list):
                        idx = gene_to_idx[g]
                        feats.append([is_up, float(rank), n_up, n_down, *task_oh])
                        ctrl_vals.append(float(base_arr[idx]))
                        idxs.append(idx)
                deltas = self.forward(
                    np.asarray(feats, dtype=np.float32),
                    np.asarray(ctrl_vals, dtype=np.float32),
                )
                residual_vec[idxs] = deltas
                resolved_up = list(enumerate(up))
                resolved_down = list(enumerate(down))
            else:
                # Score all parsed events in raw generation order so earliest occurrence wins
                feats = []
                ctrl_vals = []
                idxs = []
                for ev in parsed.events:
                    idx = gene_to_idx[ev.gene]
                    is_up = 1.0 if ev.sign == "up" else 0.0
                    feats.append([is_up, float(ev.within_sign_rank), n_up, n_down, *task_oh])
                    ctrl_vals.append(float(base_arr[idx]))
                    idxs.append(idx)
                deltas = self.forward(
                    np.asarray(feats, dtype=np.float32),
                    np.asarray(ctrl_vals, dtype=np.float32),
                )
                assigned: set[int] = set()
                for ev, idx, delta in zip(parsed.events, idxs, deltas, strict=True):
                    if collision_policy == "drop_ambiguous" and ev.gene in dual_set:
                        continue
                    if idx in assigned:
                        continue
                    residual_vec[idx] = delta
                    assigned.add(idx)
                    if ev.sign == "up":
                        resolved_up.append((ev.within_sign_rank, ev.gene))
                    else:
                        resolved_down.append((ev.within_sign_rank, ev.gene))

        raw_pred = (base_arr + residual_vec).astype(np.float32)
        predicted_expr = np.maximum(0.0, raw_pred).astype(np.float32) if clamp_nonnegative else raw_pred
        predicted_lfc = (predicted_expr - ctrl_arr).astype(np.float32)
        model_increment = (predicted_expr - base_arr).astype(np.float32)

        # Deduplicate summary entries per gene in case legacy_last_write + upstream_repeats
        seen_up_eff: set[str] = set()
        up_effects: list[GeneEffect] = []
        for rank, g in resolved_up:
            if g in seen_up_eff:
                continue
            seen_up_eff.add(g)
            idx = gene_to_idx[g]
            up_effects.append(
                GeneEffect(
                    gene=g,
                    direction="up",
                    rank=rank,
                    control_expr=float(ctrl_arr[idx]),
                    baseline_expr=float(base_arr[idx]),
                    predicted_expr=float(predicted_expr[idx]),
                    lfc=float(predicted_lfc[idx]),
                    residual_delta=float(model_increment[idx]),
                )
            )

        seen_down_eff: set[str] = set()
        down_effects: list[GeneEffect] = []
        for rank, g in resolved_down:
            if g in seen_down_eff:
                continue
            seen_down_eff.add(g)
            idx = gene_to_idx[g]
            down_effects.append(
                GeneEffect(
                    gene=g,
                    direction="down",
                    rank=rank,
                    control_expr=float(ctrl_arr[idx]),
                    baseline_expr=float(base_arr[idx]),
                    predicted_expr=float(predicted_expr[idx]),
                    lfc=float(predicted_lfc[idx]),
                    residual_delta=float(model_increment[idx]),
                )
            )

        up_effects.sort(key=lambda e: e.lfc, reverse=True)
        down_effects.sort(key=lambda e: e.lfc)

        abs_lfc = np.abs(predicted_lfc.astype(np.float64))
        abs_inc = np.abs(model_increment.astype(np.float64))
        max_abs = float(np.max(abs_lfc)) if abs_lfc.size else 0.0
        mean_abs = float(np.mean(abs_lfc)) if abs_lfc.size else 0.0
        l2_norm = float(np.linalg.norm(predicted_lfc.astype(np.float64))) if abs_lfc.size else 0.0
        max_abs_inc = float(np.max(abs_inc)) if abs_inc.size else 0.0
        l2_inc = float(np.linalg.norm(model_increment.astype(np.float64))) if abs_inc.size else 0.0

        diag = {
            **parsed.diagnostics_dict(),
            "collision_policy": collision_policy,
            "clamp_nonnegative": clamp_nonnegative,
            "n_resolved_up": len(up_effects),
            "n_resolved_down": len(down_effects),
        }

        return ReconstructionResult(
            up_genes=up,
            down_genes=down,
            predicted_expr=predicted_expr,
            predicted_lfc=predicted_lfc,
            residual_vec=model_increment,
            top_up=up_effects[:top_n_summary],
            top_down=down_effects[:top_n_summary],
            max_abs_lfc=max_abs,
            mean_abs_lfc=mean_abs,
            l2_lfc=l2_norm,
            max_abs_model_increment=max_abs_inc,
            l2_model_increment=l2_inc,
            parse_mode=parse_mode,
            collision_policy=collision_policy,
            repeated_tokens_ignored=parsed.repeated_tokens_ignored,
            unknown_tokens=parsed.unknown_tokens,
            dual_sign_genes=parsed.dual_sign_genes,
            empty_completion=parsed.empty_completion,
            zero_valid_tokens=parsed.zero_valid_tokens,
            parse_diagnostics=diag,
        )

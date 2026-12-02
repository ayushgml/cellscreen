"""Pure-NumPy Stage-2 CellGemma ExpressionDecoder (zero PyTorch dependency).

Implements the exact MLP architecture from google/cellgemma-e4b/README.md:
    BatchNorm1d(input_dim + 1) -> [Linear -> ReLU] * len(hidden_dims) -> Linear(h, 1)
    followed by the ELU-like activation scaled by control/baseline expression so that
    predicted_expr = baseline + delta >= 0 everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from cellscreen.prompts import parse_residual_genes
from cellscreen.schemas import GeneEffect


@dataclass
class ReconstructionResult:
    """Continuous Stage-2 expression reconstruction for a single perturbation."""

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
    ) -> ReconstructionResult:
        """Map Stage-1 (+GENE / -GENE) text to continuous expression, LFC, and top-gene summaries."""
        gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
        up, down = parse_residual_genes(raw_text, gene_to_idx)

        ctrl_arr = np.asarray(ctrl_expr, dtype=np.float32)
        base_arr = np.asarray(baseline, dtype=np.float32)
        residual_vec = np.zeros_like(base_arr, dtype=np.float32)

        if up or down:
            # 8-dim one-hot task vector for mean_global residual reconstruction (index 7 = 1.0)
            task_oh = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            feats: list[list[float]] = []
            ctrl_vals: list[float] = []
            idxs: list[int] = []

            n_up = float(len(up))
            n_down = float(len(down))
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

        predicted_expr = np.maximum(0.0, base_arr + residual_vec).astype(np.float32)
        predicted_lfc = (predicted_expr - ctrl_arr).astype(np.float32)

        # Build ranked GeneEffect tables for report & JSONL summaries
        up_effects = [
            GeneEffect(
                gene=g,
                direction="up",
                rank=rank,
                control_expr=float(ctrl_arr[gene_to_idx[g]]),
                baseline_expr=float(base_arr[gene_to_idx[g]]),
                predicted_expr=float(predicted_expr[gene_to_idx[g]]),
                lfc=float(predicted_lfc[gene_to_idx[g]]),
                residual_delta=float(residual_vec[gene_to_idx[g]]),
            )
            for rank, g in enumerate(up)
        ]
        down_effects = [
            GeneEffect(
                gene=g,
                direction="down",
                rank=rank,
                control_expr=float(ctrl_arr[gene_to_idx[g]]),
                baseline_expr=float(base_arr[gene_to_idx[g]]),
                predicted_expr=float(predicted_expr[gene_to_idx[g]]),
                lfc=float(predicted_lfc[gene_to_idx[g]]),
                residual_delta=float(residual_vec[gene_to_idx[g]]),
            )
            for rank, g in enumerate(down)
        ]

        up_effects.sort(key=lambda e: e.lfc, reverse=True)
        down_effects.sort(key=lambda e: e.lfc)

        abs_lfc = np.abs(predicted_lfc)
        max_abs = float(np.max(abs_lfc)) if abs_lfc.size else 0.0
        mean_abs = float(np.mean(abs_lfc)) if abs_lfc.size else 0.0
        l2_norm = float(np.linalg.norm(predicted_lfc)) if abs_lfc.size else 0.0

        return ReconstructionResult(
            up_genes=up,
            down_genes=down,
            predicted_expr=predicted_expr,
            predicted_lfc=predicted_lfc,
            residual_vec=residual_vec,
            top_up=up_effects[:top_n_summary],
            top_down=down_effects[:top_n_summary],
            max_abs_lfc=max_abs,
            mean_abs_lfc=mean_abs,
            l2_lfc=l2_norm,
        )

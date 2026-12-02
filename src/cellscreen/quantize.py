"""PLE-safe Apple MLX quantization pipeline for DeepMind CellGemma E4B (Gemma 4 E4B).

Gemma 4 E4B uses Per-Layer Embeddings (PLE) and per-layer projections whose scaling pathways
amplify uniform 4-bit quantization noise, causing repetition collapse or degraded DEG ranks.
This module provides explicit quant_predicate builders that keep PLE and embedding pathways
in native bfloat16 (default) or 8-bit while safely compressing attention and MLP weights to 4-bit.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from cellscreen.constants import DEFAULT_HF_MODEL_ID, PLE_PROTECTED_PATTERNS

QuantRecipe = Literal["ple_bf16", "ple_q8", "uniform"]


@dataclass(frozen=True)
class QuantizationSpec:
    """Declarative specification for converting CellGemma E4B to MLX."""

    hf_path: str = DEFAULT_HF_MODEL_ID
    output_dir: str = "models/cellgemma-e4b-mlx-4bit-ple"
    bits: int = 4
    group_size: int = 64
    mode: str = "affine"
    recipe: QuantRecipe = "ple_bf16"
    dtype: str = "bfloat16"
    ple_bits: int = 8


def is_ple_protected_path(path: str) -> bool:
    """Return True if a module path belongs to Gemma 4 PLE or token embedding pathways."""
    lowered = path.lower()
    return any(pattern in lowered for pattern in PLE_PROTECTED_PATTERNS)


def build_ple_quant_predicate(
    recipe: QuantRecipe = "ple_bf16",
    *,
    group_size: int = 64,
    mode: str = "affine",
    ple_bits: int = 8,
) -> Callable[[str, Any], bool | dict[str, Any]]:
    """Build an mlx-lm quant_predicate(path, module) protecting Gemma 4 PLE pathways."""

    def _predicate(path: str, module: Any) -> bool | dict[str, Any]:
        # Guard against modules without quantizable weight dimensions
        weight = getattr(module, "weight", None)
        if weight is not None and hasattr(weight, "shape") and weight.shape[-1] % group_size != 0:
            return False

        if recipe == "uniform":
            return True

        if is_ple_protected_path(path):
            if recipe == "ple_bf16":
                return False
            if recipe == "ple_q8":
                return {"bits": ple_bits, "group_size": group_size, "mode": mode}

        return True

    return _predicate


def quantize_cellgemma(spec: QuantizationSpec, *, force: bool = False) -> Path:
    """Download and convert google/cellgemma-e4b into a PLE-safe MLX checkpoint directory."""
    import shutil

    import mlx.core as mx
    from mlx_lm import convert

    out_path = Path(spec.output_dir).expanduser().resolve()
    if out_path.exists():
        if not force:
            raise FileExistsError(
                f"Output directory already exists: {out_path}. Pass force=True to replace it."
            )
        shutil.rmtree(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    predicate = build_ple_quant_predicate(
        recipe=spec.recipe,
        group_size=spec.group_size,
        mode=spec.mode,
        ple_bits=spec.ple_bits,
    )

    # Convert on the CPU. Quantization doesn't need the GPU, and GPU command buffers that
    # wait on weights streaming from external/network volumes (or swapped pages) trip the
    # macOS GPU watchdog: kIOGPUCommandBufferCallbackErrorTimeout (ml-explore/mlx#3803).
    with mx.stream(mx.cpu):
        convert(
            hf_path=spec.hf_path,
            mlx_path=str(out_path),
            quantize=True,
            q_group_size=spec.group_size,
            q_bits=spec.bits,
            q_mode=spec.mode,
            dtype=spec.dtype,
            quant_predicate=predicate,
        )

    meta = {
        **asdict(spec),
        "output_dir": str(out_path),
        "protected_patterns": list(PLE_PROTECTED_PATTERNS),
        "converted_at": datetime.now(UTC).isoformat(),
    }
    meta_path = out_path / "cellscreen_quant_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_path

"""Tests for PLE-safe Gemma 4 E4B MLX quantization predicates."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cellscreen.quantize import build_ple_quant_predicate, is_ple_protected_path


def _dummy_module(in_features: int = 2560, out_features: int = 2560) -> SimpleNamespace:
    return SimpleNamespace(weight=np.zeros((out_features, in_features), dtype=np.float32))


def test_ple_protected_paths_match_gemma4_e4b_weights() -> None:
    protected = [
        "model.embed_tokens",
        "model.embed_tokens_per_layer",
        "model.per_layer_model_projection",
        "model.layers.0.per_layer_input_gate",
        "model.layers.0.per_layer_projection",
        "lm_head",
    ]
    for path in protected:
        assert is_ple_protected_path(path), f"Expected {path} to be PLE-protected"

    quantizable = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    ]
    for path in quantizable:
        assert not is_ple_protected_path(path), f"Expected {path} to be quantizable"


def test_ple_bf16_and_ple_q8_predicates() -> None:
    mod = _dummy_module(2560, 2560)
    p_bf16 = build_ple_quant_predicate("ple_bf16", group_size=64)
    assert p_bf16("model.embed_tokens_per_layer", mod) is False
    assert p_bf16("model.layers.0.per_layer_input_gate", mod) is False
    assert p_bf16("model.layers.0.self_attn.q_proj", mod) is True

    p_q8 = build_ple_quant_predicate("ple_q8", group_size=64, ple_bits=8)
    assert p_q8("model.embed_tokens_per_layer", mod) == {
        "bits": 8,
        "group_size": 64,
        "mode": "affine",
    }
    assert p_q8("model.layers.0.mlp.gate_proj", mod) is True

    # Non-divisible weight dimension is safely skipped
    odd_mod = _dummy_module(in_features=30, out_features=64)
    assert p_bf16("model.layers.0.mlp.gate_proj", odd_mod) is False


def test_quantize_converts_on_cpu_and_restores_device(tmp_path, monkeypatch) -> None:
    """Conversion must run on the CPU: GPU command buffers hit the macOS watchdog
    (kIOGPUCommandBufferCallbackErrorTimeout) when weights stream from external volumes."""
    mx = pytest.importorskip("mlx.core")
    mlx_lm = pytest.importorskip("mlx_lm")

    from cellscreen.quantize import QuantizationSpec, quantize_cellgemma

    seen: dict[str, object] = {}

    def fake_convert(*, mlx_path: str, **_: object) -> None:
        seen["device"] = mx.default_device()
        Path(mlx_path).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(mlx_lm, "convert", fake_convert)
    before = mx.default_device()

    out = quantize_cellgemma(QuantizationSpec(output_dir=str(tmp_path / "ckpt")))

    assert seen["device"].type == mx.cpu
    assert mx.default_device() == before
    assert (out / "cellscreen_quant_meta.json").exists()

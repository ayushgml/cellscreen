"""Tests for CellGemma prompt formatting, DEG parsing, and pure-NumPy ExpressionDecoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from cellscreen.constants import CELLGEMMA_PREAMBLE
from cellscreen.decoder import ExpressionDecoder
from cellscreen.prompts import (
    build_cellgemma_prompt,
    format_perturbation_text,
    format_top_genes,
    parse_residual_genes,
    wrap_gemma4_turn,
)
from cellscreen.schemas import PerturbationComponent, PerturbationSpec


def test_format_top_genes_excludes_zero_and_sorts_descending() -> None:
    genes = ["tp53", "myc", "actb", "gapdh"]
    vals = np.array([0.0, 2.5, 5.1, 1.2], dtype=np.float32)
    assert format_top_genes(vals, genes, k=2) == "ACTB MYC"
    assert format_top_genes(vals, genes, k=10) == "ACTB MYC GAPDH"


def test_perturbation_formatting_all_modalities() -> None:
    kg = {
        "MYC": "MYC encodes a nuclear phosphoprotein regulating cell cycle progression.",
        "TP53": "TP53 encodes a tumor suppressor responding to cellular stresses.",
        "IFNG": "IFNG encodes interferon gamma, a key type II immune cytokine.",
    }

    drug = PerturbationSpec(
        label="Panobinostat",
        modality="small_molecule",
        drug_name="Panobinostat",
        smiles="CC(=O)NO",
        concentration="0.5 uM",
    )
    assert format_perturbation_text(drug) == (
        "Drug name: Panobinostat\nDrug SMILES: CC(=O)NO\nConcentration: 0.5 uM"
    )

    crispr = PerturbationSpec(label="MYC KD", modality="crispr", gene="myc")
    assert format_perturbation_text(crispr, kg_sentences=kg) == f"Gene knockdown: {kg['MYC']}"

    cyto = PerturbationSpec(label="IFN-g", modality="cytokine", gene="IFNG")
    assert format_perturbation_text(cyto, kg_sentences=kg) == f"IFNG: {kg['IFNG']}"

    clin = PerturbationSpec(label="Pembro", modality="clinical", treatment="Pembrolizumab")
    assert format_perturbation_text(clin) == "Pembrolizumab"

    combo = PerturbationSpec(
        label="MYC+TP53",
        modality="combinatorial",
        components=[
            PerturbationComponent(modality="crispr", gene="MYC"),
            PerturbationComponent(modality="crispr", gene="TP53"),
        ],
    )
    assert format_perturbation_text(combo, kg_sentences=kg) == (
        f"Gene knockdown: {kg['MYC']}\nGene knockdown: {kg['TP53']}"
    )


def test_prompt_structure_and_gemma4_turn_wrap() -> None:
    genes = ["GAPDH", "MYC", "CDKN1A"]
    ctrl = np.array([3.0, 2.0, 0.5], dtype=np.float32)
    base = np.array([2.8, 1.8, 0.9], dtype=np.float32)

    inner = build_cellgemma_prompt("Drug name: Test\nDrug SMILES: C\nConcentration: 1 uM", genes, ctrl, base)
    assert inner.startswith(CELLGEMMA_PREAMBLE)
    assert "\n\nSource: GAPDH MYC CDKN1A\n\n" in inner
    assert "Mean Global prediction: GAPDH MYC CDKN1A\nTarget: " in inner

    wrapped = wrap_gemma4_turn(inner)
    assert wrapped.startswith("<bos><|turn>user\n")
    assert wrapped.endswith("<turn|>\n<|turn>model\n")


def test_parse_residual_genes_dedup_and_filter() -> None:
    gene_to_idx = {"CDKN1A": 0, "MYC": 1, "TP53": 2}
    up, down = parse_residual_genes("+cdkn1a +FAKE +CDKN1A -myc -TP53 -myc garbage", gene_to_idx)
    assert up == ["CDKN1A"]
    assert down == ["MYC", "TP53"]


def _make_dummy_decoder_weights(input_dim: int = 12, hidden_dims: list[int] | None = None) -> dict[str, np.ndarray]:
    hidden_dims = hidden_dims or [8, 8]
    rng = np.random.default_rng(42)
    d = input_dim + 1
    weights: dict[str, np.ndarray] = {
        "bn0.weight": np.ones(d, dtype=np.float32),
        "bn0.bias": np.zeros(d, dtype=np.float32),
        "bn0.running_mean": np.zeros(d, dtype=np.float32),
        "bn0.running_var": np.ones(d, dtype=np.float32),
    }
    in_d = d
    for idx, h in enumerate(hidden_dims):
        seq_i = 2 * idx + 1
        weights[f"mlp.{seq_i}.weight"] = rng.normal(0, 0.2, size=(h, in_d)).astype(np.float32)
        weights[f"mlp.{seq_i}.bias"] = np.zeros(h, dtype=np.float32)
        in_d = h
    out_i = 2 * len(hidden_dims) + 1
    weights[f"mlp.{out_i}.weight"] = rng.normal(0, 0.2, size=(1, in_d)).astype(np.float32)
    weights[f"mlp.{out_i}.bias"] = np.array([0.15], dtype=np.float32)
    return weights


def test_expression_decoder_safetensors_and_non_negative_expression(tmp_path: Path) -> None:
    weights = _make_dummy_decoder_weights(12, [8, 8])
    # Force strongly negative output to confirm ELU-like clamp keeps baseline + delta >= 0
    weights["mlp.5.weight"] = np.zeros((1, 8), dtype=np.float32)
    weights["mlp.5.bias"] = np.array([-50.0], dtype=np.float32)

    st_path = tmp_path / "model.safetensors"
    save_file(weights, str(st_path))

    dec = ExpressionDecoder.from_safetensors({"input_dim": 12, "hidden_dims": [8, 8]}, st_path)
    genes = ["CDKN1A", "MYC", "TP53", "GAPDH"]
    ctrl = np.array([1.2, 2.4, 0.8, 4.0], dtype=np.float32)
    baseline = np.array([1.3, 2.0, 0.9, 4.0], dtype=np.float32)

    recon = dec.reconstruct("+CDKN1A -MYC -TP53", genes, ctrl, baseline)
    assert recon.up_genes == ["CDKN1A"]
    assert recon.down_genes == ["MYC", "TP53"]
    assert np.all(recon.predicted_expr >= 0.0)
    assert recon.predicted_lfc.shape == (4,)
    assert recon.max_abs_lfc > 0.0


def test_expression_decoder_empty_tokens_returns_mean_shift() -> None:
    dec = ExpressionDecoder(12, [8, 8], _make_dummy_decoder_weights(12, [8, 8]))
    genes = ["MYC", "TP53"]
    ctrl = np.array([1.0, 2.0], dtype=np.float32)
    baseline = np.array([1.5, 1.8], dtype=np.float32)
    recon = dec.reconstruct("", genes, ctrl, baseline)
    assert np.allclose(recon.predicted_expr, baseline)
    assert np.allclose(recon.predicted_lfc, baseline - ctrl)
    assert recon.top_up == [] and recon.top_down == []
    assert pytest.approx(recon.max_abs_lfc, rel=1e-5) == 0.5

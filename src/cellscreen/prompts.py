"""Official CellGemma E4B prompt formatting, Gemma 4 turn wrapping, and DEG output parsing."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from cellscreen.constants import (
    CELLGEMMA_PREAMBLE,
    DEFAULT_TOP_K_GENES,
    GEMMA4_BOS_TOKEN,
    GEMMA4_TURN_END,
    GEMMA4_TURN_START,
)
from cellscreen.schemas import PerturbationComponent, PerturbationSpec


def format_top_genes(values: np.ndarray, genes: list[str], k: int = DEFAULT_TOP_K_GENES) -> str:
    """Format the top-k expressed genes (> 0), highest first, as a space-separated cell sentence."""
    if values.ndim != 1 or len(values) != len(genes):
        raise ValueError(
            f"values length ({len(values)}) must match genes length ({len(genes)})"
        )
    positive_idx = np.flatnonzero(values > 0)
    if positive_idx.size == 0:
        return ""
    order = positive_idx[np.argsort(values[positive_idx])[::-1]]
    return " ".join(genes[int(i)].upper() for i in order[:k])


def format_component_text(
    component: PerturbationComponent,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format one perturbation component according to the CellGemma model card rules."""
    if component.modality == "small_molecule":
        return (
            f"Drug name: {component.drug_name}\n"
            f"Drug SMILES: {component.smiles}\n"
            f"Concentration: {component.concentration}"
        )

    if component.modality == "crispr":
        sentence = component.kg_sentence
        if not sentence:
            assert component.gene is not None
            gene_key = component.gene.strip().upper()
            if kg_sentences and gene_key in kg_sentences:
                sentence = kg_sentences[gene_key].strip()
            else:
                raise KeyError(
                    f"Knowledge-graph sentence not found for gene '{gene_key}'. "
                    "Provide kg_sentences.json or pass explicit kg_sentence."
                )
        return f"Gene knockdown: {sentence.strip()}"

    if component.modality == "cytokine":
        gene_key = (component.gene or "").strip().upper()
        sentence = component.kg_sentence
        if not sentence:
            if kg_sentences and gene_key in kg_sentences:
                sentence = kg_sentences[gene_key].strip()
            else:
                raise KeyError(
                    f"Knowledge-graph sentence not found for cytokine gene '{gene_key}'. "
                    "Provide kg_sentences.json or pass explicit kg_sentence."
                )
        if gene_key:
            return f"{gene_key}: {sentence.strip()}"
        return sentence.strip()

    if component.modality == "clinical":
        assert component.treatment is not None
        return component.treatment.strip()

    if component.modality == "raw":
        assert component.raw_text is not None
        return component.raw_text.strip()

    raise ValueError(f"Unsupported modality: {component.modality}")


def format_perturbation_text(
    spec: PerturbationSpec,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format a single or combinatorial perturbation spec into the exact prompt block."""
    blocks = [format_component_text(comp, kg_sentences=kg_sentences) for comp in spec.as_components()]
    return "\n".join(blocks)


def build_cellgemma_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = DEFAULT_TOP_K_GENES,
) -> str:
    """Build the inner CellGemma prompt following exact section order and labels."""
    source_sentence = format_top_genes(ctrl_expr, genes, k=top_k)
    mean_global_sentence = format_top_genes(baseline, genes, k=top_k)
    return (
        f"{CELLGEMMA_PREAMBLE}\n\n"
        f"{perturbation_text.strip()}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap an inner prompt in Gemma 4's exact non-thinking turn template.

    Per the model card, tokenize with add_special_tokens=False so <bos> is not duplicated.
    """
    return f"{GEMMA4_BOS_TOKEN}{GEMMA4_TURN_START}user\n{prompt}{GEMMA4_TURN_END}\n{GEMMA4_TURN_START}model\n"


def parse_residual_genes(
    text: str,
    gene_to_idx: Mapping[str, int],
) -> tuple[list[str], list[str]]:
    """Parse CellGemma's ranked +GENE / -GENE tokens, preserving rank order and deduplicating."""
    up: list[str] = []
    down: list[str] = []
    seen_up: set[str] = set()
    seen_down: set[str] = set()

    for raw_tok in text.split():
        if raw_tok.startswith("+") and len(raw_tok) > 1:
            gene = raw_tok[1:].upper()
            if gene in gene_to_idx and gene not in seen_up:
                up.append(gene)
                seen_up.add(gene)
        elif raw_tok.startswith("-") and len(raw_tok) > 1:
            gene = raw_tok[1:].upper()
            if gene in gene_to_idx and gene not in seen_down:
                down.append(gene)
                seen_down.add(gene)

    return up, down

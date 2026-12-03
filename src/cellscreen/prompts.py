"""Official CellGemma E4B prompt formatting, Gemma 4 turn wrapping, and DEG output parsing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from cellscreen.constants import (
    CELLGEMMA_PREAMBLE,
    DATASET_REGISTRY,
    DEFAULT_TOP_K_GENES,
    GEMMA4_BOS_TOKEN,
    GEMMA4_TURN_END,
    GEMMA4_TURN_START,
    CrisprDirection,
    CrisprDirectionMode,
    ParseMode,
    PromptSortMode,
)
from cellscreen.schemas import PerturbationComponent, PerturbationSpec


@dataclass(frozen=True)
class ParsedTokenEvent:
    """Single parsed valid (+GENE / -GENE) token in raw generation order."""

    sign: Literal["up", "down"]
    gene: str
    raw_position: int
    within_sign_rank: int


@dataclass(frozen=True)
class ParsedResidualTokens:
    """Structured Stage-1 output parse with repeat, dual-sign, and unknown-token diagnostics."""

    up: list[str]
    down: list[str]
    events: list[ParsedTokenEvent]
    parse_mode: ParseMode
    raw_token_count: int
    repeated_tokens_ignored: int
    unknown_tokens: list[str]
    dual_sign_genes: list[str]
    empty_completion: bool
    zero_valid_tokens: bool

    def diagnostics_dict(self) -> dict[str, object]:
        return {
            "parse_mode": self.parse_mode,
            "raw_token_count": self.raw_token_count,
            "n_up_parsed": len(self.up),
            "n_down_parsed": len(self.down),
            "repeated_tokens_ignored": self.repeated_tokens_ignored,
            "unknown_token_count": len(self.unknown_tokens),
            "unknown_tokens_sample": self.unknown_tokens[:20],
            "dual_sign_gene_count": len(self.dual_sign_genes),
            "dual_sign_genes": self.dual_sign_genes,
            "empty_completion": self.empty_completion,
            "zero_valid_tokens": self.zero_valid_tokens,
        }


def format_top_genes(
    values: np.ndarray,
    genes: list[str],
    k: int = DEFAULT_TOP_K_GENES,
    *,
    sort_mode: PromptSortMode = "upstream_parity",
) -> str:
    """Format the top-k expressed genes (> 0), highest first, as a space-separated cell sentence.

    - ``upstream_parity`` matches google/cellgemma-e4b README.md (sorts full array before
      filtering ``values > 0``, matching upstream NumPy tie-breaking).
    - ``legacy_v1`` preserves CellScreen v1.0 behavior (filters ``values > 0`` before sorting)
      for bit-exact replay of v1.0 manifests.
    """
    if values.ndim != 1 or len(values) != len(genes):
        raise ValueError(
            f"values length ({len(values)}) must match genes length ({len(genes)})"
        )
    if sort_mode == "upstream_parity":
        ranked = [genes[int(i)].upper() for i in np.argsort(values)[::-1] if values[i] > 0]
        return " ".join(ranked[:k])
    if sort_mode == "legacy_v1":
        positive_idx = np.flatnonzero(values > 0)
        if positive_idx.size == 0:
            return ""
        order = positive_idx[np.argsort(values[positive_idx])[::-1]]
        return " ".join(genes[int(i)].upper() for i in order[:k])
    raise ValueError(f"Unsupported sort_mode: {sort_mode}")


def resolve_crispr_direction(
    component: PerturbationComponent,
    *,
    dataset: str | None = None,
    direction_mode: CrisprDirectionMode = "dataset_aware",
) -> CrisprDirection:
    """Resolve CRISPR perturbation direction.

    - ``dataset_aware`` (v1.1+): uses explicit ``component.direction`` if set, else
      ``activation`` for Norman CRISPRa and ``knockdown`` otherwise.
    - ``legacy_knockdown_v1`` (v1.0 resume binding): preserves original v1.0 behavior
      (``knockdown`` unless explicitly overridden on the component).
    """
    if component.direction is not None:
        return component.direction
    if direction_mode == "legacy_knockdown_v1":
        return "knockdown"
    if dataset:
        ds_info = DATASET_REGISTRY.get(dataset.strip().lower(), {})
        if ds_info.get("crispr_direction") == "activation":
            return "activation"
    return "knockdown"


def format_component_text(
    component: PerturbationComponent,
    kg_sentences: Mapping[str, str] | None = None,
    *,
    dataset: str | None = None,
    direction_mode: CrisprDirectionMode = "dataset_aware",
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
        direction = resolve_crispr_direction(
            component,
            dataset=dataset,
            direction_mode=direction_mode,
        )
        prefix = "Gene activation" if direction == "activation" else "Gene knockdown"
        return f"{prefix}: {sentence.strip()}"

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
    *,
    dataset: str | None = None,
    direction_mode: CrisprDirectionMode = "dataset_aware",
) -> str:
    """Format a single or combinatorial perturbation spec into the exact prompt block."""
    blocks = [
        format_component_text(
            comp,
            kg_sentences=kg_sentences,
            dataset=dataset,
            direction_mode=direction_mode,
        )
        for comp in spec.as_components()
    ]
    return "\n".join(blocks)


def build_cellgemma_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = DEFAULT_TOP_K_GENES,
    *,
    sort_mode: PromptSortMode = "upstream_parity",
) -> str:
    """Build the inner CellGemma prompt following exact section order and labels."""
    source_sentence = format_top_genes(ctrl_expr, genes, k=top_k, sort_mode=sort_mode)
    mean_global_sentence = format_top_genes(baseline, genes, k=top_k, sort_mode=sort_mode)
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


def parse_residual_genes_detailed(
    text: str,
    gene_to_idx: Mapping[str, int],
    *,
    parse_mode: ParseMode = "legacy_dedup_v1",
) -> ParsedResidualTokens:
    """Parse CellGemma's ranked +GENE / -GENE tokens with full repeat/collision diagnostics.

    - ``upstream_repeats`` preserves repeat tokens within each sign (matching upstream README.md).
    - ``legacy_dedup_v1`` deduplicates repeats within each sign (matching CellScreen v1.0).
    """
    if parse_mode not in ("upstream_repeats", "legacy_dedup_v1"):
        raise ValueError(f"Unsupported parse_mode: {parse_mode}")

    raw_tokens = text.split()
    empty_completion = len(raw_tokens) == 0

    up: list[str] = []
    down: list[str] = []
    events: list[ParsedTokenEvent] = []
    seen_up: set[str] = set()
    seen_down: set[str] = set()
    unknown_tokens: list[str] = []
    repeated_tokens_ignored = 0

    for raw_pos, raw_tok in enumerate(raw_tokens):
        if raw_tok.startswith("+") and len(raw_tok) > 1:
            gene = raw_tok[1:].upper()
            if gene not in gene_to_idx:
                unknown_tokens.append(raw_tok)
                continue
            if parse_mode == "legacy_dedup_v1" and gene in seen_up:
                repeated_tokens_ignored += 1
                continue
            within_rank = len(up)
            up.append(gene)
            seen_up.add(gene)
            events.append(ParsedTokenEvent("up", gene, raw_pos, within_rank))
        elif raw_tok.startswith("-") and len(raw_tok) > 1:
            gene = raw_tok[1:].upper()
            if gene not in gene_to_idx:
                unknown_tokens.append(raw_tok)
                continue
            if parse_mode == "legacy_dedup_v1" and gene in seen_down:
                repeated_tokens_ignored += 1
                continue
            within_rank = len(down)
            down.append(gene)
            seen_down.add(gene)
            events.append(ParsedTokenEvent("down", gene, raw_pos, within_rank))
        else:
            unknown_tokens.append(raw_tok)

    dual_sign_genes = sorted(seen_up & seen_down)
    return ParsedResidualTokens(
        up=up,
        down=down,
        events=events,
        parse_mode=parse_mode,
        raw_token_count=len(raw_tokens),
        repeated_tokens_ignored=repeated_tokens_ignored,
        unknown_tokens=unknown_tokens,
        dual_sign_genes=dual_sign_genes,
        empty_completion=empty_completion,
        zero_valid_tokens=(not empty_completion) and (len(up) == 0 and len(down) == 0),
    )


def parse_residual_genes(
    text: str,
    gene_to_idx: Mapping[str, int],
    *,
    parse_mode: ParseMode = "legacy_dedup_v1",
) -> tuple[list[str], list[str]]:
    """Parse CellGemma's ranked +GENE / -GENE tokens, returning (up_genes, down_genes)."""
    parsed = parse_residual_genes_detailed(text, gene_to_idx, parse_mode=parse_mode)
    return parsed.up, parsed.down

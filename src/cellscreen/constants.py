"""Constants and reference metadata from the google/cellgemma-e4b model card."""

from __future__ import annotations

from typing import Literal

PromptSortMode = Literal["upstream_parity", "legacy_v1"]
ParseMode = Literal["upstream_repeats", "legacy_dedup_v1"]
CollisionPolicy = Literal["first_occurrence", "drop_ambiguous", "legacy_last_write"]
CrisprDirectionMode = Literal["dataset_aware", "legacy_knockdown_v1"]
ProvenanceStatus = Literal["recorded", "reconstructed", "corroborated_externally", "unknown"]
CrisprDirection = Literal["knockdown", "activation"]

CURRENT_MANIFEST_SCHEMA_VERSION = "1.1"

DEFAULT_HF_MODEL_ID = "google/cellgemma-e4b"
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8410

# Verbatim preamble required by google/cellgemma-e4b.
# Changing this wording degrades biological prediction quality per the model card.
CELLGEMMA_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Gemma 4 turn wrapper tokens (must be tokenized with add_special_tokens=False)
GEMMA4_BOS_TOKEN = "<bos>"
GEMMA4_TURN_START = "<|turn>"
GEMMA4_TURN_END = "<turn|>"
# Token ids the model card stops on: generate(eos_token_id=[<eos>, <turn|>]).
# Sent as `stop_token_ids` because vLLM drops special tokens before matching `stop` strings.
GEMMA4_EOS_TOKEN_ID = 1
GEMMA4_TURN_END_TOKEN_ID = 106

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_TOP_K_GENES = 1000
DEFAULT_CONCURRENCY = 2
# A full 8,192-token perturbation takes ~7-9 minutes on M4 MLX or L4 vLLM.
DEFAULT_REQUEST_TIMEOUT_S = 1800.0

# All 13 pretrained ExpressionDecoders bundled in google/cellgemma-e4b
DATASET_REGISTRY: dict[str, dict[str, str]] = {
    # Small-molecule chemical screens
    "tahoe": {
        "modality": "small_molecule",
        "label": "Tahoe-100M",
        "description": "High-throughput single-cell cancer line drug screen across broad doses.",
        "expression_scale": "ln_cp1543",
        "scale_formula": "ln(1 + CP_1543)",
    },
    "l1000": {
        "modality": "small_molecule",
        "label": "LINCS L1000",
        "description": "High-throughput bulk chemical screen across human cancer cell lines.",
        "expression_scale": "bulk_l1000_reference_required",
        "scale_formula": "release-specific L1000 bulk scale",
    },
    "emeraldbay": {
        "modality": "small_molecule",
        "label": "EmeraldBay",
        "description": "Single-cell cancer pharmacology screen for targeted drugs and combinations.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
    "sciplex": {
        "modality": "small_molecule",
        "label": "SciPlex 3",
        "description": "Single-cell chemical screen across A549, K562, and MCF7 cell lines.",
        "expression_scale": "ln_cp1063",
        "scale_formula": "ln(1 + CP_1063)",
    },
    # CRISPR genetic perturbation screens
    "hepg2": {
        "modality": "crispr",
        "crispr_direction": "knockdown",
        "label": "Nadig/Replogle HepG2",
        "description": "Genome-scale single-cell CRISPRi knockdown screen in HepG2 cells.",
        "expression_scale": "ln_cp12142",
        "scale_formula": "ln(1 + CP_12142)",
    },
    "jurkat": {
        "modality": "crispr",
        "crispr_direction": "knockdown",
        "label": "Nadig/Replogle Jurkat",
        "description": "Genome-scale single-cell CRISPRi knockdown screen in Jurkat T-cells.",
        "expression_scale": "ln_cp12142",
        "scale_formula": "ln(1 + CP_12142)",
    },
    "k562": {
        "modality": "crispr",
        "crispr_direction": "knockdown",
        "label": "Nadig/Replogle K562",
        "description": "Genome-scale single-cell CRISPRi knockdown screen in K562 cells.",
        "expression_scale": "ln_cp12142",
        "scale_formula": "ln(1 + CP_12142)",
    },
    "rpe1": {
        "modality": "crispr",
        "crispr_direction": "knockdown",
        "label": "Nadig/Replogle RPE1",
        "description": "Genome-scale single-cell CRISPRi knockdown screen in RPE1 cells.",
        "expression_scale": "ln_cp12142",
        "scale_formula": "ln(1 + CP_12142)",
    },
    "vcc": {
        "modality": "crispr",
        "crispr_direction": "knockdown",
        "label": "Virtual Cell Challenge (VCC)",
        "description": "Single-cell CRISPR knockdown screen in human embryonic stem cells.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
    "norman": {
        "modality": "crispr",
        "crispr_direction": "activation",
        "label": "Norman Combinatorial CRISPRa",
        "description": "Single and pairwise CRISPR activation Perturb-seq screen in K562 cells.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
    # Cytokine & clinical cohorts
    "parse": {
        "modality": "cytokine",
        "label": "Parse 10M PBMC",
        "description": "Combinatorial single-cell PBMC screen across donors and cytokine panels.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
    "dong": {
        "modality": "cytokine",
        "label": "Dong PBMC",
        "description": "Single-cell PBMC subpopulation screen under single/combinatorial cytokines.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
    "tisch": {
        "modality": "clinical",
        "label": "TISCH2 Clinical Cohorts",
        "description": "Patient tumor microenvironment single-cell clinical therapy cohorts.",
        "expression_scale": "ln_cp_scrna",
        "scale_formula": "ln(1 + CP_assay)",
    },
}

# Gemma 4 E4B weight path patterns that MUST stay in higher precision (bf16 / unquantized)
# to prevent Per-Layer Embedding (PLE) quantization collapse on Apple MLX.
PLE_PROTECTED_PATTERNS: tuple[str, ...] = (
    "embed_tokens",
    "embed_tokens_per_layer",
    "per_layer_model_projection",
    "per_layer_projection",
    "per_layer_input_gate",
    "per_layer_projection_norm",
    "lm_head",
)

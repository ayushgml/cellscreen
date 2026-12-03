"""Pydantic v2 schemas for CellScreen stateless run manifests, perturbations, and results."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from cellscreen.constants import (
    CURRENT_MANIFEST_SCHEMA_VERSION,
    DEFAULT_HF_MODEL_ID,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    DEFAULT_TEMPERATURE,
    CollisionPolicy,
    CrisprDirection,
    CrisprDirectionMode,
    ParseMode,
    PromptSortMode,
    ProvenanceStatus,
)

Modality = Literal[
    "small_molecule",
    "crispr",
    "cytokine",
    "clinical",
    "combinatorial",
    "raw",
]


class PerturbationComponent(BaseModel):
    """Single perturbation entry (also used inside combinatorial perturbations)."""

    modality: Literal["small_molecule", "crispr", "cytokine", "clinical", "raw"]
    # Small molecule fields
    drug_name: str | None = None
    smiles: str | None = None
    concentration: str | None = None
    # Genetic knockdown / activation / cytokine fields
    gene: str | None = None
    kg_sentence: str | None = None
    direction: CrisprDirection | None = None
    # Clinical treatment plain-text name
    treatment: str | None = None
    # Raw preformatted perturbation text escape hatch
    raw_text: str | None = None

    @model_validator(mode="after")
    def _validate_modality_fields(self) -> PerturbationComponent:
        if self.modality == "small_molecule":
            if not (self.drug_name and self.smiles and self.concentration):
                raise ValueError(
                    "small_molecule perturbation requires drug_name, smiles, and concentration"
                )
        elif self.modality in ("crispr", "cytokine"):
            if not (self.gene or self.kg_sentence):
                raise ValueError(
                    f"{self.modality} perturbation requires gene (or explicit kg_sentence)"
                )
        elif self.modality == "clinical":
            if not self.treatment:
                raise ValueError("clinical perturbation requires treatment")
        elif self.modality == "raw" and not self.raw_text:
            raise ValueError("raw perturbation requires raw_text")
        return self


class PerturbationSpec(BaseModel):
    """One screening condition to evaluate against CellGemma E4B."""

    item_id: str = ""
    label: str = Field(..., description="Human-readable display name for this screen entry")
    modality: Modality
    # Direct fields for single perturbations
    drug_name: str | None = None
    smiles: str | None = None
    concentration: str | None = None
    gene: str | None = None
    kg_sentence: str | None = None
    direction: CrisprDirection | None = None
    treatment: str | None = None
    raw_text: str | None = None
    # For combinatorial perturbations (e.g. dual CRISPR or drug + cytokine)
    components: list[PerturbationComponent] = Field(default_factory=list)
    # Optional override of control cell index for this item
    cell_idx: int | None = None
    # Arbitrary user tags / metadata (e.g. MoA, pathway, plate well)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_and_hash(self) -> PerturbationSpec:
        if self.modality == "combinatorial":
            if len(self.components) < 2:
                raise ValueError("combinatorial perturbation requires at least 2 components")
        else:
            # Validate via PerturbationComponent rules
            PerturbationComponent(
                modality=self.modality,
                drug_name=self.drug_name,
                smiles=self.smiles,
                concentration=self.concentration,
                gene=self.gene,
                kg_sentence=self.kg_sentence,
                direction=self.direction,
                treatment=self.treatment,
                raw_text=self.raw_text,
            )

        if not self.item_id:
            payload = self.model_dump(exclude={"item_id", "metadata"}, exclude_none=True)
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:12]
            slug = "".join(c if c.isalnum() else "-" for c in self.label.lower()).strip("-")[:24]
            self.item_id = f"{slug}-{digest}" if slug else f"item-{digest}"
        return self

    def as_components(self) -> list[PerturbationComponent]:
        if self.modality == "combinatorial":
            return self.components
        return [
            PerturbationComponent(
                modality=self.modality,
                drug_name=self.drug_name,
                smiles=self.smiles,
                concentration=self.concentration,
                gene=self.gene,
                kg_sentence=self.kg_sentence,
                direction=self.direction,
                treatment=self.treatment,
                raw_text=self.raw_text,
            )
        ]


class GenerationConfig(BaseModel):
    """Sampling parameters matching the CellGemma model card defaults."""

    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=16, le=16384)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=64, ge=0)
    seed: int | None = None


class RunManifest(BaseModel):
    """Stateless, immutable specification of a CellScreen run stored at manifest.json."""

    schema_version: str = CURRENT_MANIFEST_SCHEMA_VERSION
    run_id: str
    title: str = "CellScreen Perturbation Screen"
    notes: str = ""
    dataset: str = Field(..., description="One of the 13 pretrained CellGemma ExpressionDecoder datasets")
    cell_idx: int = Field(default=0, ge=0, description="Default control cell index in controls_sample.json")
    model_id: str = DEFAULT_HF_MODEL_ID
    server_url: str = f"http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}"
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    prompt_sort_mode: PromptSortMode | None = None
    parse_mode: ParseMode | None = None
    collision_policy: CollisionPolicy | None = None
    crispr_direction_mode: CrisprDirectionMode | None = None
    expected_genes_sha256: str | None = None
    perturbations: list[PerturbationSpec] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def effective_prompt_sort_mode(self) -> PromptSortMode:
        if self.prompt_sort_mode is not None:
            return self.prompt_sort_mode
        return "legacy_v1" if self.schema_version == "1.0" else "upstream_parity"

    def effective_parse_mode(self) -> ParseMode:
        if self.parse_mode is not None:
            return self.parse_mode
        return "legacy_dedup_v1" if self.schema_version == "1.0" else "upstream_repeats"

    def effective_collision_policy(self) -> CollisionPolicy:
        if self.collision_policy is not None:
            return self.collision_policy
        return "legacy_last_write" if self.schema_version == "1.0" else "first_occurrence"

    def effective_crispr_direction_mode(self) -> CrisprDirectionMode:
        if self.crispr_direction_mode is not None:
            return self.crispr_direction_mode
        return "legacy_knockdown_v1" if self.schema_version == "1.0" else "dataset_aware"


class GeneEffect(BaseModel):
    """One reconstructed differentially expressed gene entry."""

    gene: str
    direction: Literal["up", "down"]
    rank: int
    control_expr: float
    baseline_expr: float
    predicted_expr: float
    lfc: float
    residual_delta: float


class ScreenResultRecord(BaseModel):
    """One append-only line in results.jsonl."""

    item_id: str
    label: str
    modality: Modality
    dataset: str
    cell_idx: int
    status: Literal["ok", "error"]
    completed_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    perturbation_text: str = ""
    raw_text: str = ""
    up_genes: list[str] = Field(default_factory=list)
    down_genes: list[str] = Field(default_factory=list)
    top_up: list[GeneEffect] = Field(default_factory=list)
    top_down: list[GeneEffect] = Field(default_factory=list)
    n_up: int = 0
    n_down: int = 0
    max_abs_lfc: float = 0.0
    mean_abs_lfc: float = 0.0
    l2_lfc: float = 0.0
    max_abs_model_increment: float | None = None
    l2_model_increment: float | None = None
    vector_file: str | None = None
    vector_sha256: str | None = None
    provenance_status: ProvenanceStatus = "unknown"
    cell_line: str | None = None
    cell_line_id: str | None = None
    expression_scale: str | None = None
    parse_diagnostics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunStatusSummary(BaseModel):
    """Stateless progress snapshot computed purely from manifest.json + results.jsonl."""

    run_dir: str
    run_id: str
    title: str
    dataset: str
    total: int
    completed: int
    failed: int
    pending: int
    is_complete: bool
    report_exists: bool
    pending_ids: list[str] = Field(default_factory=list)
    failed_ids: list[str] = Field(default_factory=list)
    invalid_vector_ids: list[str] = Field(default_factory=list)

"""Pydantic data models for stateless CellScreen runs, perturbations, execution identity, and results."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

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

Modality = Literal["small_molecule", "crispr", "cytokine", "clinical", "raw", "combinatorial"]
ComponentModality = Literal["small_molecule", "crispr", "cytokine", "clinical", "raw"]

SAFE_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def validate_safe_item_id(item_id: str) -> str:
    """Validate that an item_id is filesystem-safe and cannot traverse directories or inject newlines."""
    if (
        not item_id
        or "/" in item_id
        or "\\" in item_id
        or ".." in item_id
        or "\x00" in item_id
        or "\n" in item_id
        or "\r" in item_id
    ):
        raise ValueError(f"Unsafe item_id '{item_id}': path separators, newlines, and '..' are forbidden.")
    if SAFE_ITEM_ID_RE.fullmatch(item_id) is None:
        raise ValueError(
            f"Invalid item_id '{item_id}': must match {SAFE_ITEM_ID_RE.pattern}."
        )
    return item_id


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "pert"


_MODALITY_ID_PREFIX: dict[str, str] = {
    "small_molecule": "sm",
    "crispr": "crispr",
    "cytokine": "cyto",
    "clinical": "clin",
    "combinatorial": "combo",
    "raw": "raw",
}


class GenerationConfig(BaseModel):
    """Sampling parameters matching the CellGemma model card defaults."""

    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=16, le=16384)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int | None = Field(default=64, ge=0)
    seed: int | None = None


class GenerationOverride(BaseModel):
    """Partial per-item generation overrides merged strictly over manifest.generation defaults."""

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_new_tokens: int | None = Field(default=None, ge=16, le=16384)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    disable_top_k: bool = False
    seed: int | None = None

    @model_validator(mode="after")
    def _normalize_explicit_top_k(self) -> GenerationOverride:
        # Handle BOTH typed `GenerationOverride(top_k=None)` AND dict/JSON round-trip identically:
        # explicit `top_k=None` without explicit `disable_top_k=False` sets `disable_top_k=True`.
        if self.top_k is not None:
            self.disable_top_k = False
        elif "top_k" in self.model_fields_set and "disable_top_k" not in self.model_fields_set:
            self.disable_top_k = True
        return self


class PerturbationComponent(BaseModel):
    """A single perturbation arm (used directly or combined inside a combinatorial spec)."""

    modality: ComponentModality
    drug_name: str | None = None
    smiles: str | None = None
    concentration: str | None = None
    gene: str | None = None
    direction: CrisprDirection | None = Field(
        default=None,
        description="CRISPR perturbation direction ('knockdown' or 'activation'); defaults by dataset",
    )
    kg_sentence: str | None = None
    treatment: str | None = None
    raw_text: str | None = None

    @model_validator(mode="after")
    def _validate_fields(self) -> PerturbationComponent:
        if self.modality == "small_molecule":
            if not (self.drug_name and self.smiles and self.concentration):
                raise ValueError(
                    "small_molecule perturbation requires drug_name, smiles, and concentration"
                )
        elif self.modality == "crispr":
            if not (self.gene or self.kg_sentence):
                raise ValueError("crispr perturbation requires gene (or explicit kg_sentence)")
        elif self.modality == "cytokine" and not (self.gene or self.kg_sentence):
            raise ValueError("cytokine perturbation requires gene (or explicit kg_sentence)")
        elif self.modality == "clinical" and not self.treatment:
            raise ValueError("clinical perturbation requires treatment")
        elif self.modality == "raw" and not self.raw_text:
            raise ValueError("raw perturbation requires raw_text")
        return self


class PerturbationSpec(BaseModel):
    """One perturbation candidate in a screen manifest.

    Condition + sampling slot identity (`item_id`) hashes the resolved biological condition and
    sampling slot (`dataset`, resolved `cell_idx`, `control_digest`, ordered components, resolved
    `seed`, `replicate_tag`) while excluding backend/checkpoint (`model_id`, `quant_recipe`,
    `server_url`) and execution flags so hybrid Mac-MLX <-> GPU-vLLM resume preserves `item_id`.
    """

    item_id: str = ""
    label: str
    modality: Modality
    # Single-component convenience fields
    drug_name: str | None = None
    smiles: str | None = None
    concentration: str | None = None
    gene: str | None = None
    direction: CrisprDirection | None = None
    kg_sentence: str | None = None
    treatment: str | None = None
    raw_text: str | None = None
    # Combinatorial perturbations (drug+drug, crispr+crispr, drug+cytokine, ...)
    components: list[PerturbationComponent] = Field(default_factory=list)
    # Optional per-item overrides & sampling slot identity
    cell_idx: int | None = None
    control_digest: str | None = None
    seed: int | None = None
    replicate_tag: str | None = None
    generation: GenerationOverride | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Persisted in JSON so reload preserves whether item_id was caller-supplied vs auto-generated
    item_id_user_supplied: bool = False
    item_id_provenance_explicit: bool = Field(default=False, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _track_user_supplied_id(cls, data: Any) -> Any:
        if isinstance(data, dict):
            copied = dict(data)
            if "item_id_user_supplied" not in copied:
                copied["item_id_user_supplied"] = bool(copied.get("item_id"))
                copied["item_id_provenance_explicit"] = False
            else:
                copied["item_id_provenance_explicit"] = True
            return copied
        return data

    def _legacy_head_auto_id(self) -> str:
        """Exact legacy HEAD PerturbationSpec auto-ID (HEAD fields only + recursive exclude_none + unicode slug)."""
        payload = self.model_dump(
            exclude={
                "item_id",
                "metadata",
                "generation",
                "control_digest",
                "seed",
                "replicate_tag",
                "item_id_user_supplied",
                "item_id_provenance_explicit",
            },
            exclude_none=True,
        )
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        slug = "".join(c if c.isalnum() else "-" for c in self.label.lower()).strip("-")[:24]
        return f"{slug}-{digest}" if slug else f"item-{digest}"

    def _standalone_auto_id(self) -> str:
        # Display-label-independent auto ID so display renames never alter condition item_id
        payload = self.model_dump(
            exclude={
                "item_id",
                "label",
                "metadata",
                "generation",
                "item_id_user_supplied",
                "item_id_provenance_explicit",
            },
            exclude_none=True,
        )
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        prefix = _MODALITY_ID_PREFIX.get(self.modality, "pert")
        return f"{prefix}-{digest}"

    @field_validator("generation", mode="before")
    @classmethod
    def _coerce_generation_override(cls, value: Any) -> Any:
        """Accept GenerationConfig or dict and keep ONLY explicitly provided override fields."""
        if value is None or isinstance(value, GenerationOverride):
            return value
        if isinstance(value, GenerationConfig):
            data: dict[str, Any] = {}
            for field_name in value.model_fields_set:
                fval = getattr(value, field_name)
                if field_name == "top_k" and fval is None:
                    data["disable_top_k"] = True
                else:
                    data[field_name] = fval
            return GenerationOverride(**data)
        if isinstance(value, dict):
            data = dict(value)
            # Only interpret top_k=None as explicit disable when disable_top_k was not serialized
            if "top_k" in data and data["top_k"] is None and "disable_top_k" not in data:
                data["disable_top_k"] = True
            return GenerationOverride(**data)
        return value

    @model_validator(mode="after")
    def _validate_and_hash(self) -> PerturbationSpec:
        if self.modality == "combinatorial":
            if len(self.components) < 2:
                raise ValueError("combinatorial perturbation requires at least 2 components")
        else:
            PerturbationComponent(
                modality=self.modality,
                drug_name=self.drug_name,
                smiles=self.smiles,
                concentration=self.concentration,
                gene=self.gene,
                direction=self.direction,
                kg_sentence=self.kg_sentence,
                treatment=self.treatment,
                raw_text=self.raw_text,
            )

        if self.item_id:
            # Before applying SAFE_ITEM_ID_RE, recognize legacy HEAD-generated auto IDs
            # (including Unicode labels, multi-dash slugs, and multi-component specs) when
            # item_id_user_supplied was absent from the serialized payload.
            if not self.item_id_provenance_explicit and self.item_id in (
                self._legacy_head_auto_id(),
                self._standalone_auto_id(),
            ):
                self.item_id_user_supplied = False
                # Replace only non-ASCII/unsafe legacy Unicode IDs here; keep ASCII legacy IDs
                # intact so v1.0 manifests preserve historical IDs while v1.1 manifests recompute
                # them from condition_sha256 in RunManifest._finalize_ids_and_validate_unique.
                if SAFE_ITEM_ID_RE.fullmatch(self.item_id) is None:
                    self.item_id = self._standalone_auto_id()
            validate_safe_item_id(self.item_id)
        else:
            self.item_id = self._standalone_auto_id()
            self.item_id_user_supplied = False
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
                direction=self.direction,
                kg_sentence=self.kg_sentence,
                treatment=self.treatment,
                raw_text=self.raw_text,
            )
        ]


def compute_condition_digest(manifest: RunManifest, spec: PerturbationSpec) -> str:
    """Canonical SHA-256 of biological condition + sampling slot (excluding backend/execution flags)."""
    eff_cell_idx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
    eff_seed = (
        spec.seed
        if spec.seed is not None
        else (
            spec.generation.seed
            if (spec.generation is not None and spec.generation.seed is not None)
            else manifest.generation.seed
        )
    )
    comps = [c.model_dump(exclude_none=True) for c in spec.as_components()]
    payload: dict[str, Any] = {
        "dataset": manifest.dataset,
        "cell_idx": eff_cell_idx,
        "control_digest": spec.control_digest or manifest.control_pack_sha256,
        "modality": spec.modality,
        "components": comps,
        "seed": eff_seed,
        "replicate_tag": spec.replicate_tag,
    }
    raw_exp = (spec.metadata or {}).get("exposure_hours")
    if raw_exp is not None:
        if isinstance(raw_exp, bool):
            raise ValueError("metadata.exposure_hours must be a finite non-negative number, not bool.")
        try:
            exp_val = float(raw_exp)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata.exposure_hours must be a finite non-negative number, got {raw_exp!r}.") from exc
        if not math.isfinite(exp_val) or exp_val < 0.0:
            raise ValueError(f"metadata.exposure_hours must be finite and >= 0, got {exp_val!r}.")
        payload["exposure_hours"] = exp_val
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunManifest(BaseModel):
    """Stateless, immutable specification of a CellScreen run stored at manifest.json."""

    schema_version: str = CURRENT_MANIFEST_SCHEMA_VERSION
    run_id: str
    title: str = "CellScreen Perturbation Screen"
    notes: str = ""
    dataset: str = Field(..., description="One of the 13 pretrained CellGemma ExpressionDecoder datasets")
    cell_idx: int = Field(default=0, ge=0, description="Default control cell index in controls_sample.json")
    model_id: str = DEFAULT_HF_MODEL_ID
    asset_repo_id: str | None = Field(
        default=None,
        description=(
            "Source repository/directory for auxiliary CellGemma assets (decoders, controls, KG). "
            "Defaults to google/cellgemma-e4b when model_id is a local quantized checkpoint."
        ),
    )
    quant_recipe: str | None = None
    asset_revision: str | None = None
    server_url: str = f"http://{DEFAULT_SERVER_HOST}:{DEFAULT_SERVER_PORT}"
    send_top_k: bool = True
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    prompt_sort_mode: PromptSortMode | None = None
    parse_mode: ParseMode | None = None
    collision_policy: CollisionPolicy | None = None
    crispr_direction_mode: CrisprDirectionMode | None = None
    expected_genes_sha256: str | None = None
    control_pack_sha256: str | None = None
    controls_pack_file: str | None = Field(
        default=None,
        description="Run-relative path to portable custom controls pack (e.g. 'controls_pack.json').",
    )
    control_qualification_status: Literal[
        "scale_validated", "reference_unavailable", "builtin_hf"
    ] | None = None
    allow_unvalidated_reference: bool = False
    perturbations: list[PerturbationSpec] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def effective_asset_repo_id(self) -> str:
        """Resolve the auxiliary asset source separately from the served checkpoint model_id.

        - If `asset_repo_id` is explicitly set, always use it.
        - If `model_id` points to a local quantized checkpoint directory that lacks `decoders/`
          and `controls_sample.json`, fall back to `google/cellgemma-e4b`.
        - Otherwise preserve `model_id` so existing manifests pointing to custom HF repositories
          keep their custom auxiliary asset source.
        """
        from pathlib import Path

        if self.asset_repo_id:
            return self.asset_repo_id
        local_dir = Path(self.model_id).expanduser()
        if local_dir.is_dir():
            if (local_dir / "decoders").is_dir() or (local_dir / "controls_sample.json").is_file():
                return self.model_id
            return DEFAULT_HF_MODEL_ID
        return self.model_id

    @model_validator(mode="after")
    def _finalize_ids_and_validate_unique(self) -> RunManifest:
        if self.controls_pack_file and not self.control_pack_sha256:
            raise ValueError(
                "Manifest declaring controls_pack_file must also pin control_pack_sha256."
            )
        seen: set[str] = set()
        dups: list[str] = []
        finalized: list[PerturbationSpec] = []
        for spec in self.perturbations:
            if self.schema_version != "1.0" and not spec.item_id_user_supplied:
                cond_digest = compute_condition_digest(self, spec)[:12]
                prefix = _MODALITY_ID_PREFIX.get(spec.modality, "pert")
                resolved_id = f"{prefix}-{cond_digest}"
                # Copy per manifest so reusing one PerturbationSpec across manifests never mutates it
                spec = spec.model_copy(
                    update={"item_id": resolved_id, "item_id_user_supplied": False}
                )
            validate_safe_item_id(spec.item_id)
            if spec.item_id in seen:
                dups.append(spec.item_id)
            seen.add(spec.item_id)
            finalized.append(spec)
        if dups:
            raise ValueError(
                f"Duplicate item_id(s) in manifest.perturbations: {', '.join(sorted(set(dups)))}"
            )
        self.perturbations = finalized
        return self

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

    def effective_generation_for(self, spec: PerturbationSpec) -> GenerationConfig:
        """Merge ONLY explicitly supplied per-item generation overrides over manifest defaults."""
        merged = self.generation.model_dump()
        if spec.generation is not None:
            ov = spec.generation
            if ov.temperature is not None:
                merged["temperature"] = ov.temperature
            if ov.max_new_tokens is not None:
                merged["max_new_tokens"] = ov.max_new_tokens
            if ov.top_p is not None:
                merged["top_p"] = ov.top_p
            if ov.disable_top_k:
                merged["top_k"] = None
            elif ov.top_k is not None:
                merged["top_k"] = ov.top_k
            if ov.seed is not None:
                merged["seed"] = ov.seed
        if spec.seed is not None:
            merged["seed"] = spec.seed
        if not self.send_top_k:
            merged["top_k"] = None
        return GenerationConfig(**merged)


def compute_config_fingerprint(
    manifest: RunManifest,
    spec: PerturbationSpec | None = None,
) -> str:
    """Deterministic SHA-256 over manifest+item execution & condition settings (weight-free)."""
    eff_gen = manifest.effective_generation_for(spec) if spec is not None else manifest.generation
    eff_top_k = eff_gen.top_k if manifest.send_top_k else None
    payload = {
        "schema_version": manifest.schema_version,
        "dataset": manifest.dataset,
        "model_id": manifest.model_id,
        "asset_repo_id": manifest.effective_asset_repo_id(),
        "quant_recipe": manifest.quant_recipe,
        "asset_revision": manifest.asset_revision,
        "prompt_sort_mode": manifest.effective_prompt_sort_mode(),
        "parse_mode": manifest.effective_parse_mode(),
        "collision_policy": manifest.effective_collision_policy(),
        "crispr_direction_mode": manifest.effective_crispr_direction_mode(),
        "max_new_tokens": eff_gen.max_new_tokens,
        "temperature": eff_gen.temperature,
        "top_p": eff_gen.top_p,
        "top_k": eff_top_k,
        "seed": eff_gen.seed,
        "condition_sha256": compute_condition_digest(manifest, spec) if spec is not None else None,
        "control_pack_sha256": manifest.control_pack_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_execution_fingerprint(
    manifest: RunManifest,
    spec: PerturbationSpec | None = None,
    *,
    decoder_sha256: str | None = None,
    mean_delta_sha256: str | None = None,
    control_sha256: str | None = None,
    tokenizer_sha256: str | None = None,
    asset_revision: str | None = None,
) -> str:
    """Compute a deterministic execution/analysis fingerprint separated from condition `item_id`.

    Captures prompt/parser/collision/direction modes, effective generation parameters
    (including `max_new_tokens`, `temperature`, `top_p`, `top_k`, `seed`), canonical condition,
    checkpoint/quantization identity, and decoder/mean-delta/tokenizer/control digests.
    """
    eff_gen = manifest.effective_generation_for(spec) if spec is not None else manifest.generation
    eff_top_k = eff_gen.top_k if manifest.send_top_k else None
    payload = {
        "schema_version": manifest.schema_version,
        "dataset": manifest.dataset,
        "model_id": manifest.model_id,
        "asset_repo_id": manifest.effective_asset_repo_id(),
        "quant_recipe": manifest.quant_recipe,
        "asset_revision": asset_revision if asset_revision is not None else manifest.asset_revision,
        "prompt_sort_mode": manifest.effective_prompt_sort_mode(),
        "parse_mode": manifest.effective_parse_mode(),
        "collision_policy": manifest.effective_collision_policy(),
        "crispr_direction_mode": manifest.effective_crispr_direction_mode(),
        "max_new_tokens": eff_gen.max_new_tokens,
        "temperature": eff_gen.temperature,
        "top_p": eff_gen.top_p,
        "top_k": eff_top_k,
        "seed": eff_gen.seed,
        "condition_sha256": compute_condition_digest(manifest, spec) if spec is not None else None,
        "decoder_sha256": decoder_sha256,
        "mean_delta_sha256": mean_delta_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "control_sha256": control_sha256 or (spec.control_digest if spec is not None else None),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    at_token_cap: bool | None = None
    server_model: str | None = None
    server_backend: str | None = None
    checkpoint_sha256: str | None = None
    effective_seed: int | None = None
    effective_max_tokens: int | None = None
    effective_temperature: float | None = None
    effective_top_p: float | None = None
    effective_top_k: int | None = None
    parse_mode: str | None = None
    collision_policy: str | None = None
    condition_sha256: str | None = None
    execution_fingerprint: str | None = None
    config_fingerprint: str | None = None
    prompt_sha256: str | None = None
    control_sha256: str | None = None
    gene_order_sha256: str | None = None
    raw_completion_sha256: str | None = None
    decoder_sha256: str | None = None
    mean_delta_sha256: str | None = None
    tokenizer_sha256: str | None = None
    asset_revision: str | None = None
    # Boundary-separated client & server telemetry (None when unavailable, e.g. vLLM/OpenAI)
    server_latency_ms: float | None = None
    server_lock_wait_ms: float | None = None
    server_service_ms: float | None = None
    server_prompt_tps: float | None = None
    server_generation_tps: float | None = None
    server_peak_memory_gb: float | None = None
    client_semaphore_wait_ms: float | None = None
    http_attempt_latencies_ms: list[float] = Field(default_factory=list)
    http_attempts: int = 0
    decode_and_write_ms: float | None = None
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
    mixed_provenance: bool = False
    execution_fingerprints: list[str] = Field(default_factory=list)

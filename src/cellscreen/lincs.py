"""Offline matching against measured landmark genes in SigCom LINCS signatures."""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cellscreen.analytics import (
    _resolve_spec_dose_um,
    _validate_exposure_hours,
    normalize_dose_to_um,
    parse_concentration_string,
)
from cellscreen.eval import average_ranks
from cellscreen.evidence import cell_key, compound_identity, compound_key
from cellscreen.store import RunStore, compute_file_sha256

_DIGEST = r"^[0-9a-f]{64}$"
_HOURS = re.compile(r"(\d+(?:\.\d+)?)\s*h(?:ours?)?", re.IGNORECASE)


class LincsProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    id: str = Field(min_length=1)
    signature_id: str = Field(min_length=1)
    compound: str = Field(min_length=1)
    pubchem_id: int | None = Field(default=None, gt=0)
    cell_line: str = Field(min_length=1)
    dose_um: float = Field(gt=0)
    exposure_hours: float = Field(gt=0)
    source_url: str | None = None
    input_sha256: str = Field(pattern=_DIGEST)
    metadata_hash_matches: bool | None = None
    values: list[float]

    @model_validator(mode="after")
    def validate_compound_identity(self) -> LincsProfile:
        declared_id = f"pubchem:{self.pubchem_id}" if self.pubchem_id is not None else None
        compound_identity(self.compound, declared_id)
        return self


class LincsReference(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source: Literal["sigcom-lincs"] = "sigcom-lincs"
    schema_version: Literal["1.0"] = "1.0"
    release: str = Field(min_length=1)
    metadata_sha256: str = Field(pattern=_DIGEST)
    landmarks_sha256: str = Field(pattern=_DIGEST)
    genes: list[str] = Field(min_length=3)
    profiles: list[LincsProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_axis(self) -> LincsReference:
        if self.genes != sorted({symbol.upper() for symbol in self.genes}) or "" in self.genes:
            raise ValueError("LINCS genes must be unique uppercase symbols in sorted order.")
        ids = {profile.id for profile in self.profiles}
        if len(ids) != len(self.profiles):
            raise ValueError("Duplicate LINCS signature IDs.")
        if any(len(profile.values) != len(self.genes) for profile in self.profiles):
            raise ValueError("LINCS signature values must match the shared landmark gene axis.")
        return self


def _landmarks(path: Path) -> set[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as fh:
        records = csv.DictReader(fh, delimiter="\t")
        if not {"pr_gene_symbol", "pr_is_lm"}.issubset(records.fieldnames or []):
            raise ValueError("LINCS gene annotations need pr_gene_symbol and pr_is_lm.")
        return {
            row["pr_gene_symbol"].strip().upper()
            for row in records if row["pr_is_lm"].strip() == "1" and row["pr_gene_symbol"].strip()
        }


def _read_coefficients(path: Path, landmarks: set[str]) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        records = csv.DictReader(fh, delimiter="\t")
        if not {"symbol", "CD-coefficient"}.issubset(records.fieldnames or []):
            raise ValueError(f"{path.name} needs symbol and CD-coefficient columns.")
        values: dict[str, float] = {}
        duplicates = set()
        for row in records:
            gene = row["symbol"].strip().upper()
            if gene not in landmarks:
                continue
            value = float(row["CD-coefficient"])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite LINCS coefficient for {gene} in {path.name}.")
            if gene in values:
                duplicates.add(gene)
            values[gene] = value
    return {gene: value for gene, value in values.items() if gene not in duplicates}


def import_sigcom(
    metadata: Path, signatures_dir: Path, landmarks: Path, *, release: str,
) -> LincsReference:
    """Import SigCom metadata and local characteristic-direction TSV exports."""
    rows = json.loads(metadata.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("SigCom metadata must be a nonempty JSON array of signature records.")
    landmark_symbols = _landmarks(landmarks)
    root = signatures_dir.resolve()
    intersection = set(landmark_symbols)
    pending = []
    for entry in rows:
        meta = entry["meta"]
        if meta.get("pert_type") != "Chemical" or meta.get("data_level") != 5:
            raise ValueError("Only Level 5 SigCom chemical perturbation signatures are supported.")
        filename = meta["filename"]
        src = (root / filename).resolve()
        if Path(filename).name != filename or not src.is_relative_to(root) or src.suffix != ".tsv":
            raise ValueError(f"Invalid SigCom signature filename: {filename!r}.")
        dose = parse_concentration_string(meta["pert_dose"])
        hours = _HOURS.fullmatch(meta["pert_time"].strip())
        if dose is None or hours is None:
            raise ValueError(f"Missing or invalid dose/exposure for LINCS signature {entry['id']}.")
        values = _read_coefficients(src, landmark_symbols)
        intersection.intersection_update(values)
        sha256 = compute_file_sha256(src)
        pubchem_text = str(meta.get("pubchem_id") or "").strip()
        pending.append(({
            "id": entry["id"], "signature_id": meta["cmap_id"],
            "compound": meta["pert_name"], "cell_line": meta["cell_line"],
            "pubchem_id": (int(pubchem_text) or None) if pubchem_text.isdecimal() else None,
            "dose_um": normalize_dose_to_um(*dose), "exposure_hours": float(hours.group(1)),
            "source_url": meta.get("persistent_id"), "input_sha256": sha256,
            "metadata_hash_matches": sha256 == meta["sha256"] if meta.get("sha256") else None,
        }, values))
    genes = sorted(intersection)
    return LincsReference(
        release=release, metadata_sha256=compute_file_sha256(metadata),
        landmarks_sha256=compute_file_sha256(landmarks), genes=genes,
        profiles=[
            LincsProfile(**row, values=[values[gene] for gene in genes])
            for row, values in pending
        ],
    )


def _unit_ranks(values: np.ndarray) -> np.ndarray | None:
    ranks = average_ranks(values)
    centered = ranks - ranks.mean()
    norm = np.linalg.norm(centered)
    return centered / norm if norm else None


def _compound_keys(name: str, declared_id: str | None) -> set[str]:
    return {compound_key(name), compound_identity(name, declared_id)}


def rank_lincs(
    reference: LincsReference, query: dict[str, float], *,
    compound: str | None = None, compound_id: str | None = None,
    cell_line: str | None = None, cell_line_name: str | None = None,
    same_cell_line: bool = False,
    min_genes: int = 50, limit: int = 20,
) -> dict[str, Any]:
    """Rank signatures on one shared set of directly measured landmark genes."""
    query_keys = {cell_key(value) for value in (cell_line, cell_line_name) if value}
    if len({key for key in query_keys if key.startswith("CVCL_")}) > 1:
        raise ValueError("Conflicting query cell line identities for LINCS matching.")
    if same_cell_line and not query_keys:
        raise ValueError("Same-cell-line LINCS matching requires a known query cell line.")
    query_compounds = _compound_keys(compound, compound_id) if compound else set()
    indices = [i for i, gene in enumerate(reference.genes) if gene in query]
    if len(indices) < min_genes:
        raise ValueError(f"Only {len(indices)} shared measured landmark genes. Need {min_genes}.")
    query_values = np.asarray([query[reference.genes[i]] for i in indices], dtype=np.float64)
    if not np.isfinite(query_values).all():
        raise ValueError("The query must contain finite gene changes.")
    query_ranks = _unit_ranks(query_values)
    if query_ranks is None:
        raise ValueError("A constant query has no rank ordering for LINCS matching.")
    scores: list[tuple[float, LincsProfile]] = []
    skipped = 0
    for profile in reference.profiles:
        profile_id = f"pubchem:{profile.pubchem_id}" if profile.pubchem_id is not None else None
        if query_compounds & _compound_keys(profile.compound, profile_id):
            continue
        if same_cell_line and cell_key(profile.cell_line) not in query_keys:
            continue
        ranks = _unit_ranks(np.asarray(profile.values, dtype=np.float64)[indices])
        if ranks is None:
            skipped += 1
            continue
        scores.append((float(np.clip(query_ranks @ ranks, -1, 1)), profile))
    scores.sort(key=lambda pair: (-pair[0], pair[1].id))
    hits = []
    for score, profile in scores[:limit]:
        values = np.asarray(profile.values, dtype=np.float64)[indices]
        ranks = _unit_ranks(values)
        assert ranks is not None
        contributions = query_ranks * ranks
        order = sorted(
            range(len(indices)), key=lambda i: (-abs(contributions[i]), reference.genes[indices[i]]),
        )
        hits.append({
            **profile.model_dump(exclude={"values"}),
            "same_cell_line": cell_key(profile.cell_line) in query_keys if query_keys else None,
            "spearman": score,
            "genes": [
                {"symbol": reference.genes[indices[i]], "query_change": float(query_values[i]),
                 "lincs_coefficient": float(values[i]), "contribution": float(contributions[i])}
                for i in order[:10]
            ],
        })
    return {
        "source": reference.source, "release": reference.release, "metric": "spearman",
        "shared_measured_genes": len(indices), "ranked_profiles": len(scores),
        "skipped_constant_profiles": skipped, "hits": hits,
    }


def match_lincs_run(
    store: RunStore, reference: LincsReference, item_id: str, *,
    same_cell_line: bool = False, min_genes: int = 50, limit: int = 20,
    allow_mixed_provenance: bool = False,
) -> dict[str, Any]:
    """Match one verified predicted-minus-control vector to measured signatures."""
    with store.acquire_lock():
        manifest = store.load_manifest()
        spec = next((item for item in manifest.perturbations if item.item_id == item_id), None)
        if spec is None or spec.modality != "small_molecule" or not spec.drug_name:
            raise ValueError(f"Choose the item ID of a small-molecule treatment in the run: {item_id}.")
        record = store.load_latest_results(
            require_valid_vectors=False, allow_mixed_provenance=allow_mixed_provenance,
        ).get(item_id)
        if record is None or record.status != "ok":
            raise ValueError(f"No completed prediction for {item_id}.")
        control_cells = store.load_controls_pack_cells(manifest)
        control = control_cells.get(record.cell_idx) if control_cells is not None else None
        if control_cells is not None and control is None:
            raise ValueError(f"Missing control cell {record.cell_idx} in controls pack for {item_id}.")
        verdict, vectors = store.load_and_validate_record_vectors(
            record, require_sha256=manifest.schema_version != "1.0",
        )
        if not verdict.is_valid or vectors is None:
            raise ValueError(f"No verified prediction vectors for {item_id}.")
        control_id = control.cell_line_id if control is not None else None
        control_name = control.cell_line if control is not None else None
        query_id = control_id or record.cell_line_id
        query_name = record.cell_line or control_name
        identities = {
            cell_key(value) for value in (record.cell_line_id, record.cell_line, control_id, control_name)
            if value
        }
        if len({key for key in identities if key.startswith("CVCL_")}) > 1:
            raise ValueError(f"Conflicting recorded and control cell lines for {item_id}.")
        if control_id and record.cell_line_id and cell_key(control_id) != cell_key(record.cell_line_id):
            raise ValueError(f"Conflicting recorded and control cell line IDs for {item_id}.")
        genes = vectors["genes"]
        changes = vectors["predicted_expr"].astype(np.float64) - vectors["ctrl_expr"]
        measured_genes = {gene.strip().upper() for gene in genes}
        if control is not None and control.measured_mask is not None:
            measured_genes = {
                gene.strip().upper()
                for gene, measured in zip(control.genes, control.measured_mask, strict=True)
                if measured
            }
        query = {
            gene.strip().upper(): float(change)
            for gene, change in zip(genes, changes, strict=True)
            if gene.strip().upper() in measured_genes
        }
        dose = _resolve_spec_dose_um(spec)
        exposure = _validate_exposure_hours(spec.metadata.get("exposure_hours"))
    compound_id = spec.metadata.get("compound_id")
    scores = rank_lincs(
        reference, query, compound=spec.drug_name, compound_id=str(compound_id) if compound_id else None,
        cell_line=query_id, cell_line_name=query_name,
        same_cell_line=same_cell_line, min_genes=min_genes, limit=limit,
    )
    return {
        "mode": "lincs", "query": {
            "run_id": manifest.run_id, "item_id": item_id, "compound": spec.drug_name,
            "compound_id": compound_id,
            "cell_line": query_id or query_name, "cell_line_name": query_name,
            "contrast": "predicted_minus_control",
            "dose_um": dose, "exposure_hours": exposure,
            "vector_sha256": record.vector_sha256, "finish_reason": record.finish_reason,
        },
        **scores,
    }

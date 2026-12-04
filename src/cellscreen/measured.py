"""Build comparable RNA contrasts from a lab's AnnData export."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cellscreen.analytics import normalize_dose_to_um
from cellscreen.controls import ASSAY_SCALE_CONTRACTS
from cellscreen.evidence import EvidencePack, MeasuredProfile, cell_key, compound_key
from cellscreen.priors import HGNCResolver
from cellscreen.store import compute_file_sha256


class MeasurementColumns(BaseModel):
    model_config = ConfigDict(extra="forbid")

    treatment: str
    cell_line: str
    dose: str
    exposure_hours: str
    replicate: str


class MeasurementMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    matrix: str
    input_scale: str
    columns: MeasurementColumns
    dose_unit: str
    vehicle: str = Field(min_length=1)
    gene_column: str | None = None
    gene_namespace: Literal["symbol", "hgnc"] = "symbol"


def normalize_groups(
    matrix: Any, rows: list[int], k: int, target_sum: float, *, seed: int = 42,
) -> np.ndarray:
    """Average fixed-size, independently normalized pseudobulks from one preparation."""
    order = np.random.default_rng(seed).permutation(sorted(rows))
    groups = len(rows) // k
    if not groups:
        raise ValueError(f"Each preparation arm needs at least {k} nonempty count rows.")
    # Chunk by pseudobulk so a sparse AnnData input never requires a full dense count matrix.
    agg = np.zeros(matrix.shape[1], np.float64)
    for idx in range(groups):
        selection = np.sort(order[idx * k:(idx + 1) * k])
        block = matrix[selection]
        block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
        if not np.all(np.isfinite(block) & (block >= 0) & (block == np.floor(block))):
            raise ValueError("Raw counts must be finite nonnegative integers.")
        counts = np.asarray(block.sum(axis=0), dtype=np.float64)
        total = counts.sum()
        if total <= 0:
            raise ValueError("A raw pseudobulk has zero library size.")
        agg += np.log1p(target_sum * counts / total)
    return agg / groups


def _average_measured(matrix: Any, rows: list[int]) -> np.ndarray:
    total = np.zeros(matrix.shape[1], dtype=np.float64)
    for offset in range(0, len(rows), 256):
        part = matrix[rows[offset:offset + 256]]
        part = part.toarray() if hasattr(part, "toarray") else np.asarray(part)
        if not np.all(np.isfinite(part) & (part >= 0)):
            raise ValueError("Normalized expression must be finite and nonnegative.")
        total += np.sum(part, axis=0, dtype=np.float64)
    return total / len(rows)


def _gene_axis(var: Any, mapping: MeasurementMapping, hgnc: HGNCResolver | None) -> list[str | None]:
    raw = var.index if mapping.gene_column is None else var[mapping.gene_column]
    if hgnc is None:
        return [str(gene).strip().upper() for gene in raw]
    return [hgnc.resolve(str(gene)).resolved_symbol for gene in raw]


def load_lab_profiles(
    measured_path: Path, mapping_path: Path, *, control_path: Path | None = None,
    hgnc_path: Path | None = None,
) -> tuple[str, EvidencePack]:
    try:
        import h5py

        try:
            from anndata.io import read_elem, sparse_dataset
        except ImportError:
            from anndata.experimental import read_elem, sparse_dataset
    except ImportError as exc:
        raise RuntimeError("Install cellscreen[anndata] for measured .h5ad input.") from exc

    mapping = MeasurementMapping.model_validate_json(mapping_path.read_bytes())
    contract = ASSAY_SCALE_CONTRACTS.get(mapping.dataset)
    if not contract:
        raise ValueError(f"No expression scale contract for {mapping.dataset}.")
    scale = contract["expression_scale"]
    raw = mapping.input_scale == "raw_counts"
    if mapping.input_scale != scale and not raw:
        raise ValueError(f"Expected raw_counts or {scale} for {mapping.dataset}.")
    if raw and not (contract.get("pseudobulk_k") and contract.get("target_sum")):
        raise ValueError(f"No raw-count pseudobulk contract for {mapping.dataset}.")
    if mapping.gene_namespace == "hgnc" and hgnc_path is None:
        raise ValueError("Pass --hgnc with the HGNC TSV when gene_namespace is hgnc.")
    resolver = HGNCResolver.from_tsv(hgnc_path) if hgnc_path else None
    columns = mapping.columns.model_dump()
    dose_unit = mapping.dose_unit
    normalize_dose_to_um(0, dose_unit)

    sample_rows: dict[tuple[str, str, float, float, str], np.ndarray] = {}
    canonical: list[str] | None = None
    paths = [measured_path, control_path] if control_path else [measured_path]
    for path in paths:
        with h5py.File(path, "r") as dataset:
            var = read_elem(dataset["var"])
            genes = _gene_axis(var, mapping, resolver)
            positions = {g: i for i, g in enumerate(genes) if g}
            if len(positions) != sum(bool(g) for g in genes):
                raise ValueError(f"Gene symbols in {path.name} resolve to duplicates.")
            if not positions:
                raise ValueError(f"No usable gene symbols in {path.name}.")
            if canonical is None:
                canonical = list(positions)
            elif set(positions) != set(canonical):
                raise ValueError("Treated and control AnnData inputs must measure the same gene set.")
            order = [positions[gene] for gene in canonical]
            layer = dataset["X"] if mapping.matrix == "X" else dataset["layers"][mapping.matrix]
            matrix = layer if isinstance(layer, h5py.Dataset) else sparse_dataset(layer)
            obs = read_elem(dataset["obs"])[list(columns.values())]
            if matrix.shape != (len(obs), len(var)):
                raise ValueError(f"Expression and metadata shapes disagree in {path.name}.")
            if obs.isna().any(axis=None):
                raise ValueError(f"Missing measurement metadata in {path.name}.")
            groups = defaultdict(list)
            for row, (drug, line, dose, exposure, rep) in enumerate(obs.itertuples(index=False, name=None)):
                drug = compound_key(str(drug))
                line = cell_key(str(line))
                rep = str(rep).strip()
                if not rep or not drug or not line or not np.isfinite(float(exposure)) or float(exposure) <= 0:
                    raise ValueError("Each cell needs a treatment, cell line, positive exposure and replicate.")
                dose = normalize_dose_to_um(float(dose), dose_unit)
                key = drug, line, dose, float(exposure), rep
                groups[key].append(row)
            for key, rows in groups.items():
                if key in sample_rows:
                    raise ValueError(f"Preparation {key} appears in multiple input files.")
                if raw:
                    avg = normalize_groups(matrix, rows, contract["pseudobulk_k"], contract["target_sum"])
                else:
                    avg = _average_measured(matrix, rows)
                sample_rows[key] = avg[order]

    vehicle = compound_key(mapping.vehicle)
    conditions = defaultdict(list)
    for (drug, line, dose, exposure, rep), treated in sample_rows.items():
        if drug == vehicle:
            continue
        control = sample_rows.get((vehicle, line, 0.0, exposure, rep))
        if control is None:
            raise ValueError(f"Missing matched {mapping.vehicle} for {drug}, {line}, {exposure:g} h, {rep}.")
        conditions[(drug, line, dose, exposure)].append(treated - control)
    if not conditions:
        raise ValueError("No treated cells found in the supplied AnnData.")
    profiles = [
        MeasuredProfile(
            id=f"lab-{i:04d}", compound=drug, cell_line=line, dose=dose, dose_unit="uM",
            exposure_hours=exposure, replicates=len(deltas), genes=canonical,
            delta=np.mean(deltas, axis=0).tolist(),
        )
        for i, ((drug, line, dose, exposure), deltas) in enumerate(sorted(conditions.items()), 1)
    ]
    inputs = [*paths, mapping_path, *([hgnc_path] if hgnc_path else [])]
    checksum = hashlib.sha256("".join(compute_file_sha256(path) for path in inputs).encode()).hexdigest()
    return mapping.dataset, EvidencePack(
        source="lab", release="local AnnData", expression_scale=scale,
        input_sha256=checksum, profiles=profiles,
    )

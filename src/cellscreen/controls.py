"""Same-assay custom control ingestion, portable control packs, & SciPlex qualification (WS-3 Gate 3).

Supports:
1. Per-assay documented scale contracts (Table M.4: `sciplex` k=10 S=1063, `tahoe` k=20 S=1543,
   `k562`/`nadig`/`replogle` k=3 S=12142, and release-specific `l1000` reference requirement).
2. `pseudobulk_and_normalize_counts()` implementing Table M.4 `k`-cell pseudobulking and
   `ln(1 + CP_S)` normalization for raw UMI counts (distinguishing raw counts vs pretransformed).
3. `import_controls_file()` reading JSON / CSV / TSV / Parquet / `.h5ad`, validating dataset
   across ALL input formats (including CSV/Parquet `dataset` columns), unique genes after
   case/alias normalization, finiteness, nonnegative log1p scale, resolving assay `mean_deltas`
   from HF assets or explicit files, and writing a portable `<run_dir>/controls_pack.json` + SHA-256.
4. Strict unified `load_controls_pack()` enforcing schema, dataset match, unique `cell_idx`,
   valid `qualification_status` (`scale_validated` | `reference_unavailable`), finite arrays,
   and boolean masks.
5. Section 4A Endpoint 1 (`qualify_assay_controls`) binding SciPlex promotion strictly to aligned
   gene IDs, all 3 required cell lines (`A549`, `K562`, `MCF7`), `>= 100` reference DMSO
   pseudobulks/line, the 18,947-gene contract, the frozen 30-compound split, documented
   training-compound exclusion, and non-empty disjoint Ridge training units.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cellscreen.assets import ControlCellData
from cellscreen.constants import DATASET_REGISTRY
from cellscreen.eval import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    HeldOutUnit,
    TrainingUnit,
    _validate_train_test_disjoint,
    bootstrap_percentile_ci,
    bootstrap_relative_improvement_ci,
    fit_predict_ridge_baseline,
    pearson_safe,
)
from cellscreen.priors import HGNCResolver
from cellscreen.store import (
    RunStore,
    acquire_path_lock,
    compute_file_sha256,
    compute_gene_order_sha256,
)

CONTROLS_PACK_SCHEMA_VERSION = "1.0"
VALID_QUALIFICATION_STATUSES = frozenset({"scale_validated", "reference_unavailable"})
SCIPLEX_REQUIRED_CELL_LINES: tuple[str, ...] = ("A549", "K562", "MCF7")
SCIPLEX_MIN_REF_PSEUDOBULKS_PER_LINE = 100
SCIPLEX_EXACT_REF_PSEUDOBULKS_PER_LINE = 100
SCIPLEX_REQUIRED_HELDOUT_COMPOUNDS = 30
SCIPLEX_REFERENCE_ACCESSION = "GSE139944"
SCIPLEX_REFERENCE_SAMPLE_ACCESSION = "GSM4150378"


def _compute_controls_content_digest(
    cells_spec: Sequence[tuple[str | None, np.ndarray, Sequence[bool]]],
) -> str:
    """Deterministic digest binding every control cell's cell_line, float32 expression bytes, and effective mask."""
    per_cell: list[str] = []
    for cell_line, expr, mask in cells_spec:
        line_norm = str(cell_line or "").strip().upper()
        e_arr = np.asarray(expr, dtype=np.float32).reshape(-1)
        e_sha = hashlib.sha256(e_arr.tobytes()).hexdigest()
        m_bytes = bytes(1 if bool(v) else 0 for v in mask)
        m_sha = hashlib.sha256(m_bytes).hexdigest()
        per_cell.append(f"{line_norm}|{e_sha}|{m_sha}")
    per_cell.sort()
    return hashlib.sha256(
        json.dumps(per_cell, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _compute_qualified_controls_fingerprint(
    dataset: str,
    gene_order_sha256: str,
    measured_mask: Sequence[bool],
    cells_content_sha256: str,
) -> str:
    """Bind qualification evidence to exact (dataset, gene_order_sha256, global mask, per-cell expressions & masks)."""
    payload = {
        "dataset": dataset.strip().lower(),
        "gene_order_sha256": gene_order_sha256,
        "measured_mask": [bool(v) for v in measured_mask],
        "cells_content_sha256": cells_content_sha256,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _find_owning_run_roots(target_path: Path) -> list[Path]:
    """Walk upward from target_path.parent to find ALL ancestor CellScreen run roots (outermost first)."""
    resolved = target_path.expanduser().resolve()
    roots: list[Path] = []
    for anc in (resolved.parent, *resolved.parent.parents):
        if (anc / "manifest.json").exists() or (anc / ".run.lock").exists():
            roots.append(anc)
    # Lock outermost-to-innermost to keep lock acquisition order strictly deterministic
    roots.reverse()
    return roots

ASSAY_SCALE_CONTRACTS: dict[str, dict[str, Any]] = {
    "sciplex": {
        "assay": "SciPlex 3 (Srivatsan et al. 2020, GSE139944 / GSM4150378)",
        "input_layer": "adata.X (raw UMI counts)",
        "pseudobulk_k": 10,
        "target_sum": 1063.0,
        "transform": "ln(1 + CP_1063)",
        "nonnegative_scale": True,
        "reference_gene_count": 18947,
        "expression_scale": "ln_cp1063",
        "table_ref": "CellGemma Report Table M.4",
    },
    "tahoe": {
        "assay": "Tahoe-100M",
        "input_layer": "raw UMI counts",
        "pseudobulk_k": 20,
        "target_sum": 1543.0,
        "transform": "ln(1 + CP_1543)",
        "nonnegative_scale": True,
        "reference_gene_count": 19720,
        "expression_scale": "ln_cp1543",
        "table_ref": "CellGemma Report Table M.4",
    },
    "k562": {
        "assay": "Nadig/Replogle K562",
        "input_layer": "raw UMI counts",
        "pseudobulk_k": 3,
        "target_sum": 12142.0,
        "transform": "ln(1 + CP_12142)",
        "nonnegative_scale": True,
        "reference_gene_count": 19720,
        "expression_scale": "ln_cp12142",
        "table_ref": "CellGemma Report Table M.4",
    },
    "hepg2": {
        "assay": "Nadig/Replogle HepG2",
        "input_layer": "raw UMI counts",
        "pseudobulk_k": 3,
        "target_sum": 12142.0,
        "transform": "ln(1 + CP_12142)",
        "nonnegative_scale": True,
        "reference_gene_count": 19720,
        "expression_scale": "ln_cp12142",
        "table_ref": "CellGemma Report Table M.4",
    },
    "jurkat": {
        "assay": "Nadig/Replogle Jurkat",
        "input_layer": "raw UMI counts",
        "pseudobulk_k": 3,
        "target_sum": 12142.0,
        "transform": "ln(1 + CP_12142)",
        "nonnegative_scale": True,
        "reference_gene_count": 19720,
        "expression_scale": "ln_cp12142",
        "table_ref": "CellGemma Report Table M.4",
    },
    "rpe1": {
        "assay": "Nadig/Replogle RPE1",
        "input_layer": "raw UMI counts",
        "pseudobulk_k": 3,
        "target_sum": 12142.0,
        "transform": "ln(1 + CP_12142)",
        "nonnegative_scale": True,
        "reference_gene_count": 19720,
        "expression_scale": "ln_cp12142",
        "table_ref": "CellGemma Report Table M.4",
    },
    "l1000": {
        "assay": "LINCS L1000 (bulk microarray/bead)",
        "input_layer": "release-specific L1000 level-3/level-4 reference required",
        "pseudobulk_k": None,
        "target_sum": None,
        "transform": "release-specific L1000 scale (Table M.4 supplies no scRNA depth recipe; signed mean deltas cannot identify scale)",
        "nonnegative_scale": False,
        "reference_gene_count": 12328,
        "expression_scale": "bulk_l1000_reference_required",
        "table_ref": "Broad GSE92742 / clue.io L1000 gene space",
    },
}


def ks_2samp_statistic(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic D = sup_x |F_1(x) - F_2(x)| in pure NumPy."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    if a.size == 0 or b.size == 0:
        raise ValueError("ks_2samp_statistic requires two non-empty samples")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("ks_2samp_statistic inputs must be finite")
    pooled = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, pooled, side="right") / float(a.size)
    cdf_b = np.searchsorted(b, pooled, side="right") / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def pseudobulk_and_normalize_counts(
    counts: np.ndarray,
    *,
    k: int,
    target_sum: float,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Aggregate raw UMI count rows into disjoint k-cell pseudobulks and apply `ln(1 + CP_S)` (Table M.4)."""
    mat = np.asarray(counts, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < k or k < 1:
        raise ValueError(
            f"Raw count pseudobulking requires 2D matrix with >= k={k} cells (got shape {mat.shape})."
        )
    if not np.all(np.isfinite(mat)) or bool(np.any(mat < 0.0)):
        raise ValueError("Raw count matrix must contain finite non-negative UMI counts.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(mat.shape[0])
    n_groups = mat.shape[0] // k
    out = np.empty((n_groups, mat.shape[1]), dtype=np.float32)
    for g in range(n_groups):
        grp = mat[perm[g * k : (g + 1) * k]]
        summed = np.sum(grp, axis=0)
        total = float(np.sum(summed))
        if total > 0.0:
            norm = summed * (float(target_sum) / total)
        else:
            norm = np.zeros_like(summed)
        out[g] = np.log1p(norm).astype(np.float32)
    return out


def _normalize_and_validate_genes(
    raw_genes: Sequence[str],
    *,
    hgnc: HGNCResolver | None = None,
) -> list[str]:
    if not raw_genes:
        raise ValueError("Controls input contains zero genes.")
    normalized: list[str] = []
    seen: dict[str, str] = {}
    for raw_g in raw_genes:
        g = str(raw_g).strip()
        if not g:
            raise ValueError("Controls input contains an empty gene symbol.")
        canon = g.upper()
        if hgnc is not None:
            res = hgnc.resolve(g)
            if res.status == "ambiguous":
                raise ValueError(
                    f"Ambiguous gene alias '{g}' maps to multiple HGNC symbols: {list(res.candidates)}."
                )
            if res.resolved_symbol is not None:
                canon = res.resolved_symbol
        if canon in seen:
            raise ValueError(
                f"Duplicate gene symbol after case/alias normalization: '{g}' conflicts with '{seen[canon]}' (-> '{canon}')."
            )
        seen[canon] = g
        normalized.append(canon)
    return normalized


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_strict_1d_float_vector(raw_val: Any, expected_len: int, label: str) -> np.ndarray:
    if not isinstance(raw_val, (list, tuple, np.ndarray)):
        raise TypeError(f"{label} must be a 1D list of numbers.")
    if isinstance(raw_val, np.ndarray):
        if raw_val.ndim != 1 or raw_val.shape != (expected_len,):
            raise ValueError(f"{label} shape {raw_val.shape} != ({expected_len},).")
        if raw_val.dtype == np.bool_:
            raise ValueError(f"{label} must contain numeric floats, not booleans.")
        arr = raw_val.astype(np.float64)
    else:
        if len(raw_val) != expected_len:
            raise ValueError(f"{label} length ({len(raw_val)}) != gene count ({expected_len}).")
        for v in raw_val:
            if isinstance(v, (list, tuple, dict, bool)) or not isinstance(v, (int, float, np.number)):
                raise TypeError(f"{label} must be a flat 1D numeric sequence (found {type(v).__name__}).")
        arr = np.asarray(raw_val, dtype=np.float64)
    if arr.ndim != 1 or arr.shape != (expected_len,):
        raise ValueError(f"{label} must be 1D of length {expected_len}, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite (NaN/Inf) value detected in {label}.")
    return arr


def _validate_strict_bool_mask(raw_mask: Any, expected_len: int, label: str) -> list[bool]:
    if not isinstance(raw_mask, (list, tuple, np.ndarray)):
        raise TypeError(f"{label} must be a 1D sequence of strict booleans.")
    items = raw_mask.tolist() if isinstance(raw_mask, np.ndarray) else list(raw_mask)
    if len(items) != expected_len:
        raise ValueError(f"{label} length ({len(items)}) != gene count ({expected_len}).")
    if not all(isinstance(v, (bool, np.bool_)) for v in items):
        raise ValueError(f"{label} entries must be strict booleans (not strings/ints).")
    return [bool(v) for v in items]


def _pseudobulk_grouped_cells(
    cells: list[dict[str, Any]],
    *,
    n_genes: int,
    k: int,
    target_sum: float,
    source_name: str,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Group raw-count cells by (cell_line, cell_line_id, control_type, bio_prep_id) and apply Table M.4."""
    groups: dict[tuple[str | None, str | None, str, str | None], list[dict[str, Any]]] = {}
    for c in cells:
        gkey = (
            c.get("cell_line"),
            c.get("cell_line_id"),
            str(c.get("control_type") or "vehicle"),
            c.get("bio_prep_id"),
        )
        groups.setdefault(gkey, []).append(c)

    rng = np.random.default_rng(seed)
    out_cells: list[dict[str, Any]] = []
    pb_idx = 0
    for gkey in sorted(groups, key=lambda t: tuple("" if x is None else str(x) for x in t)):
        grp = groups[gkey]
        n_pb = len(grp) // k
        if n_pb == 0:
            raise ValueError(
                f"Control group {gkey} has {len(grp)} raw cells (< pseudobulk k={k} required for Table M.4)."
            )
        perm = rng.permutation(len(grp))
        cell_line, cell_line_id, ctrl_type, bio_prep_id = gkey
        for b in range(n_pb):
            batch_members = [grp[int(i)] for i in perm[b * k : (b + 1) * k]]
            mat = np.vstack(
                [
                    _parse_strict_1d_float_vector(
                        m["expression"], n_genes, f"raw expression in group {gkey}"
                    )
                    for m in batch_members
                ]
            )
            if bool(np.any(mat < 0.0)):
                raise ValueError(f"Raw count matrix in group {gkey} contains negative values.")
            summed = np.sum(mat, axis=0)
            total = float(np.sum(summed))
            normed = (
                np.log1p(summed / total * float(target_sum))
                if total > 0.0
                else np.zeros(n_genes, dtype=np.float64)
            )
            eff_mask: list[bool] | None = None
            for m in batch_members:
                cm = m.get("measured_mask")
                if cm is not None:
                    cm_b = _validate_strict_bool_mask(cm, n_genes, f"measured_mask in group {gkey}")
                    eff_mask = cm_b if eff_mask is None else [a and bv for a, bv in zip(eff_mask, cm_b, strict=True)]

            entry: dict[str, Any] = {
                "cell_idx": pb_idx,
                "cell_id": f"pseudobulk_{pb_idx}",
                "cell_line": cell_line,
                "cell_line_id": cell_line_id,
                "control_type": ctrl_type,
                "source_evidence": f"{source_name} (pseudobulk k={k}, ln(1+CP_{int(target_sum)}))",
                "bio_prep_id": bio_prep_id,
                "expression": [float(v) for v in normed.tolist()],
            }
            if eff_mask is not None:
                entry["measured_mask"] = eff_mask
            out_cells.append(entry)
            pb_idx += 1
    return out_cells


def _parse_controls_source(
    source_path: Path,
    *,
    expected_dataset: str,
    input_scale: Literal["auto", "raw_counts", "pretransformed"] = "pretransformed",
) -> dict[str, Any]:
    """Read raw controls from JSON, CSV/TSV, Parquet, or .h5ad, enforcing per-row dataset & Table M.4."""
    suffix = source_path.suffix.lower()
    contract = ASSAY_SCALE_CONTRACTS.get(expected_dataset, {})

    if suffix == ".json":
        raw = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "genes" not in raw or "cells" not in raw:
            raise ValueError(
                f"JSON controls file '{source_path.name}' must contain top-level 'genes' and 'cells' keys."
            )
        top_ds = raw.get("dataset")
        if top_ds is not None and str(top_ds).strip().lower() != expected_dataset:
            raise ValueError(
                f"Controls dataset mismatch: JSON top-level declares '{top_ds}', expected '{expected_dataset}'."
            )
        raw_cells = raw.get("cells") or []
        if not isinstance(raw_cells, list):
            raise ValueError(f"JSON controls file '{source_path.name}' 'cells' must be a list.")
        for idx, c in enumerate(raw_cells):
            if not isinstance(c, dict):
                raise TypeError(f"JSON cell entry {idx} in '{source_path.name}' must be an object.")
            c_ds = c.get("dataset")
            if c_ds is not None and str(c_ds).strip().lower() != expected_dataset:
                raise ValueError(
                    f"Controls dataset mismatch at cell {idx}: declares '{c_ds}', expected '{expected_dataset}'."
                )
        if input_scale == "raw_counts":
            k = contract.get("pseudobulk_k")
            target_sum = contract.get("target_sum")
            if k is None or target_sum is None:
                raise ValueError(
                    f"Dataset '{expected_dataset}' has no scRNA pseudobulk contract for raw_counts import; "
                    "supply pretransformed controls with an established reference."
                )
            # Resolve JSON top-level defaults onto each input cell BEFORE grouping & mask intersection!
            top_mask = raw.get("measured_mask")
            resolved_raw_cells: list[dict[str, Any]] = []
            for c in raw_cells:
                merged = dict(c)
                if merged.get("cell_line") is None and raw.get("cell_line") is not None:
                    merged["cell_line"] = raw.get("cell_line")
                if merged.get("cell_line_id") is None and raw.get("cell_line_id") is not None:
                    merged["cell_line_id"] = raw.get("cell_line_id")
                if merged.get("control_type") is None and raw.get("control_type") is not None:
                    merged["control_type"] = raw.get("control_type")
                if merged.get("bio_prep_id") is None and raw.get("bio_prep_id") is not None:
                    merged["bio_prep_id"] = raw.get("bio_prep_id")
                if merged.get("measured_mask") is None and top_mask is not None:
                    merged["measured_mask"] = top_mask
                resolved_raw_cells.append(merged)
            pb_cells = _pseudobulk_grouped_cells(
                resolved_raw_cells,
                n_genes=len(raw["genes"]),
                k=int(k),
                target_sum=float(target_sum),
                source_name=source_path.name,
            )
            out_raw = dict(raw)
            out_raw["cells"] = pb_cells
            return out_raw
        return raw

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with source_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            if not reader.fieldnames:
                raise ValueError(f"Empty controls table: {source_path.name}")
            meta_cols = {
                "cell_idx", "cell_id", "cell_line", "cell_line_id",
                "control_type", "source_evidence", "bio_prep_id", "dataset",
            }
            gene_cols = [c for c in reader.fieldnames if c not in meta_cols]
            if not gene_cols:
                raise ValueError(f"No gene expression columns found in {source_path.name}")
            cells: list[dict[str, Any]] = []
            for row_i, row in enumerate(reader):
                row_ds = (row.get("dataset") or "").strip().lower()
                if row_ds and row_ds != expected_dataset:
                    raise ValueError(
                        f"Controls dataset mismatch at row {row_i}: row declares '{row_ds}', "
                        f"but --dataset is '{expected_dataset}'."
                    )
                expr = []
                for gc in gene_cols:
                    val_s = (row.get(gc) or "").strip()
                    try:
                        expr.append(float(val_s))
                    except ValueError as exc:
                        raise ValueError(
                            f"Non-numeric expression value '{val_s}' at row {row_i}, gene '{gc}'."
                        ) from exc
                cells.append(
                    {
                        "cell_idx": int(row["cell_idx"]) if row.get("cell_idx") else row_i,
                        "cell_id": (row.get("cell_id") or f"cell_{row_i}").strip(),
                        "cell_line": (row.get("cell_line") or "").strip() or None,
                        "cell_line_id": (row.get("cell_line_id") or "").strip() or None,
                        "control_type": (row.get("control_type") or "vehicle").strip(),
                        "source_evidence": (row.get("source_evidence") or source_path.name).strip(),
                        "bio_prep_id": (row.get("bio_prep_id") or "").strip() or None,
                        "expression": expr,
                    }
                )
            if input_scale == "raw_counts":
                k = contract.get("pseudobulk_k")
                target_sum = contract.get("target_sum")
                if k is None or target_sum is None:
                    raise ValueError(
                        f"Dataset '{expected_dataset}' has no scRNA pseudobulk contract for raw_counts import."
                    )
                cells = _pseudobulk_grouped_cells(
                    cells,
                    n_genes=len(gene_cols),
                    k=int(k),
                    target_sum=float(target_sum),
                    source_name=source_path.name,
                )
            return {"genes": gene_cols, "cells": cells}

    if suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Importing .parquet controls requires `pandas` and `pyarrow` (`pip install 'cellscreen[ingest]'`)."
            ) from exc
        df = pd.read_parquet(source_path)
        meta_cols = {
            "cell_idx", "cell_id", "cell_line", "cell_line_id",
            "control_type", "source_evidence", "bio_prep_id", "dataset",
        }
        gene_cols = [str(c) for c in df.columns if str(c) not in meta_cols]
        cells = []
        for row_i, (_, row) in enumerate(df.iterrows()):
            if "dataset" in df.columns and row["dataset"] is not None:
                row_ds = str(row["dataset"]).strip().lower()
                if row_ds and row_ds != expected_dataset:
                    raise ValueError(
                        f"Controls dataset mismatch at row {row_i}: row declares '{row_ds}', "
                        f"but --dataset is '{expected_dataset}'."
                    )
            cells.append(
                {
                    "cell_idx": int(row["cell_idx"]) if "cell_idx" in df.columns else row_i,
                    "cell_id": str(row["cell_id"]) if "cell_id" in df.columns else f"cell_{row_i}",
                    "cell_line": str(row["cell_line"]) if "cell_line" in df.columns and row["cell_line"] is not None else None,
                    "cell_line_id": str(row["cell_line_id"]) if "cell_line_id" in df.columns and row["cell_line_id"] is not None else None,
                    "control_type": str(row["control_type"]) if "control_type" in df.columns else "vehicle",
                    "source_evidence": str(row["source_evidence"]) if "source_evidence" in df.columns else source_path.name,
                    "bio_prep_id": str(row["bio_prep_id"]) if "bio_prep_id" in df.columns and row["bio_prep_id"] is not None else None,
                    "expression": [float(row[g]) for g in gene_cols],
                }
            )
        if input_scale == "raw_counts":
            k = contract.get("pseudobulk_k")
            target_sum = contract.get("target_sum")
            if k is None or target_sum is None:
                raise ValueError(
                    f"Dataset '{expected_dataset}' has no scRNA pseudobulk contract for raw_counts import."
                )
            cells = _pseudobulk_grouped_cells(
                cells,
                n_genes=len(gene_cols),
                k=int(k),
                target_sum=float(target_sum),
                source_name=source_path.name,
            )
        return {"genes": gene_cols, "cells": cells}

    if suffix == ".h5ad":
        try:
            import anndata as ad
        except ImportError as exc:
            raise RuntimeError(
                "Importing .h5ad controls requires `anndata` (`pip install 'cellscreen[ingest]'`)."
            ) from exc
        adata = ad.read_h5ad(source_path)
        genes = [str(g) for g in adata.var_names.tolist()]
        n_genes = len(genes)
        is_sparse = hasattr(adata.X, "toarray") and hasattr(adata.X, "data")
        measured_mask = (
            _validate_strict_bool_mask(adata.var["measured"].tolist(), n_genes, ".h5ad var['measured']")
            if "measured" in adata.var.columns
            else None
        )
        obs_mask_layer = adata.layers.get("measured_mask", None)
        if "dataset" in adata.obs.columns:
            bad_ds = {
                str(v).strip().lower()
                for v in adata.obs["dataset"].tolist()
                if str(v).strip() and str(v).strip().lower() != expected_dataset
            }
            if bad_ds:
                raise ValueError(
                    f"Controls dataset mismatch in .h5ad obs['dataset']: found {sorted(bad_ds)}, "
                    f"expected '{expected_dataset}'."
                )

        # Detect raw integer counts without densifying sparse matrices
        effective_scale_mode = input_scale
        if effective_scale_mode == "auto":
            sample_vals = (
                np.asarray(adata.X.data, dtype=np.float64)
                if is_sparse
                else np.asarray(adata.X, dtype=np.float64)
            )
            is_int_like = bool(
                sample_vals.size > 0
                and np.all(np.isfinite(sample_vals))
                and np.all(sample_vals >= 0)
                and np.all(np.equal(np.mod(sample_vals, 1), 0))
            )
            effective_scale_mode = (
                "raw_counts" if (is_int_like and contract.get("pseudobulk_k")) else "pretransformed"
            )

        def _row_to_1d(r_idx: int) -> np.ndarray:
            row = adata.X[r_idx]
            arr = row.toarray().reshape(-1) if hasattr(row, "toarray") else np.asarray(row).reshape(-1)
            return arr.astype(np.float64)

        def _obs_mask_for_row(r_idx: int) -> list[bool] | None:
            if obs_mask_layer is not None:
                rm = obs_mask_layer[r_idx]
                arr = rm.toarray().reshape(-1) if hasattr(rm, "toarray") else np.asarray(rm).reshape(-1)
                return _validate_strict_bool_mask(arr.tolist(), n_genes, f".h5ad layers['measured_mask'][{r_idx}]")
            return measured_mask

        if effective_scale_mode == "raw_counts":
            k = contract.get("pseudobulk_k")
            target_sum = contract.get("target_sum")
            if k is None or target_sum is None:
                raise ValueError(
                    f"Dataset '{expected_dataset}' has no scRNA pseudobulk contract for raw_counts import; "
                    "supply pretransformed controls with an established reference."
                )
            groups_idx: dict[tuple[str | None, str | None, str, str | None], list[int]] = {}
            for row_i in range(adata.n_obs):
                obs_row = adata.obs.iloc[row_i]
                gkey = (
                    str(obs_row["cell_line"]) if "cell_line" in adata.obs.columns and obs_row["cell_line"] is not None else None,
                    str(obs_row["cell_line_id"]) if "cell_line_id" in adata.obs.columns and obs_row["cell_line_id"] is not None else None,
                    str(obs_row["control_type"]) if "control_type" in adata.obs.columns and obs_row["control_type"] is not None else "vehicle",
                    str(obs_row["bio_prep_id"]) if "bio_prep_id" in adata.obs.columns and obs_row["bio_prep_id"] is not None else None,
                )
                groups_idx.setdefault(gkey, []).append(row_i)

            rng = np.random.default_rng(BOOTSTRAP_SEED)
            cells = []
            pb_idx = 0
            for gkey in sorted(groups_idx, key=lambda t: tuple("" if x is None else str(x) for x in t)):
                idxs = groups_idx[gkey]
                n_pb = len(idxs) // int(k)
                if n_pb == 0:
                    raise ValueError(
                        f".h5ad control group {gkey} has {len(idxs)} raw cells (< pseudobulk k={int(k)})."
                    )
                perm = rng.permutation(len(idxs))
                cell_line, cell_line_id, ctrl_type, bio_prep_id = gkey
                for b in range(n_pb):
                    batch_rows = [idxs[int(i)] for i in perm[b * int(k) : (b + 1) * int(k)]]
                    sub = adata.X[batch_rows]
                    sub_dense = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
                    sub_dense = np.asarray(sub_dense, dtype=np.float64)
                    if not np.all(np.isfinite(sub_dense)) or bool(np.any(sub_dense < 0.0)):
                        raise ValueError(f"Invalid/negative raw counts in .h5ad group {gkey}.")
                    summed = np.sum(sub_dense, axis=0)
                    total = float(np.sum(summed))
                    normed = (
                        np.log1p(summed / total * float(target_sum))
                        if total > 0.0
                        else np.zeros(n_genes, dtype=np.float64)
                    )
                    eff_mask: list[bool] | None = None
                    for r_i in batch_rows:
                        rm = _obs_mask_for_row(r_i)
                        if rm is not None:
                            eff_mask = rm if eff_mask is None else [a and bv for a, bv in zip(eff_mask, rm, strict=True)]
                    entry = {
                        "cell_idx": pb_idx,
                        "cell_id": f"pseudobulk_{pb_idx}",
                        "cell_line": cell_line,
                        "cell_line_id": cell_line_id,
                        "control_type": ctrl_type,
                        "source_evidence": f"{source_path.name} (pseudobulk k={int(k)}, ln(1+CP_{int(target_sum)}))",
                        "bio_prep_id": bio_prep_id,
                        "expression": [float(v) for v in normed.tolist()],
                    }
                    if eff_mask is not None:
                        entry["measured_mask"] = eff_mask
                    cells.append(entry)
                    pb_idx += 1
        else:
            cells = []
            for row_i in range(adata.n_obs):
                obs_row = adata.obs.iloc[row_i]
                row_expr = _row_to_1d(row_i)
                row_mask = _obs_mask_for_row(row_i)
                entry = {
                    "cell_idx": int(obs_row["cell_idx"]) if "cell_idx" in adata.obs.columns else row_i,
                    "cell_id": str(obs_row["cell_id"]) if "cell_id" in adata.obs.columns else str(adata.obs_names[row_i]),
                    "cell_line": str(obs_row["cell_line"]) if "cell_line" in adata.obs.columns else None,
                    "cell_line_id": str(obs_row["cell_line_id"]) if "cell_line_id" in adata.obs.columns else None,
                    "control_type": str(obs_row["control_type"]) if "control_type" in adata.obs.columns else "vehicle",
                    "source_evidence": str(obs_row["source_evidence"]) if "source_evidence" in adata.obs.columns else source_path.name,
                    "bio_prep_id": str(obs_row["bio_prep_id"]) if "bio_prep_id" in adata.obs.columns else None,
                    "expression": [float(v) for v in row_expr.tolist()],
                }
                if row_mask is not None:
                    entry["measured_mask"] = row_mask
                cells.append(entry)
        out: dict[str, Any] = {"genes": genes, "cells": cells}
        if measured_mask is not None:
            out["measured_mask"] = measured_mask
        return out

    raise ValueError(f"Unsupported controls file format '{suffix}'. Use .json, .csv, .tsv, .parquet, or .h5ad.")


def is_controls_pack_file(path: str | Path) -> bool:
    """Return True if `path` is already an imported CellScreen `controls_pack.json`."""
    p = Path(path).expanduser()
    if not p.is_file() or p.suffix.lower() != ".json":
        return False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(raw, dict)
        and "schema_version" in raw
        and "qualification_status" in raw
        and "gene_order_sha256" in raw
        and "dataset" in raw
        and "genes" in raw
        and "cells" in raw
    )


def import_controls_file(
    source_path: str | Path,
    *,
    dataset: str,
    output_pack_path: str | Path,
    mean_deltas: Mapping[str, float] | None = None,
    load_hf_mean_deltas: bool = False,
    asset_repo_id: str | None = None,
    asset_revision: str | None = None,
    hgnc: HGNCResolver | None = None,
    qualification_status: str = "reference_unavailable",
    qualification_report: AssayQualificationReport | None = None,
    expression_scale: str | None = None,
    input_scale: Literal["auto", "raw_counts", "pretransformed"] = "auto",
) -> dict[str, Any]:
    """Validate and convert an external control file into a portable `controls_pack.json`.

    - Ties `qualification_status="scale_validated"` strictly to an actual passing
      `AssayQualificationReport` (`promotion_eligible=True`, matching `dataset`).
    - Refuses to overwrite an active run directory's pinned `controls_pack.json`.
    - Resolves assay decoder `mean_delta_global.json` via `mean_deltas` or `load_hf_mean_deltas=True`.
    """
    ds = dataset.strip().lower()
    if ds not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Valid datasets: {', '.join(sorted(DATASET_REGISTRY))}"
        )
    if qualification_status not in VALID_QUALIFICATION_STATUSES:
        raise ValueError(
            f"Invalid qualification_status '{qualification_status}'. Must be one of {sorted(VALID_QUALIFICATION_STATUSES)}."
        )
    if qualification_status == "scale_validated" and (
        qualification_report is None
        or qualification_report.dataset != ds
        or qualification_report.passed is not True
        or qualification_report.qualification_status != "scale_validated"
        or qualification_report.promotion_eligible is not True
    ):
        raise ValueError(
            "Cannot assign qualification_status='scale_validated' without a passing "
            "AssayQualificationReport (passed=True, promotion_eligible=True) matching the dataset."
        )

    out = Path(output_pack_path).expanduser().resolve()

    def _assert_not_active_run_pinned_pack(run_root: Path | None) -> None:
        if run_root is None:
            return
        anc_store = RunStore(run_root)
        if anc_store.manifest_path.is_file():
            # Validate ancestor manifest with RunStore.load_manifest() so unreadable/corrupt/invalid JSON fails closed!
            anc_manifest = anc_store.load_manifest()
            anc_pinned = anc_store.resolve_controls_pack_path(anc_manifest)
            if anc_pinned is not None and anc_pinned.resolve() == out:
                raise ValueError(
                    f"Refusing to overwrite pinned controls pack '{out}' of active run '{run_root.name}'. "
                    "Write to a new path or re-initialize a fresh run directory."
                )

    for root in _find_owning_run_roots(out):
        _assert_not_active_run_pinned_pack(root)

    src = Path(source_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Controls file not found: {src}")

    raw = _parse_controls_source(src, expected_dataset=ds, input_scale=input_scale)
    declared_ds = raw.get("dataset")
    if declared_ds is not None and str(declared_ds).strip().lower() != ds:
        raise ValueError(
            f"Controls dataset mismatch: file declares '{declared_ds}', but --dataset is '{ds}'."
        )

    genes = _normalize_and_validate_genes(raw["genes"], hgnc=hgnc)
    n_genes = len(genes)

    contract = ASSAY_SCALE_CONTRACTS.get(ds, {})
    nonneg_required = bool(contract.get("nonnegative_scale", True))
    eff_scale = (
        expression_scale
        or raw.get("expression_scale")
        or contract.get("expression_scale")
        or DATASET_REGISTRY[ds].get("expression_scale")
    )

    global_mask = raw.get("measured_mask")
    if global_mask is not None:
        global_mask_bool = _validate_strict_bool_mask(global_mask, n_genes, "global measured_mask")
    else:
        global_mask_bool = [True] * n_genes

    raw_cells = raw.get("cells") or []
    if not raw_cells:
        raise ValueError("Controls file contains zero control cells.")

    # Resolve assay mean_deltas cleanly (explicit > HF cached decoder asset > zero_unverified)
    resolved_md: dict[str, float] = {}
    mean_delta_source = "zero_unverified"
    if mean_deltas is not None:
        resolved_md = {k.strip().upper(): float(v) for k, v in mean_deltas.items()}
        mean_delta_source = "explicit"
    elif load_hf_mean_deltas:
        try:
            from cellscreen.assets import CellGemmaAssetManager

            kwargs: dict[str, Any] = {"local_files_only": True}
            if asset_repo_id is not None:
                kwargs["model_id"] = asset_repo_id
            if asset_revision is not None:
                kwargs["revision"] = asset_revision
            am = CellGemmaAssetManager(**kwargs)
            resolved_md = am.load_mean_deltas(ds)
            mean_delta_source = "hf_decoder_asset"
        except Exception:  # noqa: BLE001
            resolved_md = {}
            mean_delta_source = "zero_unverified"
    mean_vec = np.asarray([resolved_md.get(g, 0.0) for g in genes], dtype=np.float32)

    pack_cells: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    any_embedded_md = False
    for pos, cell_entry in enumerate(raw_cells):
        raw_cidx = cell_entry.get("cell_idx", pos)
        if not _is_strict_int(raw_cidx):
            raise ValueError(f"cell_idx must be an integer, got {raw_cidx!r} at entry {pos}.")
        cidx = int(raw_cidx)
        if cidx < 0:
            raise ValueError(f"Negative cell_idx={cidx} is forbidden.")
        if cidx in seen_indices:
            raise ValueError(f"Duplicate cell_idx={cidx} in controls input.")
        seen_indices.add(cidx)

        expr = _parse_strict_1d_float_vector(
            cell_entry.get("expression"), n_genes, f"control expression at cell_idx={cidx}"
        )
        if nonneg_required and bool(np.any(expr < 0.0)):
            raise ValueError(
                f"Negative control expression ({float(np.min(expr)):.4f}) violates nonnegative "
                f"scale contract for dataset '{ds}' ({eff_scale}) at cell_idx={cidx}."
            )
        expr32 = expr.astype(np.float32)
        if not np.all(np.isfinite(expr32)):
            raise ValueError(f"Float32 overflow in control expression at cell_idx={cidx}.")

        cell_mask = cell_entry.get("measured_mask")
        if cell_mask is not None:
            eff_mask = _validate_strict_bool_mask(cell_mask, n_genes, f"measured_mask at cell_idx={cidx}")
        else:
            eff_mask = list(global_mask_bool)

        cell_mean_delta = cell_entry.get("mean_delta")
        if cell_mean_delta is not None:
            md64 = _parse_strict_1d_float_vector(
                cell_mean_delta, n_genes, f"mean_delta at cell_idx={cidx}"
            )
            md32 = md64.astype(np.float32)
            if not np.all(np.isfinite(md32)):
                raise ValueError(f"Float32 overflow in mean_delta at cell_idx={cidx}.")
            any_embedded_md = True
        else:
            md32 = mean_vec

        baseline32 = np.maximum(0.0, expr32 + md32).astype(np.float32)
        if not np.all(np.isfinite(baseline32)):
            raise ValueError(f"Non-finite reconstructed baseline at cell_idx={cidx}.")

        ctrl_obj = ControlCellData(
            dataset=ds,
            cell_idx=cidx,
            genes=genes,
            ctrl_expr=expr32,
            mean_delta=md32,
            baseline=baseline32,
            cell_metadata={},
            cell_line=cell_entry.get("cell_line") or raw.get("cell_line"),
            cell_line_id=cell_entry.get("cell_line_id") or raw.get("cell_line_id"),
            expression_scale=eff_scale,
            measured_mask=np.asarray(eff_mask, dtype=np.bool_),
            cell_id=str(cell_entry.get("cell_id") or f"cell_{cidx}"),
            control_type=str(cell_entry.get("control_type") or raw.get("control_type") or "vehicle"),
            source_evidence=str(cell_entry.get("source_evidence") or raw.get("source_evidence") or src.name),
            bio_prep_id=cell_entry.get("bio_prep_id") or raw.get("bio_prep_id"),
            qualification_status=qualification_status,
        )

        pack_cells.append(
            {
                "cell_idx": cidx,
                "cell_id": ctrl_obj.cell_id,
                "cell_line": ctrl_obj.cell_line,
                "cell_line_id": ctrl_obj.cell_line_id,
                "control_type": ctrl_obj.control_type,
                "source_evidence": ctrl_obj.source_evidence,
                "bio_prep_id": ctrl_obj.bio_prep_id,
                "control_digest": ctrl_obj.compute_digest(),
                "measured_mask": eff_mask,
                "expression": [float(v) for v in expr32.tolist()],
                "mean_delta": [float(v) for v in md32.tolist()],
            }
        )

    eff_md_source = "embedded" if any_embedded_md else mean_delta_source
    genes_order_sha = compute_gene_order_sha256(genes)
    if qualification_status == "scale_validated":
        assert qualification_report is not None
        cells_digest = _compute_controls_content_digest(
            [
                (c["cell_line"], np.asarray(c["expression"], dtype=np.float32), c["measured_mask"])
                for c in pack_cells
            ]
        )
        expected_q_fp = _compute_qualified_controls_fingerprint(
            ds, genes_order_sha, global_mask_bool, cells_digest
        )
        if qualification_report.qualified_controls_sha256 != expected_q_fp:
            raise ValueError(
                "Qualification report does not match the imported controls' expressions, gene order, and per-cell masks "
                f"({qualification_report.qualified_controls_sha256!r} != {expected_q_fp!r})."
            )
    pack_payload = {
        "schema_version": CONTROLS_PACK_SCHEMA_VERSION,
        "dataset": ds,
        "expression_scale": eff_scale,
        "scale_contract": contract,
        "qualification_status": qualification_status,
        "qualification_evidence": (
            qualification_report.to_dict() if qualification_report is not None else None
        ),
        "mean_delta_source": eff_md_source,
        "source_file": src.name,
        "source_sha256": compute_file_sha256(src),
        "gene_order_sha256": genes_order_sha,
        "genes": genes,
        "measured_mask": global_mask_bool,
        "created_at": datetime.now(UTC).isoformat(),
        "cells": pack_cells,
    }
    payload_bytes = (json.dumps(pack_payload, indent=2) + "\n").encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Strict lock order: acquire_path_lock(out) FIRST (serializes with first-time RunStore.init
    # before any run marker exists!), THEN discover & lock ALL owning ancestor run roots, re-check
    # every pin, and publish atomically!
    with contextlib.ExitStack() as stack:
        stack.enter_context(acquire_path_lock(out))
        owning_roots = _find_owning_run_roots(out)
        for root in owning_roots:
            stack.enter_context(RunStore(root).acquire_lock())
        for root in owning_roots:
            _assert_not_active_run_pinned_pack(root)
        RunStore._atomic_write_bytes(out, payload_bytes)
    # Compute pack_sha directly from the exact payload_bytes published by THIS import!
    pack_sha = hashlib.sha256(payload_bytes).hexdigest()
    return {
        "pack_path": str(out),
        "pack_sha256": pack_sha,
        "gene_order_sha256": pack_payload["gene_order_sha256"],
        "dataset": ds,
        "n_genes": n_genes,
        "n_measured_genes": sum(1 for v in global_mask_bool if v),
        "n_cells": len(pack_cells),
        "qualification_status": qualification_status,
        "mean_delta_source": eff_md_source,
        "cell_digests": {c["cell_idx"]: c["control_digest"] for c in pack_cells},
    }


def load_controls_pack(
    pack_path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_dataset: str | None = None,
) -> dict[int, ControlCellData]:
    """Load and strictly validate a portable `controls_pack.json` into `{cell_idx: ControlCellData}`."""
    p = Path(pack_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Controls pack not found: {p}")
    if expected_sha256 is not None:
        actual = compute_file_sha256(p)
        if actual != expected_sha256:
            raise ValueError(
                f"Controls pack SHA-256 mismatch at {p}: expected {expected_sha256}, got {actual}."
            )
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Malformed controls pack '{p.name}': top-level JSON must be an object.")
    for req_key in ("schema_version", "dataset", "genes", "cells"):
        if req_key not in raw:
            raise ValueError(f"Malformed controls pack '{p.name}': missing required key '{req_key}'.")

    raw_sv = raw["schema_version"]
    if not isinstance(raw_sv, str) or raw_sv != CONTROLS_PACK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported controls pack schema_version {raw_sv!r} in '{p.name}' "
            f"(expected string '{CONTROLS_PACK_SCHEMA_VERSION}')."
        )

    ds = str(raw["dataset"]).strip().lower()
    if ds not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{ds}' in controls pack '{p.name}'.")
    if expected_dataset is not None and ds != expected_dataset.strip().lower():
        raise ValueError(
            f"Controls pack dataset mismatch: pack declares '{ds}', manifest expects '{expected_dataset}'."
        )

    qual_status = str(raw.get("qualification_status") or "")
    if qual_status not in VALID_QUALIFICATION_STATUSES:
        raise ValueError(
            f"Invalid qualification_status '{qual_status}' in controls pack '{p.name}'; "
            f"must be one of {sorted(VALID_QUALIFICATION_STATUSES)}."
        )
    if qual_status == "scale_validated" and not isinstance(raw.get("qualification_evidence"), dict):
        raise ValueError(
            f"Controls pack '{p.name}' claims qualification_status='scale_validated' without "
            "valid qualification_evidence."
        )

    genes = _normalize_and_validate_genes(raw["genes"])
    n_genes = len(genes)
    declared_sha = raw.get("gene_order_sha256")
    actual_genes_sha = compute_gene_order_sha256(genes)
    if not declared_sha or str(declared_sha) != actual_genes_sha:
        raise ValueError(
            f"Controls pack gene_order_sha256 missing or mismatch: declared {declared_sha!r}, computed {actual_genes_sha}."
        )

    global_mask_raw = raw.get("measured_mask")
    if global_mask_raw is not None:
        global_mask_arr = np.asarray(
            _validate_strict_bool_mask(global_mask_raw, n_genes, f"global measured_mask in '{p.name}'"),
            dtype=np.bool_,
        )
    else:
        global_mask_arr = np.ones(n_genes, dtype=np.bool_)

    contract = ASSAY_SCALE_CONTRACTS.get(ds, {})
    nonneg_required = bool(contract.get("nonnegative_scale", True))
    eff_scale = raw.get("expression_scale")

    raw_cells = raw.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError(f"Controls pack '{p.name}' must contain a non-empty 'cells' list.")

    cells: dict[int, ControlCellData] = {}
    for entry in raw_cells:
        if not isinstance(entry, dict) or "cell_idx" not in entry or "expression" not in entry:
            raise ValueError(f"Malformed cell entry in controls pack '{p.name}'.")
        raw_idx = entry["cell_idx"]
        if not _is_strict_int(raw_idx):
            raise ValueError(
                f"Invalid non-integer cell_idx={raw_idx!r} in controls pack '{p.name}'."
            )
        cidx = int(raw_idx)
        if cidx < 0:
            raise ValueError(f"Negative cell_idx={cidx} in controls pack '{p.name}'.")
        if cidx in cells:
            raise ValueError(f"Duplicate cell_idx={cidx} in controls pack '{p.name}'.")

        expr64 = _parse_strict_1d_float_vector(
            entry["expression"], n_genes, f"expression at cell_idx={cidx} in '{p.name}'"
        )
        expr = expr64.astype(np.float32)
        if expr.shape != (n_genes,) or not np.all(np.isfinite(expr)):
            raise ValueError(f"Non-finite/overflow float32 expression at cell_idx={cidx} in '{p.name}'.")
        if nonneg_required and bool(np.any(expr < 0.0)):
            raise ValueError(
                f"Negative expression violates nonnegative scale contract at cell_idx={cidx} in '{p.name}'."
            )

        md_raw = entry.get("mean_delta")
        if md_raw is None:
            md = np.zeros(n_genes, dtype=np.float32)
        else:
            md64 = _parse_strict_1d_float_vector(
                md_raw, n_genes, f"mean_delta at cell_idx={cidx} in '{p.name}'"
            )
            md = md64.astype(np.float32)
            if md.shape != (n_genes,) or not np.all(np.isfinite(md)):
                raise ValueError(f"Non-finite/overflow float32 mean_delta at cell_idx={cidx} in '{p.name}'.")

        mask_raw = entry.get("measured_mask")
        if mask_raw is None:
            mask = global_mask_arr.copy()
        else:
            mask = np.asarray(
                _validate_strict_bool_mask(mask_raw, n_genes, f"measured_mask at cell_idx={cidx} in '{p.name}'"),
                dtype=np.bool_,
            )

        baseline = np.maximum(0.0, expr + md).astype(np.float32)
        if baseline.shape != (n_genes,) or not np.all(np.isfinite(baseline)):
            raise ValueError(f"Non-finite reconstructed baseline at cell_idx={cidx} in '{p.name}'.")

        cell_obj = ControlCellData(
            dataset=ds,
            cell_idx=cidx,
            genes=genes,
            ctrl_expr=expr,
            mean_delta=md,
            baseline=baseline,
            cell_metadata={
                "cell_id": entry.get("cell_id"),
                "control_type": entry.get("control_type"),
                "source_evidence": entry.get("source_evidence"),
                "bio_prep_id": entry.get("bio_prep_id"),
                "qualification_status": qual_status,
                "mean_delta_source": raw.get("mean_delta_source"),
            },
            cell_line=entry.get("cell_line"),
            cell_line_id=entry.get("cell_line_id"),
            expression_scale=eff_scale,
            measured_mask=mask,
            cell_id=entry.get("cell_id"),
            control_type=entry.get("control_type"),
            source_evidence=entry.get("source_evidence"),
            bio_prep_id=entry.get("bio_prep_id"),
            qualification_status=qual_status,
        )

        declared_digest = entry.get("control_digest")
        computed_digest = cell_obj.compute_digest()
        if not isinstance(declared_digest, str) or not declared_digest.strip():
            raise ValueError(
                f"Missing required control_digest for cell_idx={cidx} in controls pack '{p.name}'."
            )
        if declared_digest.strip().lower() != computed_digest:
            raise ValueError(
                f"control_digest mismatch for cell_idx={cidx} in controls pack '{p.name}': "
                f"declared {declared_digest}, computed {computed_digest}."
            )

        cells[cidx] = cell_obj

    if qual_status == "scale_validated":
        qev = raw.get("qualification_evidence")
        loaded_cells_digest = _compute_controls_content_digest(
            [
                (
                    c.cell_line,
                    c.ctrl_expr,
                    c.measured_mask.tolist() if c.measured_mask is not None else global_mask_arr.tolist(),
                )
                for c in cells.values()
            ]
        )
        expected_q_fp = _compute_qualified_controls_fingerprint(
            ds, actual_genes_sha, global_mask_arr.tolist(), loaded_cells_digest
        )
        if (
            not isinstance(qev, dict)
            or qev.get("passed") is not True
            or qev.get("qualification_status") != "scale_validated"
            or qev.get("promotion_eligible") is not True
            or str(qev.get("dataset") or "").strip().lower() != ds
            or qev.get("qualified_controls_sha256") != expected_q_fp
        ):
            raise ValueError(
                f"Controls pack '{p.name}' claims qualification_status='scale_validated' without "
                "valid passing qualification_evidence bound to these exact controls (expressions & per-cell masks)."
            )
    return cells


def generate_sciplex_heldout_split(
    compound_to_pathway: Mapping[str, str],
    *,
    training_compounds: set[str],
    n_strata: int = 3,
    per_stratum: int = 10,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Deterministic Section 4A Endpoint 1 SciPlex 3 held-out compound split generator.

    1. Excludes CellGemma training compounds.
    2. Selects the 3 `pathway_level_1` strata with largest eligible unique-compound counts
       (alphabetical tie-break).
    3. Initializes ONE `np.random.default_rng(42)` once, visits those 3 strata in descending/
       alphabetical order, sorts eligible compounds lexicographically within each stratum,
       and calls `rng.choice(..., size=10, replace=False)` once per stratum (30 total).
    """
    train_norm = {c.strip().lower() for c in training_compounds}
    by_stratum: dict[str, set[str]] = {}
    for comp, pathway in compound_to_pathway.items():
        if comp.strip().lower() in train_norm:
            continue
        p_key = str(pathway).strip()
        if not p_key:
            continue
        by_stratum.setdefault(p_key, set()).add(comp.strip())

    ordered_strata = sorted(by_stratum.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    selected_strata = ordered_strata[:n_strata]
    if len(selected_strata) < n_strata:
        raise ValueError(
            f"Need at least {n_strata} eligible pathway_level_1 strata, found {len(selected_strata)}."
        )

    rng = np.random.default_rng(seed)
    chosen_by_stratum: dict[str, list[str]] = {}
    all_selected: list[str] = []
    for stratum_name, comp_set in selected_strata:
        sorted_comps = sorted(comp_set)
        if len(sorted_comps) < per_stratum:
            raise ValueError(
                f"Stratum '{stratum_name}' has only {len(sorted_comps)} eligible compounds (< {per_stratum})."
            )
        picks = [str(c) for c in rng.choice(sorted_comps, size=per_stratum, replace=False).tolist()]
        chosen_by_stratum[stratum_name] = picks
        all_selected.extend(picks)

    split_sha = hashlib.sha256(
        json.dumps(chosen_by_stratum, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "seed": seed,
        "selected_strata": [s for s, _ in selected_strata],
        "compounds_by_stratum": chosen_by_stratum,
        "selected_compounds": all_selected,
        "n_selected": len(all_selected),
        "split_sha256": split_sha,
    }


@dataclass
class AssayQualificationReport:
    """Section 4A Endpoint 1 qualification result (`scale_validated` vs `reference_unavailable`)."""

    dataset: str
    qualification_status: str  # "scale_validated" | "reference_unavailable"
    passed: bool
    promotion_eligible: bool
    training_overlap_status: str  # "zero_overlap" | "overlap_detected" | "unknown"
    feature_mask_coverage: float
    qualified_controls_sha256: str | None = None
    ks_by_cell_line: dict[str, dict[str, Any]] = field(default_factory=dict)
    heldout_benchmarks: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def qualify_assay_controls(
    dataset: str,
    *,
    imported_genes: Sequence[str],
    reference_genes: Sequence[str],
    imported_controls_by_line: Mapping[str, np.ndarray],
    reference_controls_by_line: Mapping[str, np.ndarray],
    measured_mask: np.ndarray | Sequence[bool],
    heldout_units: Sequence[HeldOutUnit],
    train_units: Sequence[TrainingUnit],
    training_compounds: set[str] | None = None,
    training_compounds_source: str | None = None,
    frozen_split_compounds: set[str] | None = None,
    expected_heldout_pairs: set[tuple[str, str]] | None = None,
    canonical_universe_genes: Sequence[str] | None = None,
    reference_provenance: Mapping[str, Any] | None = None,
    imported_cell_masks_by_line: Mapping[str, Sequence[Sequence[bool]]] | None = None,
    real_weights_verified: bool = False,
    enforce_sciplex_promotion_contract: bool = True,
    n_bootstrap: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> AssayQualificationReport:
    """Evaluate Section 4A Endpoint 1 qualification rules strictly binding reference, split, and overlap.

    Awards `scale_validated` (`promotion_eligible=True`) ONLY when ALL hold:
    1. Unique, duplicate-free, aligned gene IDs (`imported_genes == reference_genes`, matching
       `canonical_universe_genes` when supplied) and strict boolean `measured_mask`.
    2. Verified DMSO reference provenance (`reference_provenance` binding accession e.g. `GSE139944`,
       `provenance_verified=True`, per-line unique `pseudobulk_ids` matching row counts & distinct
       from imported pseudobulk IDs).
    3. Documented non-empty `training_compounds` set with zero compound-level overlap against
       held-out compounds (empty set or None fails).
    4. Unique measured genes aligned to the pinned reference universe cover >= 90% of the pinned
       assay gene count (`18,947` for `sciplex`).
    5. For `sciplex` promotion (`enforce_sciplex_promotion_contract=True`):
       - Dataset is `sciplex` and exact bootstrap `(n_bootstrap=1000, seed=42)`.
       - ALL 3 lines (`A549`, `K562`, `MCF7`) present in controls AND held-out units, `>= 100`
         matched DMSO reference pseudobulks/line.
       - Held-out units declare `dataset == 'sciplex'`, cell lines strictly in `{'A549', 'K562', 'MCF7'}`,
         EXACT match to the frozen 30-compound split (rejecting missing or extra compounds/pairs),
         and zero duplicate `compound x cell_line` units.
       - Real-weight execution evidence (`real_weights_verified=True`).
    6. Per tested cell line, across genes expressed (> 0) in >= 5% of reference vehicle pseudobulks:
       two-sample KS median <= 0.15 AND p95 <= 0.25.
    7. Held-out mean per-unit RMSE improves over `identity (p=c)` by >= 5% (95% bootstrap CI > 0)
       AND mean per-unit `Pearson-Δ` beats BOTH `mean_shift (p=b)` AND fitted disjoint training-only
       `ridge_linear` by >= +0.02 (95% bootstrap CI > 0) using unrounded full-precision statistics.
    """
    ds = dataset.strip().lower()
    contract = ASSAY_SCALE_CONTRACTS.get(ds, {})
    imp_g = [str(g).strip().upper() for g in imported_genes]
    ref_g = [str(g).strip().upper() for g in reference_genes]

    reasons: list[str] = []

    if not imp_g or imp_g != ref_g:
        reasons.append("Imported control genes do not match aligned reference gene IDs/order.")
    if len(set(imp_g)) != len(imp_g):
        reasons.append("Duplicate gene IDs detected in imported_genes (must be unique feature symbols).")
    if len(set(ref_g)) != len(ref_g):
        reasons.append("Duplicate gene IDs detected in reference_genes (must be unique feature symbols).")

    mask_valid = False
    mask_arr = np.array([], dtype=np.bool_)
    try:
        mask_bools = _validate_strict_bool_mask(measured_mask, len(imp_g), "measured_mask")
        mask_arr = np.asarray(mask_bools, dtype=np.bool_)
        mask_valid = True
    except (ValueError, TypeError) as exc:
        reasons.append(str(exc))

    pinned_ref_count = int(contract.get("reference_gene_count") or len(set(ref_g)))
    if ds == "sciplex" and enforce_sciplex_promotion_contract:
        ref_n_genes = 18947
    else:
        ref_n_genes = len(set(ref_g)) if not enforce_sciplex_promotion_contract else pinned_ref_count

    canon_set: set[str] | None = None
    if canonical_universe_genes is not None:
        canon_list = [str(g).strip().upper() for g in canonical_universe_genes if str(g).strip()]
        if len(set(canon_list)) != len(canon_list):
            reasons.append("Duplicate gene IDs detected in canonical_universe_genes.")
        canon_set = set(canon_list)
        if ds == "sciplex" and enforce_sciplex_promotion_contract and len(canon_set) != 18947:
            reasons.append(
                f"SciPlex canonical_universe_genes must contain 18,947 unique genes (got {len(canon_set)})."
            )

    if mask_valid and imp_g:
        if canon_set is not None:
            canon_mask = np.asarray([g in canon_set for g in imp_g], dtype=np.bool_)
            eff_mask_arr = mask_arr & canon_mask
        else:
            eff_mask_arr = mask_arr
        unique_measured_genes = {
            g for g, keep in zip(imp_g, eff_mask_arr, strict=True) if bool(keep)
        }
        n_unique_measured = len(unique_measured_genes)
    else:
        eff_mask_arr = np.array([], dtype=np.bool_)
        n_unique_measured = 0

    coverage = float(n_unique_measured) / float(ref_n_genes) if ref_n_genes > 0 else 0.0
    if coverage < 0.90:
        reasons.append(
            f"Unique measured-feature coverage {coverage:.6f} < 0.90 required ({n_unique_measured}/{ref_n_genes})."
        )

    # Verify compound-level training overlap from actual NON-EMPTY training_compounds set!
    heldout_compounds = {u.compound_id.strip().lower() for u in heldout_units if u.compound_id.strip()}
    if training_compounds is None:
        overlap_status = "unknown"
        reasons.append(
            "Documented non-empty compound-level training_compounds set is required to prove zero training overlap."
        )
    else:
        train_norm = {c.strip().lower() for c in training_compounds if c.strip()}
        if not train_norm:
            overlap_status = "unknown"
            reasons.append(
                "training_compounds set is empty (cannot certify zero training overlap against an empty set)."
            )
        else:
            overlap = heldout_compounds & train_norm
            if overlap:
                overlap_status = "overlap_detected"
                reasons.append(f"Compound-level training overlap detected: {sorted(overlap)[:10]}.")
            else:
                overlap_status = "zero_overlap"

    # Promotion contract checks (SciPlex-specific + reference provenance + bootstrap + real weights)
    if enforce_sciplex_promotion_contract:
        if ds != "sciplex":
            reasons.append(
                f"SciPlex promotion contract is bound strictly to dataset='sciplex' (got '{ds}')."
            )
        if n_bootstrap != BOOTSTRAP_DRAWS or seed != BOOTSTRAP_SEED:
            reasons.append(
                f"Promotion requires prescribed bootstrap settings (n_bootstrap={BOOTSTRAP_DRAWS}, seed={BOOTSTRAP_SEED}); "
                f"got ({n_bootstrap}, {seed})."
            )
        if not training_compounds_source or not str(training_compounds_source).strip():
            reasons.append("Promotion requires documented 'training_compounds_source' provenance.")
        if real_weights_verified is not True:
            reasons.append("Promotion requires boolean real_weights_verified=True execution evidence.")
        if canonical_universe_genes is None:
            reasons.append("SciPlex promotion requires pinned canonical_universe_genes (18,947 unique IDs).")

        # Reference DMSO provenance binding (GSE139944 + GSM4150378, verified flag, per-line ref & imported IDs)
        if not isinstance(reference_provenance, Mapping):
            reasons.append(
                f"SciPlex promotion requires verified reference_provenance (accession={SCIPLEX_REFERENCE_ACCESSION}, "
                f"sample_accession={SCIPLEX_REFERENCE_SAMPLE_ACCESSION}, provenance_verified=True, "
                "pseudobulk_ids_by_line, imported_pseudobulk_ids_by_line)."
            )
        else:
            if reference_provenance.get("provenance_verified") is not True:
                reasons.append("reference_provenance.provenance_verified must be True for promotion.")
            acc = str(reference_provenance.get("accession") or "").strip().upper()
            if acc != SCIPLEX_REFERENCE_ACCESSION:
                reasons.append(
                    f"SciPlex reference_provenance accession must be '{SCIPLEX_REFERENCE_ACCESSION}' (got '{acc}')."
                )
            sample_acc = str(reference_provenance.get("sample_accession") or "").strip().upper()
            if sample_acc != SCIPLEX_REFERENCE_SAMPLE_ACCESSION:
                reasons.append(
                    f"SciPlex reference_provenance sample_accession must be '{SCIPLEX_REFERENCE_SAMPLE_ACCESSION}' (got '{sample_acc}')."
                )
            ref_pb_map = reference_provenance.get("pseudobulk_ids_by_line")
            imp_pb_map = reference_provenance.get("imported_pseudobulk_ids_by_line")
            if not isinstance(ref_pb_map, Mapping):
                reasons.append("reference_provenance must declare per-line 'pseudobulk_ids_by_line'.")
            if not isinstance(imp_pb_map, Mapping):
                reasons.append("reference_provenance must declare per-line 'imported_pseudobulk_ids_by_line'.")
            if isinstance(ref_pb_map, Mapping) and isinstance(imp_pb_map, Mapping):
                lines_to_check = sorted(
                    set(SCIPLEX_REQUIRED_CELL_LINES)
                    | set(imported_controls_by_line)
                    | set(reference_controls_by_line)
                )
                for req_ln in lines_to_check:
                    pb_ids = ref_pb_map.get(req_ln)
                    imp_ids = imp_pb_map.get(req_ln)
                    ref_mat = reference_controls_by_line.get(req_ln)
                    imp_mat = imported_controls_by_line.get(req_ln)
                    if not isinstance(pb_ids, (list, tuple)) or ref_mat is None:
                        reasons.append(f"Missing reference pseudobulk_ids for SciPlex line '{req_ln}'.")
                        continue
                    if not isinstance(imp_ids, (list, tuple)) or imp_mat is None:
                        reasons.append(f"Missing imported pseudobulk_ids for SciPlex line '{req_ln}'.")
                        continue
                    if not all(isinstance(x, str) and bool(x.strip()) for x in pb_ids):
                        reasons.append(
                            f"Reference pseudobulk_ids for '{req_ln}' must all be non-empty strings."
                        )
                        continue
                    if not all(isinstance(x, str) and bool(x.strip()) for x in imp_ids):
                        reasons.append(
                            f"Imported pseudobulk_ids for '{req_ln}' must all be non-empty strings."
                        )
                        continue
                    pb_clean = [x.strip() for x in pb_ids]
                    imp_clean = [x.strip() for x in imp_ids]
                    if len(pb_clean) != len(set(pb_clean)) or len(pb_clean) != np.asarray(ref_mat).shape[0]:
                        reasons.append(
                            f"Reference pseudobulk_ids for '{req_ln}' must be unique and match matrix row count."
                        )
                    if len(imp_clean) != len(set(imp_clean)) or len(imp_clean) != np.asarray(imp_mat).shape[0]:
                        reasons.append(
                            f"Imported pseudobulk_ids for '{req_ln}' must be unique and match matrix row count."
                        )
                    if set(pb_clean) & set(imp_clean):
                        reasons.append(
                            f"Imported and reference controls share identical pseudobulk_ids for '{req_ln}'."
                        )

        missing_lines = [
            ln
            for ln in SCIPLEX_REQUIRED_CELL_LINES
            if ln not in imported_controls_by_line or ln not in reference_controls_by_line
        ]
        extra_lines = sorted(
            (set(imported_controls_by_line) | set(reference_controls_by_line))
            - set(SCIPLEX_REQUIRED_CELL_LINES)
        )
        if missing_lines:
            reasons.append(
                f"SciPlex qualification requires all 3 cell lines {list(SCIPLEX_REQUIRED_CELL_LINES)}; missing: {missing_lines}."
            )
        if extra_lines:
            reasons.append(
                f"SciPlex qualification forbids cell lines outside {list(SCIPLEX_REQUIRED_CELL_LINES)}; unexpected: {extra_lines}."
            )
        if frozen_split_compounds is None:
            reasons.append("SciPlex promotion requires an explicit frozen 30-compound split set.")
        else:
            exp_split = {c.strip().lower() for c in frozen_split_compounds if c.strip()}
            if len(exp_split) != SCIPLEX_REQUIRED_HELDOUT_COMPOUNDS:
                reasons.append(
                    f"Frozen SciPlex split must contain exactly {SCIPLEX_REQUIRED_HELDOUT_COMPOUNDS} compounds (got {len(exp_split)})."
                )
            missing_split = exp_split - heldout_compounds
            extra_split = heldout_compounds - exp_split
            if missing_split:
                reasons.append(
                    f"Held-out cohort missing {len(missing_split)} frozen split compound(s): {sorted(missing_split)[:5]}."
                )
            if extra_split:
                reasons.append(
                    f"Held-out cohort contains {len(extra_split)} extra compound(s) outside the frozen split: "
                    f"{sorted(extra_split)[:5]}."
                )

    ks_by_line: dict[str, dict[str, Any]] = {}
    if not imported_controls_by_line or not reference_controls_by_line:
        reasons.append("Missing imported or matched reference vehicle pseudobulks for KS validation.")
    for line, imp_mat in sorted(imported_controls_by_line.items()):
        ref_mat = reference_controls_by_line.get(line)
        if ref_mat is None:
            reasons.append(f"No matched reference vehicle pseudobulks provided for cell line '{line}'.")
            continue
        imp = np.asarray(imp_mat, dtype=np.float64)
        ref = np.asarray(ref_mat, dtype=np.float64)
        if imp.ndim != 2 or ref.ndim != 2 or imp.shape[1] != len(imp_g) or ref.shape[1] != len(ref_g):
            reasons.append(
                f"Matrix width mismatch for '{line}': imported={imp.shape}, reference={ref.shape}, genes={len(imp_g)}."
            )
            continue
        if not (np.all(np.isfinite(imp)) and np.all(np.isfinite(ref))):
            reasons.append(f"Non-finite values in imported or reference control matrix for '{line}'.")
            continue
        if ds == "sciplex" and enforce_sciplex_promotion_contract and ref.shape[0] != SCIPLEX_EXACT_REF_PSEUDOBULKS_PER_LINE:
            reasons.append(
                f"SciPlex reference for '{line}' has {ref.shape[0]} DMSO pseudobulks "
                f"(exact {SCIPLEX_EXACT_REF_PSEUDOBULKS_PER_LINE} required per Section 4A Endpoint 1)."
            )
            continue
        if not mask_valid or eff_mask_arr.size != ref.shape[1]:
            continue
        expr_frac = np.mean(ref > 0.0, axis=0)
        active_cols = np.where((expr_frac >= 0.05) & eff_mask_arr)[0]
        if active_cols.size == 0:
            reasons.append(f"No genes expressed in >=5% of reference pseudobulks for '{line}'.")
            continue
        ks_vals = np.array(
            [ks_2samp_statistic(imp[:, j], ref[:, j]) for j in active_cols],
            dtype=np.float64,
        )
        med = float(np.median(ks_vals))
        p95 = float(np.percentile(ks_vals, 95))
        line_ok = med <= 0.15 and p95 <= 0.25
        ks_by_line[line] = {
            "n_ref_pseudobulks": int(ref.shape[0]),
            "n_genes_tested": int(active_cols.size),
            "ks_median": med,
            "ks_p95": p95,
            "passed": line_ok,
        }
        if not line_ok:
            reasons.append(
                f"KS check failed for '{line}': median={med:.6f} (<=0.15), p95={p95:.6f} (<=0.25)."
            )

    heldout_bench: dict[str, Any] = {}
    if len(heldout_units) < 2:
        reasons.append("At least 2 held-out units are required to evaluate Endpoint 1 benchmarks.")
    else:
        seen_bio: set[tuple[str, str]] = set()
        dup_bio: list[str] = []
        unit_lines: set[str] = set()
        genes_sha = compute_gene_order_sha256(imp_g) if imp_g else ""
        unit_identity_ok = True
        for u in heldout_units:
            if u.dataset.strip().lower() != ds:
                reasons.append(
                    f"Held-out unit '{u.unit_id}' declares dataset '{u.dataset}' != '{ds}'."
                )
                unit_identity_ok = False
                break
            ln_up = u.cell_line.strip().upper()
            unit_lines.add(ln_up)
            if ds == "sciplex" and enforce_sciplex_promotion_contract and ln_up not in SCIPLEX_REQUIRED_CELL_LINES:
                reasons.append(
                    f"Held-out unit '{u.unit_id}' declares invalid SciPlex cell_line '{u.cell_line}' "
                    f"(must be in {list(SCIPLEX_REQUIRED_CELL_LINES)})."
                )
                unit_identity_ok = False
                break
            bk = (u.compound_id.strip().lower(), ln_up.lower())
            if bk in seen_bio:
                dup_bio.append(f"{u.compound_id}@{u.cell_line}")
            seen_bio.add(bk)
            if imp_g and compute_gene_order_sha256(u.genes) != genes_sha:
                reasons.append(f"Held-out unit '{u.unit_id}' gene order disagrees with control genes.")
                unit_identity_ok = False
                break
        if dup_bio:
            reasons.append(f"Duplicate compound x cell_line units in held-out cohort: {sorted(set(dup_bio))[:5]}.")
        if ds == "sciplex" and enforce_sciplex_promotion_contract:
            missing_ho_lines = [ln for ln in SCIPLEX_REQUIRED_CELL_LINES if ln not in unit_lines]
            if missing_ho_lines:
                reasons.append(
                    f"SciPlex held-out units missing required cell line(s): {missing_ho_lines}."
                )
            if expected_heldout_pairs is not None:
                exp_pairs = {(c.strip().lower(), ln.strip().lower()) for c, ln in expected_heldout_pairs}
                if seen_bio != exp_pairs:
                    reasons.append(
                        f"Held-out compound x cell_line pairs do not exactly match expected frozen cohort "
                        f"(missing={len(exp_pairs - seen_bio)}, extra={len(seen_bio - exp_pairs)})."
                    )

        tr_errors = _validate_train_test_disjoint(
            train_units,
            heldout_units,
            expected_dataset=ds,
            expected_genes_sha=genes_sha,
            expected_n_genes=len(imp_g),
        )
        if tr_errors:
            reasons.extend(tr_errors)
        elif unit_identity_ok and not dup_bio and mask_valid and eff_mask_arr.size == len(imp_g):
            ridge_preds = fit_predict_ridge_baseline(train_units, heldout_units)
            cg_rmse, id_rmse = [], []
            cg_pd, ms_pd, rg_pd = [], [], []
            for u, r_pred in zip(heldout_units, ridge_preds, strict=True):
                c = u.ctrl_expr.astype(np.float64)
                b = u.baseline.astype(np.float64)
                p = u.predicted_expr.astype(np.float64)
                y = u.measured_expr.astype(np.float64)
                if u.measured_mask is not None:
                    try:
                        u_mask = np.asarray(
                            _validate_strict_bool_mask(u.measured_mask, len(imp_g), f"unit '{u.unit_id}' measured_mask"),
                            dtype=np.bool_,
                        )
                    except (ValueError, TypeError) as exc:
                        reasons.append(str(exc))
                        break
                    m = u_mask & eff_mask_arr
                else:
                    m = eff_mask_arr
                if not np.any(m) or not (
                    np.all(np.isfinite(c[m])) and np.all(np.isfinite(b[m]))
                    and np.all(np.isfinite(p[m])) and np.all(np.isfinite(y[m]))
                    and np.all(np.isfinite(r_pred[m]))
                ):
                    reasons.append(f"Non-finite or empty masked values on held-out unit '{u.unit_id}'.")
                    break
                cg_rmse.append(float(np.sqrt(np.mean((p[m] - y[m]) ** 2))))
                id_rmse.append(float(np.sqrt(np.mean((c[m] - y[m]) ** 2))))
                cg_pd.append(pearson_safe(p[m] - c[m], y[m] - c[m]))
                ms_pd.append(pearson_safe(b[m] - c[m], y[m] - c[m]))
                rg_pd.append(pearson_safe(r_pred[m] - c[m], y[m] - c[m]))

            if len(cg_rmse) == len(heldout_units):
                rmse_ci = bootstrap_relative_improvement_ci(
                    np.asarray(id_rmse), np.asarray(cg_rmse), n_draws=n_bootstrap, seed=seed
                )
                if (
                    rmse_ci["inconclusive"]
                    or rmse_ci["point"] is None
                    or rmse_ci["point"] < 0.05
                    or rmse_ci["ci_low"] is None
                    or rmse_ci["ci_low"] <= 0.0
                ):
                    reasons.append(
                        f"Held-out RMSE improvement vs identity failed (>=5%, CI>0): {rmse_ci}."
                    )

                if any(v is None for v in cg_pd) or any(v is None for v in ms_pd):
                    ms_ci = {"point": None, "ci_low": None, "ci_high": None, "inconclusive": True}
                else:
                    ms_ci = bootstrap_percentile_ci(
                        np.asarray(cg_pd, dtype=np.float64) - np.asarray(ms_pd, dtype=np.float64),
                        n_draws=n_bootstrap,
                        seed=seed,
                    )
                if (
                    ms_ci["inconclusive"]
                    or ms_ci["point"] is None
                    or ms_ci["point"] < 0.02
                    or ms_ci["ci_low"] is None
                    or ms_ci["ci_low"] <= 0.0
                ):
                    reasons.append(
                        f"Held-out Pearson-delta vs mean_shift failed (>=+0.02, CI>0): {ms_ci}."
                    )

                if any(v is None for v in cg_pd) or any(v is None for v in rg_pd):
                    rg_ci = {"point": None, "ci_low": None, "ci_high": None, "inconclusive": True}
                else:
                    rg_ci = bootstrap_percentile_ci(
                        np.asarray(cg_pd, dtype=np.float64) - np.asarray(rg_pd, dtype=np.float64),
                        n_draws=n_bootstrap,
                        seed=seed,
                    )
                if (
                    rg_ci["inconclusive"]
                    or rg_ci["point"] is None
                    or rg_ci["point"] < 0.02
                    or rg_ci["ci_low"] is None
                    or rg_ci["ci_low"] <= 0.0
                ):
                    reasons.append(
                        f"Held-out Pearson-delta vs ridge_linear failed (>=+0.02, CI>0): {rg_ci}."
                    )

                heldout_bench = {
                    "n_units": len(heldout_units),
                    "rmse_vs_identity_rel": rmse_ci,
                    "pearson_delta_vs_mean_shift": ms_ci,
                    "pearson_delta_vs_ridge_linear": rg_ci,
                }

    q_ctrl_sha: str | None = None
    if imp_g and mask_valid and mask_arr.size == len(imp_g) and imported_controls_by_line:
        cells_for_fp: list[tuple[str | None, np.ndarray, Sequence[bool]]] = []
        raw_mask_list = mask_arr.tolist()
        valid_mats = True
        for ln, imp_mat in sorted(imported_controls_by_line.items()):
            arr = np.asarray(imp_mat, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != len(imp_g) or not np.all(np.isfinite(arr)):
                valid_mats = False
                break
            line_cell_masks = (
                imported_cell_masks_by_line.get(ln)
                if imported_cell_masks_by_line is not None
                else None
            )
            if line_cell_masks is not None and len(line_cell_masks) != arr.shape[0]:
                reasons.append(
                    f"imported_cell_masks_by_line['{ln}'] length ({len(line_cell_masks)}) != row count ({arr.shape[0]})."
                )
                valid_mats = False
                break
            for row_i in range(arr.shape[0]):
                if line_cell_masks is not None:
                    try:
                        row_mask_list = _validate_strict_bool_mask(
                            line_cell_masks[row_i],
                            len(imp_g),
                            f"imported_cell_masks_by_line['{ln}'][{row_i}]",
                        )
                    except (ValueError, TypeError) as exc:
                        reasons.append(str(exc))
                        valid_mats = False
                        break
                else:
                    row_mask_list = raw_mask_list
                cells_for_fp.append((ln, arr[row_i], row_mask_list))
            if not valid_mats:
                break
        if valid_mats and cells_for_fp:
            q_ctrl_sha = _compute_qualified_controls_fingerprint(
                ds,
                compute_gene_order_sha256(imp_g),
                raw_mask_list,
                _compute_controls_content_digest(cells_for_fp),
            )
    passed = len(reasons) == 0
    promotion_eligible = (
        passed
        and enforce_sciplex_promotion_contract
        and ds == "sciplex"
        and (real_weights_verified is True)
    )
    return AssayQualificationReport(
        dataset=ds,
        qualification_status="scale_validated" if promotion_eligible else "reference_unavailable",
        passed=passed,
        promotion_eligible=promotion_eligible,
        training_overlap_status=overlap_status,
        feature_mask_coverage=coverage,
        qualified_controls_sha256=q_ctrl_sha,
        ks_by_cell_line=ks_by_line,
        heldout_benchmarks=heldout_bench,
        reasons=reasons,
    )

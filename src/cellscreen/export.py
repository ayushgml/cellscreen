"""AnnData `.h5ad` export for downstream scanpy / pertpy / cell-eval2 workflows (WS-2 Gate 3).

Exports validated `vectors/*.npz` arrays into a clean `.h5ad` file containing:
- `X`: float32 expression matrix (`predicted_expr` for perturbations + explicit control rows)
- `layers`: `ctrl_expr`, `baseline`, `predicted_expr`, `predicted_lfc`, `model_increment`,
  and `measured_mask` (per-observation bool matrix preserving heterogeneous control masks!)
- `obs`: perturbation identity, `is_control`, modality, dataset, cell line, provenance, dose metadata,
  and control-sourced `bio_prep_id` / `cell_id` / `control_type`
- `var`: `gene_symbol`, `measured` (all-obs measured), `measured_any` (any-obs measured)
- `uns["cellscreen"]`: run provenance, schema_version, gene_order_sha256, expression_scale
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.analytics import decode_gene_array
from cellscreen.store import RunStore, compute_gene_order_sha256


def build_h5ad_payload(
    run_dir: str | Path,
    *,
    include_controls: bool = True,
    allow_mixed_provenance: bool = False,
) -> dict[str, Any]:
    """Assemble validated float32 matrices, per-observation masks, and control provenance for `.h5ad`."""
    store = RunStore(run_dir)
    manifest = store.load_manifest()
    require_sha = manifest.schema_version != "1.0"
    latest = store.load_latest_results(
        require_valid_vectors=False,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    pack_cells = (
        store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
    )

    spec_map = {s.item_id: s for s in manifest.perturbations}
    canonical_genes: list[str] | None = None
    canonical_sha: str | None = None

    obs_rows: list[dict[str, Any]] = []
    ctrl_rows: list[np.ndarray] = []
    base_rows: list[np.ndarray] = []
    pred_rows: list[np.ndarray] = []
    lfc_rows: list[np.ndarray] = []
    inc_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    seen_control_keys: set[tuple[int, str | None]] = set()

    for spec in manifest.perturbations:
        rec = latest.get(spec.item_id)
        if rec is None or rec.status != "ok":
            continue
        val = store.validate_record_vector(rec, require_sha256=require_sha)
        if not val.is_valid:
            raise ValueError(
                f"Cannot export invalid or gene-order-mismatched item '{rec.item_id}': "
                f"{val.error or 'vector validation failed'}."
            )
        vecs = store.load_vectors(rec.item_id, record=rec)
        genes = decode_gene_array(vecs["genes"])
        g_sha = compute_gene_order_sha256(genes)
        if canonical_genes is None:
            canonical_genes = genes
            canonical_sha = g_sha
        elif g_sha != canonical_sha:
            raise ValueError(
                f"Cannot export mixed gene orders into one .h5ad matrix: item '{rec.item_id}' "
                f"has gene_order_sha256={g_sha} != {canonical_sha}."
            )

        c = vecs["ctrl_expr"].astype(np.float32)
        b = vecs["baseline"].astype(np.float32)
        p = vecs["predicted_expr"].astype(np.float32)
        lfc = vecs["predicted_lfc"].astype(np.float32)
        inc = (p - b).astype(np.float32)

        # Resolve per-observation measured mask & control preparation provenance from verified control pack
        ctrl_obj = None
        if manifest.controls_pack_file:
            if pack_cells is None or rec.cell_idx not in pack_cells:
                raise KeyError(
                    f"cell_idx={rec.cell_idx} for item '{rec.item_id}' missing from controls pack "
                    f"'{manifest.controls_pack_file}' (refusing to default to all-measured)."
                )
            ctrl_obj = pack_cells[rec.cell_idx]
            if (
                ctrl_obj.cell_line
                and rec.cell_line
                and ctrl_obj.cell_line.strip().lower() != rec.cell_line.strip().lower()
            ):
                raise ValueError(
                    f"Cell line mismatch for item '{rec.item_id}' (cell_idx={rec.cell_idx}): "
                    f"result declares '{rec.cell_line}', controls pack declares '{ctrl_obj.cell_line}'."
                )
            if (
                ctrl_obj.cell_line_id
                and rec.cell_line_id
                and ctrl_obj.cell_line_id.strip().upper() != rec.cell_line_id.strip().upper()
            ):
                raise ValueError(
                    f"Cell line ID mismatch for item '{rec.item_id}' (cell_idx={rec.cell_idx}): "
                    f"result declares '{rec.cell_line_id}', controls pack declares '{ctrl_obj.cell_line_id}'."
                )
        if ctrl_obj is not None and ctrl_obj.measured_mask is not None:
            obs_mask = np.asarray(ctrl_obj.measured_mask, dtype=np.bool_)
        else:
            obs_mask = np.ones(len(genes), dtype=np.bool_)

        ctrl_bio_prep = (ctrl_obj.bio_prep_id or "") if ctrl_obj is not None else ""
        ctrl_cell_id = (ctrl_obj.cell_id or f"cell_{rec.cell_idx}") if ctrl_obj is not None else f"cell_{rec.cell_idx}"
        ctrl_type = (ctrl_obj.control_type or "vehicle") if ctrl_obj is not None else "vehicle"
        ctrl_cell_line = (ctrl_obj.cell_line if (ctrl_obj is not None and ctrl_obj.cell_line) else rec.cell_line) or ""
        ctrl_cell_line_id = (
            (ctrl_obj.cell_line_id if (ctrl_obj is not None and ctrl_obj.cell_line_id) else rec.cell_line_id) or ""
        )

        # Emit one explicit control observation per distinct (cell_idx, control_sha256)
        ctrl_key = (rec.cell_idx, rec.control_sha256)
        if include_controls and ctrl_key not in seen_control_keys:
            seen_control_keys.add(ctrl_key)
            obs_rows.append(
                {
                    "obs_id": f"ctrl_{rec.cell_idx}_{(rec.control_sha256 or 'default')[:8]}",
                    "item_id": f"control_cell_{rec.cell_idx}",
                    "perturbation": "control",
                    "is_control": True,
                    "modality": "control",
                    "dataset": rec.dataset,
                    "cell_idx": int(rec.cell_idx),
                    "cell_id": ctrl_cell_id,
                    "control_type": ctrl_type,
                    "cell_line": ctrl_cell_line,
                    "cell_line_id": ctrl_cell_line_id,
                    "expression_scale": rec.expression_scale or "",
                    "execution_fingerprint": rec.execution_fingerprint or "",
                    "condition_sha256": "",
                    "control_sha256": rec.control_sha256 or "",
                    "provenance_status": rec.provenance_status,
                    "seed": -1,
                    "compound_id": "control",
                    "dose_value": float("nan"),
                    "dose_unit": "",
                    "exposure_hours": float("nan"),
                    "bio_prep_id": ctrl_bio_prep,
                }
            )
            ctrl_rows.append(c)
            base_rows.append(c)
            pred_rows.append(c)
            lfc_rows.append(np.zeros_like(c, dtype=np.float32))
            inc_rows.append(np.zeros_like(c, dtype=np.float32))
            mask_rows.append(obs_mask)

        meta = spec_map[rec.item_id].metadata if rec.item_id in spec_map else {}
        obs_rows.append(
            {
                "obs_id": rec.item_id,
                "item_id": rec.item_id,
                "perturbation": rec.label,
                "is_control": False,
                "modality": rec.modality,
                "dataset": rec.dataset,
                "cell_idx": int(rec.cell_idx),
                "cell_id": ctrl_cell_id,
                "control_type": ctrl_type,
                "cell_line": ctrl_cell_line,
                "cell_line_id": ctrl_cell_line_id,
                "expression_scale": rec.expression_scale or "",
                "execution_fingerprint": rec.execution_fingerprint or "",
                "condition_sha256": rec.condition_sha256 or "",
                "control_sha256": rec.control_sha256 or "",
                "provenance_status": rec.provenance_status,
                "seed": int(rec.effective_seed) if rec.effective_seed is not None else -1,
                "compound_id": str(meta.get("compound_id") or spec.drug_name or rec.label),
                "dose_value": float(meta["dose_value"]) if meta.get("dose_value") is not None else float("nan"),
                "dose_unit": str(meta.get("dose_unit") or ""),
                "exposure_hours": (
                    float(meta["exposure_hours"]) if meta.get("exposure_hours") is not None else float("nan")
                ),
                "bio_prep_id": str(meta.get("bio_prep_id") or ctrl_bio_prep),
            }
        )
        ctrl_rows.append(c)
        base_rows.append(b)
        pred_rows.append(p)
        lfc_rows.append(lfc)
        inc_rows.append(inc)
        mask_rows.append(obs_mask)

    if not obs_rows or canonical_genes is None:
        raise ValueError(f"No valid completed perturbations available to export in {store.run_dir}.")

    mask_mat = np.vstack(mask_rows).astype(np.bool_)
    var_measured_all = np.all(mask_mat, axis=0)
    var_measured_any = np.any(mask_mat, axis=0)

    return {
        "genes": canonical_genes,
        "gene_order_sha256": canonical_sha,
        "obs_rows": obs_rows,
        "var_measured": var_measured_all,
        "var_measured_any": var_measured_any,
        "X": np.vstack(pred_rows).astype(np.float32),
        "layers": {
            "ctrl_expr": np.vstack(ctrl_rows).astype(np.float32),
            "baseline": np.vstack(base_rows).astype(np.float32),
            "predicted_expr": np.vstack(pred_rows).astype(np.float32),
            "predicted_lfc": np.vstack(lfc_rows).astype(np.float32),
            "model_increment": np.vstack(inc_rows).astype(np.float32),
            "measured_mask": mask_mat,
        },
        "uns": {
            "cellscreen": {
                "run_id": manifest.run_id,
                "dataset": manifest.dataset,
                "schema_version": manifest.schema_version,
                "gene_order_sha256": canonical_sha or "",
                "exported_at": datetime.now(UTC).isoformat(),
            }
        },
    }


def export_run_h5ad(
    run_dir: str | Path,
    output_path: str | Path,
    *,
    include_controls: bool = True,
    allow_mixed_provenance: bool = False,
) -> Path:
    """Export validated run vectors, layers, and per-observation masks to AnnData `.h5ad`."""
    try:
        import anndata as ad
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Exporting .h5ad requires the optional '[anndata]' dependencies (`anndata`, `h5py`, `pandas`). "
            "Install with: `pip install 'cellscreen[anndata]'` or `uv pip install anndata h5py pandas`."
        ) from exc

    payload = build_h5ad_payload(
        run_dir,
        include_controls=include_controls,
        allow_mixed_provenance=allow_mixed_provenance,
    )
    obs_df = pd.DataFrame(payload["obs_rows"]).set_index("obs_id")
    var_df = pd.DataFrame(
        {
            "gene_symbol": payload["genes"],
            "measured": payload["var_measured"],
            "measured_any": payload["var_measured_any"],
        },
        index=payload["genes"],
    )
    adata = ad.AnnData(
        X=payload["X"],
        obs=obs_df,
        var=var_df,
        layers=payload["layers"],
        uns=payload["uns"],
    )
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)
    return out

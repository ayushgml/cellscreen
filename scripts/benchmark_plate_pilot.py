"""Reproducible Section 4A Endpoint 6 Plate Selection Pilot Benchmark Runner.

Evaluates CellScreen's frozen-weight plate selector against ``random``, ``top_score``,
and ``diversity_only`` across 20 repeated splits (``default_rng(42)``) for BOTH ``96-well``
and ``24-well`` plate formats, persisting split membership, selections, MoA conflicts,
and per-split outcomes to JSON.

Usage:
    uv run python scripts/benchmark_plate_pilot.py --pool <pool.json> --manifest <manifest.json> --out <results.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from cellscreen.plate import (
    PilotBenchmarkManifest,
    PilotPoolItem,
    evaluate_plate_pilot,
)


def load_pilot_pool(path: Path) -> list[PilotPoolItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Pilot pool JSON must be a non-empty list of item objects.")
    items: list[PilotPoolItem] = []
    for entry in raw:
        items.append(
            PilotPoolItem(
                item_id=str(entry["item_id"]),
                compound_id=str(entry["compound_id"]),
                label=str(entry.get("label") or entry["item_id"]),
                predicted_score=float(entry["predicted_score"]),
                measured_score=float(entry["measured_score"]),
                dmso_mean=float(entry["dmso_mean"]),
                dmso_sd=float(entry["dmso_sd"]),
                p_minus_b=np.asarray(entry["p_minus_b"], dtype=np.float64),
                dose_um=float(entry["dose_um"]) if entry.get("dose_um") is not None else None,
                stability=float(entry["stability"]) if entry.get("stability") is not None else None,
                measured_mask=(
                    np.asarray(entry["measured_mask"], dtype=np.bool_)
                    if entry.get("measured_mask") is not None
                    else None
                ),
                gene_order_sha256=(
                    str(entry["gene_order_sha256"])
                    if entry.get("gene_order_sha256") is not None
                    else None
                ),
                server_backend=entry.get("server_backend"),
                server_model=entry.get("server_model"),
                checkpoint_sha256=entry.get("checkpoint_sha256"),
                chembl_v34_mechanism=entry.get("chembl_v34_mechanism"),
                sciplex_pathway=entry.get("sciplex_pathway"),
            )
        )
    return items


def load_benchmark_manifest(path: Path) -> tuple[PilotBenchmarkManifest, list[str] | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_pv = raw.get("predictions_provenance_verified", False)
    if not isinstance(raw_pv, bool):
        raise TypeError(
            f"predictions_provenance_verified must be a JSON boolean, got {type(raw_pv).__name__}."
        )
    manifest = PilotBenchmarkManifest(
        dataset=str(raw["dataset"]),
        accession=str(raw["accession"]),
        pool_sha256=str(raw["pool_sha256"]),
        dmso_reference_sha256=str(raw["dmso_reference_sha256"]),
        moa_table_source=str(raw["moa_table_source"]),
        moa_table_sha256=str(raw["moa_table_sha256"]),
        training_compounds_source=str(raw["training_compounds_source"]),
        training_compounds_sha256=str(raw["training_compounds_sha256"]),
        predictions_provenance_verified=raw_pv,
        canonical_splits_sha256=raw.get("canonical_splits_sha256"),
    )
    train_compounds = raw.get("training_compounds")
    return manifest, ([str(c) for c in train_compounds] if isinstance(train_compounds, list) else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 4A Endpoint 6 plate pilot benchmark.")
    parser.add_argument("--pool", type=Path, required=True, help="Frozen pilot pool JSON")
    parser.add_argument("--manifest", type=Path, default=None, help="Frozen PilotBenchmarkManifest JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output benchmark results JSON")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pool = load_pilot_pool(args.pool)
    manifest: PilotBenchmarkManifest | None = None
    training_compounds: list[str] | None = None
    if args.manifest is not None:
        manifest, training_compounds = load_benchmark_manifest(args.manifest)

    results: dict[str, Any] = {
        "schema_version": "1.0",
        "endpoint": "4A.6_plate_selection_pilot_suite",
        "formats": {},
    }
    for fmt in ("96-well", "24-well"):
        results["formats"][fmt] = evaluate_plate_pilot(
            pool,
            plate_format=fmt,  # type: ignore[arg-type]
            training_compounds=training_compounds,
            training_compounds_source=manifest.training_compounds_source if manifest else None,
            benchmark_manifest=manifest,
            seed=args.seed,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

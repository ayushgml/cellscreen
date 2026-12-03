#!/usr/bin/env python3
"""Reproducible cold NPZ + CPU linear-program & report benchmark for CellScreen (WS-4).

Measures wall-clock latency and peak RSS in a fresh Python process for:
1. NPZ vector validation + loading across all completed items in a run directory.
2. Offline WS-2 fixed-universe linear program & Szalai sensitivity decomposition.
3. Full interactive HTML report generation (`report.html` byte size & build time).

Usage:
    uv run python scripts/benchmark_cpu_npz.py runs/tahoe-local-q8
    uv run python scripts/benchmark_cpu_npz.py --synthetic 100
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from cellscreen.analytics import analyze_run
from cellscreen.report import MAX_REPORT_BYTES_100_ITEMS, generate_report
from cellscreen.schemas import (
    PerturbationSpec,
    RunManifest,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
)
from cellscreen.store import RunStore, compute_gene_order_sha256


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return round(usage / divisor, 2)


def _create_synthetic_run(run_dir: Path, n_items: int, n_genes: int = 19_720) -> RunStore:
    if n_genes < 4:
        raise ValueError(f"--genes must be >= 4 (got {n_genes})")
    rng = np.random.default_rng(42)
    genes = [f"GENE{i}" for i in range(n_genes)]
    genes[0], genes[1], genes[2], genes[3] = "ISG15", "IFIT2", "BAX", "MKI67"
    specs = [
        PerturbationSpec(
            label=f"Compound {i}",
            modality="small_molecule",
            drug_name=f"Comp{i}",
            smiles="CCO",
            concentration=f"{i + 1} uM",
        )
        for i in range(n_items)
    ]
    manifest = RunManifest(
        run_id=f"bench-{n_items}",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-benchmark",
        expected_genes_sha256=compute_gene_order_sha256(genes),
        perturbations=specs,
    )
    store = RunStore(run_dir)
    store.init(manifest)
    ctrl = rng.uniform(0.0, 3.0, size=n_genes).astype(np.float32)
    base = np.maximum(0.0, ctrl + rng.normal(0.0, 0.1, size=n_genes)).astype(np.float32)
    k_pert = min(40, n_genes)
    for spec in manifest.perturbations:
        pred = base.copy()
        pred[:k_pert] = np.maximum(
            0.0, base[:k_pert] + rng.normal(0.0, 0.4, size=k_pert)
        ).astype(np.float32)
        lfc = (pred - ctrl).astype(np.float32)
        cfg_fp = compute_config_fingerprint(manifest, spec)
        cond_sha = compute_condition_digest(manifest, spec)
        rel_path = store.allocate_immutable_vector_path(spec.item_id, cfg_fp)
        rel, sha = store.save_vectors_with_digest(
            spec.item_id, genes, ctrl, base, pred, lfc, rel_path=rel_path, allow_overwrite=False
        )
        store.append_result(
            ScreenResultRecord(
                item_id=spec.item_id,
                label=spec.label,
                modality=spec.modality,
                dataset="tahoe",
                cell_idx=0,
                status="ok",
                raw_text="+ISG15 -IFIT2",
                up_genes=["ISG15"],
                down_genes=["IFIT2"],
                n_up=1,
                n_down=1,
                max_abs_lfc=float(np.max(np.abs(lfc))),
                max_abs_model_increment=float(np.max(np.abs(pred - base))),
                l2_lfc=float(np.linalg.norm(lfc.astype(np.float64))),
                l2_model_increment=float(np.linalg.norm((pred - base).astype(np.float64))),
                condition_sha256=cond_sha,
                execution_fingerprint=cfg_fp,
                config_fingerprint=cfg_fp,
                vector_file=rel,
                vector_sha256=sha,
                provenance_status="recorded",
            )
        )
    return store


def benchmark_run(run_dir: Path, *, expected_items: int | None = None) -> dict[str, object]:
    store = RunStore(run_dir)
    manifest = store.load_manifest()
    expected_ids = {spec.item_id for spec in manifest.perturbations}
    if expected_items is not None and len(expected_ids) != expected_items:
        raise RuntimeError(
            f"Manifest item count mismatch: expected {expected_items}, got {len(expected_ids)}."
        )

    t0 = time.perf_counter()
    latest = store.load_latest_results(require_valid_vectors=True)
    validated_ids = {item_id for item_id, rec in latest.items() if rec.status == "ok"}
    n_valid = len(validated_ids)
    t_validate_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if validated_ids != expected_ids:
        missing = sorted(expected_ids - validated_ids)
        extra = sorted(validated_ids - expected_ids)
        raise RuntimeError(
            f"Benchmark validation failed: validated IDs ({n_valid}) != expected manifest IDs "
            f"({len(expected_ids)}); missing={missing[:5]}, extra={extra[:5]}."
        )

    t1 = time.perf_counter()
    analyze_run(store, records_snapshot=latest, write_sidecar=False)
    t_analyze_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    with tempfile.TemporaryDirectory() as tmp_out:
        out_html = Path(tmp_out) / "report.html"
        t2 = time.perf_counter()
        generate_report(run_dir, output_path=out_html)
        t_report_ms = round((time.perf_counter() - t2) * 1000.0, 2)
        report_bytes = out_html.stat().st_size

    return {
        "run_id": manifest.run_id,
        "dataset": manifest.dataset,
        "timing_mode": "fresh_process_warm_os_page_cache",
        "n_valid_items": n_valid,
        "validate_and_load_ms": t_validate_ms,
        "analyze_programs_ms": t_analyze_ms,
        "generate_report_ms": t_report_ms,
        "report_bytes": report_bytes,
        "within_100_item_ceiling": report_bytes <= MAX_REPORT_BYTES_100_ITEMS,
        "peak_rss_mb": _peak_rss_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark NPZ validation, WS-2 analytics, and report generation in a fresh process."
    )
    parser.add_argument("run_dir", nargs="?", help="Existing run directory to benchmark")
    parser.add_argument("--synthetic", type=int, default=None, help="Generate & benchmark a synthetic N-item run")
    parser.add_argument("--genes", type=int, default=19_720, help="Gene count for synthetic benchmark (>= 4)")
    parser.add_argument("--expected-items", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.synthetic is not None:
        with tempfile.TemporaryDirectory() as tmp:
            bench_dir = Path(tmp) / "synthetic-bench"
            _create_synthetic_run(bench_dir, args.synthetic, args.genes)
            # Run measurement inside a fresh child Python process so no in-process caches carry over
            out = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(bench_dir),
                    "--expected-items",
                    str(args.synthetic),
                ],
                text=True,
            )
            print(out.strip())
            return
    if args.run_dir:
        result = benchmark_run(Path(args.run_dir), expected_items=args.expected_items)
        print(json.dumps(result, indent=2))
        return
    parser.error("Provide either <run_dir> or --synthetic N")


if __name__ == "__main__":
    main()

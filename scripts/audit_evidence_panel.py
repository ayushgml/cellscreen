"""Audit real-weight demo runs against the v0.3.0 panel specification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cellscreen.analytics import normalize_dose_to_um, parse_concentration_string
from cellscreen.evidence import EVIDENCE_FILE, cell_key, compound_key
from cellscreen.server import compute_checkpoint_sha256
from cellscreen.store import RunStore, compute_file_sha256


def audit_panel(root: Path, spec: dict[str, Any], checkpoint_sha: str | None) -> dict[str, Any]:
    checked = []
    pending = []
    failures = []
    expected_total = 0
    for panel in spec["panels"]:
        dataset = panel["dataset"]
        treatments = {
            (compound_key(t["drug"]), t["dose_um"]) for t in panel["treatments"]
        }
        for line, cell_line_id in panel["cell_lines"].items():
            expected_total += len(treatments)
            name = f"v030-{dataset}-{line.lower()}"
            store = RunStore(root / name)
            if not store.exists():
                pending.append({"run": name, "not_initialized": len(treatments)})
                continue
            status = store.status()
            if status.failed or status.invalid_vector_ids:
                failures.append({
                    "run": name, "failed": status.failed_ids,
                    "invalid_vectors": status.invalid_vector_ids,
                })
            if not status.is_complete:
                pending.append({"run": name, "completed": status.completed, "pending": status.pending})
                continue
            evidence_path = store.run_dir / EVIDENCE_FILE
            if not evidence_path.is_file():
                pending.append({"run": name, "missing_evidence": True})
                continue
            try:
                evidence = json.loads(evidence_path.read_bytes())
                if evidence["manifest_sha256"] != compute_file_sha256(store.manifest_path):
                    raise ValueError("Stale evidence manifest SHA-256")
                manifest = store.load_manifest()
                recent = store.load_latest_results(require_valid_vectors=True)
                items = {item["item_id"]: item for item in evidence["items"]}
                found = set()
                for condition in manifest.perturbations:
                    record = recent[condition.item_id]
                    item = items[condition.item_id]
                    profile, = [match for match in item["matches"] if (
                        match["source"] == dataset and match["match"] == "exact_condition"
                    )]
                    dose = normalize_dose_to_um(*parse_concentration_string(condition.concentration))
                    key = (compound_key(condition.drug_name), dose)
                    if key in found or key not in treatments:
                        raise ValueError(f"Unexpected or repeated treatment {key}")
                    evidence_line = cell_key(profile["cell_line_id"] or profile["cell_line"])
                    if record.cell_line_id != cell_line_id or evidence_line != cell_line_id:
                        raise ValueError(f"Wrong cell line for {condition.label}")
                    if record.server_backend != "mlx" or not record.checkpoint_sha256:
                        raise ValueError(f"Missing real MLX checkpoint provenance for {condition.label}")
                    if checkpoint_sha is not None and record.checkpoint_sha256 != checkpoint_sha:
                        raise ValueError(f"Unexpected MLX checkpoint for {condition.label}")
                    if profile["release"] != panel["release"] or profile["exposure_hours"] != panel["exposure_hours"]:
                        raise ValueError(f"Wrong reference release or exposure for {condition.label}")
                    if record.effective_seed != spec["sampling"]["seed"] or (
                        record.effective_max_tokens != spec["sampling"]["max_new_tokens"]
                        or record.effective_temperature != spec["sampling"]["temperature"]
                    ):
                        raise ValueError(f"Unexpected sampling configuration for {condition.label}")
                    if item["vector_sha256"] != record.vector_sha256 or not profile["shared_genes"]:
                        raise ValueError(f"Missing or stale vector comparison for {condition.label}")
                    if dataset == "sciplex" and profile["replicates"] != len(panel["replicate_labels"]):
                        raise ValueError(f"Missing measured preparation for {condition.label}")
                    if not profile["metrics"] or profile["metrics"]["cellgemma"]["rmse"] is None:
                        raise ValueError(f"No scale-aligned measured comparison for {condition.label}")
                    found.add(key)
                    checked.append({
                        "dataset": dataset, "cell_line": line, "cell_line_id": cell_line_id,
                        "drug": condition.drug_name, "dose_um": dose,
                        "source": profile["release"], "source_sha256": profile["reference_sha256"],
                        "checkpoint_sha256": record.checkpoint_sha256,
                        "vector_sha256": record.vector_sha256,
                        "asset_revision": record.asset_revision, "decoder_sha256": record.decoder_sha256,
                        "control_sha256": record.control_sha256, "finish_reason": record.finish_reason,
                        "shared_genes": profile["shared_genes"], "replicates": profile["replicates"],
                        "training_overlap": profile["training_overlap"], "metrics": profile["metrics"],
                    })
                if found != treatments:
                    raise ValueError("Run does not contain every planned treatment")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                failures.append({"run": name, "error": str(exc)})
    return {
        "expected_conditions": expected_total,
        "checked_conditions": len(checked),
        "verified_checkpoint_sha256": checkpoint_sha,
        "complete": bool(checkpoint_sha and len(checked) == expected_total and not (failures or pending)),
        "pending": pending,
        "failures": failures,
        "results": checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--spec", type=Path, default=Path("examples/workflows/v030-panels.json"),
    )
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/cellgemma-e4b-mlx-4bit-pleq8"))
    args = parser.parse_args()
    spec = json.loads(args.spec.read_bytes())
    checkpoint_sha = None
    if args.require_complete:
        meta = json.loads((args.checkpoint / "cellscreen_quant_meta.json").read_bytes())
        if meta.get("recipe") != spec["sampling"]["quantization"]:
            parser.error("The checkpoint quantization recipe differs from the panel specification.")
        checkpoint_sha = compute_checkpoint_sha256(str(args.checkpoint))
        if not checkpoint_sha:
            parser.error("A readable local MLX checkpoint is required for the complete audit.")
    result = audit_panel(args.runs, spec, checkpoint_sha)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_complete and not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

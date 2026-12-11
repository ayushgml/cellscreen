"""Local measured RNA profiles and comparison with saved CellScreen predictions."""

from __future__ import annotations

import ast
import html
import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cellscreen.analytics import (
    _UNESTABLISHED_SCALES,
    _resolve_spec_dose_um,
    _validate_exposure_hours,
    normalize_dose_to_um,
)
from cellscreen.eval import (
    HeldOutUnit,
    TrainingUnit,
    fit_predict_ridge_baseline,
    load_training_units,
    spearman_average_rank,
)
from cellscreen.schemas import ScreenResultRecord
from cellscreen.store import (
    RunStore,
    acquire_path_lock,
    compute_file_sha256,
    compute_gene_order_sha256,
)

EVIDENCE_FILE = "measured_evidence.json"
LAB_EVIDENCE_FILE = "lab_validation.json"
PLATE_RESULTS_FILE = "plate_results.json"
SOURCE_URLS = {
    "tahoe": "https://huggingface.co/datasets/tahoebio/Tahoe-100M",
    "sciplex": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944",
    "lab": None,
}

# Curated synonyms for the bundled examples. Unlisted identities use exact normalized names.
COMPOUND_ALIASES = {
    "saha": "vorinostat",
    "suberoylanilide hydroxamic acid": "vorinostat",
    "vorinostat (saha)": "vorinostat",
    "lbh589": "panobinostat",
    "panobinostat (lbh589)": "panobinostat",
    "gsk1120212": "trametinib",
    "trametinib (gsk1120212)": "trametinib",
    "ps-341": "bortezomib",
    "bosutinib (ski-606)": "bosutinib",
    "s1014": "bosutinib",
    "s1021": "dasatinib",
    "s1030": "panobinostat",
    "s2673": "trametinib",
    "pubchem:387447": "bortezomib",
    "pubchem:6918837": "panobinostat",
    "pubchem:11707110": "trametinib",
    "pubchem:36314": "paclitaxel",
    "pubchem:5311": "vorinostat",
}
CANONICAL_DRUGS = frozenset(COMPOUND_ALIASES.values())
CELL_LINES = {
    "a549": "CVCL_0023", "nci-h460": "CVCL_0459", "bt-474": "CVCL_0179",
    "ncih460": "CVCL_0459", "bt474": "CVCL_0179",
    "ht-29": "CVCL_0320", "sk-mel-2": "CVCL_0069", "panc-1": "CVCL_0480",
    "ht29": "CVCL_0320", "skmel2": "CVCL_0069", "panc1": "CVCL_0480",
    "mcf7": "CVCL_0031", "mcf-7": "CVCL_0031", "k562": "CVCL_0004",
    "k-562": "CVCL_0004",
}


def _name(text: str) -> str:
    return " ".join(text.casefold().split())


def compound_key(value: str) -> str:
    name = _name(value)
    return COMPOUND_ALIASES.get(name, name)


def compound_identity(name: str, declared_id: str | None = None) -> str:
    display = compound_key(name)
    if declared_id is None:
        return display
    identity = compound_key(declared_id)
    if not identity:
        raise ValueError("Compound ID cannot be blank.")
    if display in CANONICAL_DRUGS and identity in CANONICAL_DRUGS and display != identity:
        raise ValueError(f"Compound ID {declared_id} disagrees with {name}.")
    return identity


def cell_key(value: str) -> str:
    name = _name(value)
    return CELL_LINES.get(name, name.upper())


class MeasuredProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    compound: str = Field(min_length=1)
    compound_id: str | None = None
    cell_line: str = Field(min_length=1)
    cell_line_id: str | None = None
    dose: float = Field(ge=0)
    dose_unit: str
    exposure_hours: float | None = Field(default=None, gt=0)
    replicates: int | None = Field(default=None, gt=0)
    genes: list[str] = Field(min_length=1)
    delta: list[float | None]
    training_overlap: Literal["seen", "held_out", "unknown"] = "unknown"
    training_reference: str | None = None
    training_checkpoint_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def check_identity(self) -> MeasuredProfile:
        self.genes = [gene.strip().upper() for gene in self.genes]
        if (
            len(self.genes) != len(self.delta) or "" in self.genes
            or len(set(self.genes)) != len(self.genes) or not any(v is not None for v in self.delta)
        ):
            raise ValueError("Each distinct non-empty gene must have a measured delta or null.")
        normalize_dose_to_um(self.dose, self.dose_unit)
        if self.training_overlap != "unknown" and not self.training_reference:
            raise ValueError("A known training-overlap status requires a training reference.")
        compound_identity(self.compound, self.compound_id)
        known = cell_key(self.cell_line)
        if not re.fullmatch(r"CVCL_[A-Z0-9]{4}", known):
            known = None
        if self.cell_line_id is None and known:
            self.cell_line_id = known
        if self.cell_line_id and known and known != cell_key(self.cell_line_id):
            raise ValueError(f"Cell line {self.cell_line} disagrees with {self.cell_line_id}.")
        return self


class EvidencePack(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    schema_version: Literal["1.0"] = "1.0"
    source: Literal["tahoe", "sciplex", "lab"]
    release: str = Field(min_length=1)
    input_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    expression_scale: str | None = None
    profiles: list[MeasuredProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def check_ids(self) -> EvidencePack:
        if len({profile.id for profile in self.profiles}) != len(self.profiles):
            raise ValueError("Duplicate measured profile IDs in one source.")
        return self


def _same_existing_path(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except (FileNotFoundError, NotADirectoryError):
        return False


def same_evidence_destination(left: Path, right: Path) -> bool:
    """Compare normalized paths, including aliases on case-insensitive volumes."""
    if left == right or _same_existing_path(left, right):
        return True
    if str(left).casefold() != str(right).casefold():
        return False
    for parent in left.parents:
        alternate = parent.name.swapcase()
        if alternate != parent.name and parent.is_dir():
            return _same_existing_path(parent, parent.with_name(alternate))
    return False


def validate_evidence_destination(
    path: Path, *, mode: str | None = None, inputs: tuple[Path | None, ...] = (),
) -> Path:
    """Resolve a destination without replacing immutable run state or an input."""
    path = path.expanduser()
    if path.is_symlink():
        raise ValueError(f"Evidence output cannot be a symlink: {path}.")
    target = path.parent.resolve() / path.name
    if any(
        same_evidence_destination(target, source.expanduser().resolve())
        for source in inputs if source is not None
    ):
        raise ValueError(f"Evidence output is a protected input file: {path}.")
    for parent in target.parents:
        store = RunStore(parent)
        if not store.manifest_path.is_file() or not store.vectors_dir.is_dir():
            continue
        protected = {
            store.manifest_path, store.results_path, store.report_path, store.lock_path,
            store.analysis_path, store.telemetry_path, store.run_dir / "plate_map.csv",
            store.run_dir / "plate_plan.json", store.run_dir / "shortlist.json",
        }
        if (any(same_evidence_destination(ancestor, store.vectors_dir) for ancestor in target.parents)
                or any(same_evidence_destination(target, file) for file in protected)):
            raise ValueError(f"Evidence output would replace a protected run file: {path}.")
        controls = store.resolve_controls_pack_path(store.load_manifest())
        if controls is not None and same_evidence_destination(target, controls):
            raise ValueError(f"Evidence output would replace a protected controls pack: {path}.")
        reserved = {
            store.run_dir / EVIDENCE_FILE: "evidence",
            store.run_dir / LAB_EVIDENCE_FILE: "lab_validation",
            store.run_dir / PLATE_RESULTS_FILE: "plate_results",
            store.run_dir / _preview_filename(EVIDENCE_FILE): "evidence",
            store.run_dir / _preview_filename(LAB_EVIDENCE_FILE): "lab_validation",
        }
        for file, expected_mode in reserved.items():
            if mode != expected_mode and same_evidence_destination(target, file):
                raise ValueError(f"Evidence output is reserved for {expected_mode}: {path}.")
        break
    return target


@contextmanager
def _evidence_output(path: Path, mode: str | None) -> Iterator[IO[str]]:
    path = validate_evidence_destination(path, mode=mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with acquire_path_lock(path):
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                yield out
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def write_evidence_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish one complete, deterministic JSON artifact."""
    with _evidence_output(path, payload.get("mode")) as out:
        json.dump(payload, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        out.write("\n")


def write_evidence_text(path: Path, text: str, *, mode: str | None = None) -> None:
    """Publish a standalone evidence report without replacing run state."""
    with _evidence_output(path, mode) as out:
        out.write(text)


def _read_tahoe_parquet(
    path: Path, cell_line: str, compounds: list[str], exposure_hours: float | None,
) -> dict[str, Any]:
    """Stream a per-cell-line differential-expression table published by Arc PIE."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install cellscreen[ingest] to import Tahoe Parquet.") from exc
    if re.fullmatch(r"CVCL_[A-Z0-9]{4}", path.stem) and path.stem != cell_key(cell_line):
        raise ValueError(f"{path.name} disagrees with the requested cell line {cell_line}.")
    selected = {compound_key(compound) for compound in compounds}
    groups: dict[str, tuple[str, float, str, list[str], list[float | None]]] = {}
    condition_cache: dict[str, tuple[str, float, str] | None] = {}
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["target", "feature", "log2_fold_change"],
    ):
        for target, gene, delta in zip(*(col.to_pylist() for col in batch.columns), strict=True):
            if target not in condition_cache:
                condition = ast.literal_eval(target)
                triplet = None
                if len(condition) == 1:
                    drug, dose, unit = condition[0]
                    if not selected or compound_key(drug) in selected:
                        triplet = drug, dose, unit
                condition_cache[target] = triplet
                if triplet is not None:
                    groups[target] = (*triplet, [], [])
            if condition_cache[target] is None:
                continue
            _, _, _, genes, values = groups[target]
            genes.append(gene)
            values.append(delta if delta is not None and math.isfinite(delta) else None)
    return {
        "expression_scale": "log2_fold_change_cp10k",
        "profiles": [
            {
                "id": f"{cell_key(cell_line)}:{target}", "compound": drug, "cell_line": cell_line,
                "dose": dose, "dose_unit": unit, "exposure_hours": exposure_hours,
                "genes": genes, "delta": delta,
            }
            for target, (drug, dose, unit, genes, delta) in sorted(groups.items())
        ],
    }


def import_pack(
    input_path: Path, output_path: Path, *, source: str, release: str,
    cell_line: str | None = None, compounds: list[str] | None = None,
    exposure_hours: float | None = None, mapping: Path | None = None, hgnc: Path | None = None,
) -> EvidencePack:
    if output_path.resolve() == input_path.resolve():
        raise ValueError("Use a different output path for the evidence pack.")
    if input_path.suffix.lower() == ".h5ad":
        if source != "sciplex" or mapping is None:
            raise ValueError("Public .h5ad import requires --source sciplex and --mapping.")
        from cellscreen.measured import load_lab_profiles

        dataset, measurements = load_lab_profiles(input_path, mapping, hgnc_path=hgnc)
        if dataset != source:
            raise ValueError("The mapping assay must be sciplex.")
        pack = EvidencePack.model_validate({
            **measurements.model_dump(), "source": source, "release": release,
        })
    else:
        if input_path.suffix.lower() == ".parquet":
            if source != "tahoe" or not cell_line:
                raise ValueError("Tahoe Parquet requires --source tahoe and --cell-line.")
            source_data = _read_tahoe_parquet(input_path, cell_line, compounds or [], exposure_hours)
        else:
            source_data = json.loads(input_path.read_bytes())
        pack = EvidencePack(
            source=source, release=release, input_sha256=compute_file_sha256(input_path),
            expression_scale=source_data.get("expression_scale"), profiles=source_data["profiles"],
        )
    write_evidence_json(output_path, pack.model_dump())
    return pack


def load_ridge_training(
    path: Path, *, dataset: str, scale: str | None, evaluated_compounds: set[str],
) -> list[TrainingUnit]:
    raw = json.loads(path.read_bytes())
    if not scale or not isinstance(raw, dict) or raw.get("expression_scale") != scale:
        raise ValueError("Lab Ridge training must declare the measured expression_scale.")
    units = load_training_units(path).get(dataset, [])
    if not units:
        raise ValueError(f"No Ridge training units for {dataset}.")
    overlap = {compound_key(u.compound_id or "") for u in units} & evaluated_compounds
    if overlap:
        raise ValueError(f"Ridge training compounds overlap the evaluated compounds: {sorted(overlap)}.")
    if len({u.unit_id for u in units}) != len(units):
        raise ValueError("Duplicate Ridge training unit IDs.")
    for u in units:
        if u.features is not None:
            raise ValueError("Lab Ridge uses control-expression features and takes no custom features.")
        if u.ctrl_expr.ndim != 1 or u.ctrl_expr.shape != u.measured_expr.shape or not (
            np.all(np.isfinite(u.ctrl_expr) & (u.ctrl_expr >= 0))
            and np.all(np.isfinite(u.measured_expr) & (u.measured_expr >= 0))
        ):
            raise ValueError(f"Invalid expression vectors for Ridge training unit {u.unit_id}.")
    return units


def _ridge_delta(
    units: list[TrainingUnit], genes: list[str], control: np.ndarray, dataset: str,
) -> np.ndarray:
    expected_digest = compute_gene_order_sha256(genes)
    aligned = []
    for unit in units:
        if unit.genes is None:
            if unit.gene_order_sha256 != expected_digest or len(unit.ctrl_expr) != len(genes):
                raise ValueError(f"Ridge unit {unit.unit_id} has a different gene axis.")
            aligned.append(unit)
            continue
        order = {gene.strip().upper(): i for i, gene in enumerate(unit.genes)}
        if len(order) != len(unit.ctrl_expr) or set(order) != set(genes):
            raise ValueError(f"Ridge unit {unit.unit_id} must cover the full, unique run gene axis.")
        indices = [order[gene] for gene in genes]
        aligned.append(TrainingUnit(unit.unit_id, unit.ctrl_expr[indices], unit.measured_expr[indices]))
    query = HeldOutUnit(
        unit_id="lab", dataset=dataset, compound_id="", cell_line="", genes=genes, ctrl_expr=control,
        baseline=control, predicted_expr=control, measured_expr=control,
    )
    return fit_predict_ridge_baseline(aligned, [query])[0] - control


def _metrics(
    prediction: np.ndarray, measured: np.ndarray, *, comparable_scale: bool
) -> dict[str, Any]:
    changed = measured != 0
    return {
        "direction_agreement": float((np.sign(prediction[changed]) == np.sign(measured[changed])).mean())
        if changed.any() else None,
        "spearman": spearman_average_rank(prediction, measured),
        "rmse": float(np.sqrt(np.mean(np.square(prediction - measured)))) if comparable_scale else None,
    }


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _match_status(
    dose: float | None, exposure: float | None, other_dose: float, other_time: float | None
) -> str:
    if dose is None:
        return "unknown_dose"
    if not _close(dose, other_dose):
        return "nearby_dose"
    if exposure is None or other_time is None:
        return "unknown_exposure"
    return "exact_condition" if _close(exposure, other_time) else "different_exposure"


def _established_scale(left: str | None, right: str | None) -> bool:
    return bool(left and left == right and left.strip().lower() not in _UNESTABLISHED_SCALES)


def _summarize_profile(
    pack: EvidencePack, profile: MeasuredProfile, status: str, *, model_id: str, record: ScreenResultRecord,
    expression_scale: str | None, genes: list[str], measured_genes: set[str],
    prediction: np.ndarray, mean_shift: np.ndarray, ridge: np.ndarray | None = None,
) -> dict[str, Any]:
    cross_assay = pack.source not in {record.dataset, "lab"}
    same_scale = _established_scale(expression_scale, pack.expression_scale) and not cross_assay
    overlap_bound = (
        model_id == "google/cellgemma-e4b" and record.server_backend in {"mlx", "vllm"}
        and bool(record.checkpoint_sha256)
        and profile.training_checkpoint_sha256 == record.checkpoint_sha256
    )
    overlap = profile.training_overlap if overlap_bound else "unknown"
    row = {
        "profile_id": profile.id, "source": pack.source, "release": pack.release,
        "source_url": SOURCE_URLS[pack.source], "reference_sha256": pack.input_sha256,
        "compound": profile.compound, "compound_id": compound_identity(profile.compound, profile.compound_id),
        "cell_line": profile.cell_line,
        "cell_line_id": profile.cell_line_id, "dose_um": normalize_dose_to_um(profile.dose, profile.dose_unit),
        "exposure_hours": profile.exposure_hours, "replicates": profile.replicates,
        "training_overlap": overlap,
        "training_reference": profile.training_reference if overlap != "unknown" else None,
        "declared_training_overlap": profile.training_overlap, "declared_training_reference": profile.training_reference,
        "match": status, "cross_assay": cross_assay, "measured_scale": pack.expression_scale,
        "prediction_scale": expression_scale,
        "preparation_status": "single_preparation" if pack.source == "lab" and profile.replicates == 1 else None,
        "shared_genes": 0, "metrics": None,
    }
    if status not in {"exact_condition", "unknown_exposure"}:
        return row
    measured_upper = {gene.strip().upper() for gene in measured_genes}
    values = {gene: delta for gene, delta in zip(profile.genes, profile.delta, strict=True)
              if delta is not None and gene in measured_upper}
    indices = [i for i, gene in enumerate(genes) if gene.strip().upper() in values]
    if not indices:
        return row
    observed = np.array([values[genes[i].strip().upper()] for i in indices], dtype=np.float64)
    predicted = prediction[indices]
    comparable_scale = same_scale and status == "exact_condition"
    row["shared_genes"] = len(indices)
    row["metrics"] = {
        "cellgemma": _metrics(predicted, observed, comparable_scale=comparable_scale),
        "identity": _metrics(np.zeros_like(observed), observed, comparable_scale=comparable_scale),
        "mean_shift": _metrics(mean_shift[indices], observed, comparable_scale=comparable_scale),
    }
    if ridge is not None:
        row["metrics"]["ridge_linear"] = _metrics(
            ridge[indices], observed, comparable_scale=comparable_scale,
        )
    row["gene_deltas"] = {
        "gene": [genes[i] for i in indices],
        "measured_delta": observed.tolist(), "predicted_delta": predicted.tolist(),
    }
    return row


def compare_evidence(
    store: RunStore, packs: list[EvidencePack], *, mode: str = "evidence",
    allow_mixed_provenance: bool = False, train_path: Path | None = None,
) -> dict[str, Any]:
    """Create a report sidecar from one locked run snapshot."""
    by_condition: dict[tuple[str, str], list[tuple[EvidencePack, MeasuredProfile]]] = defaultdict(list)
    for pack in packs:
        for profile in pack.profiles:
            key = (
                compound_identity(profile.compound, profile.compound_id),
                cell_key(profile.cell_line_id or profile.cell_line),
            )
            by_condition[key].append((pack, profile))
    with store.acquire_lock():
        manifest = store.load_manifest()
        train_units = load_ridge_training(
            train_path, dataset=manifest.dataset, scale=packs[0].expression_scale,
            evaluated_compounds={compound for compound, _ in by_condition},
        ) if train_path is not None else []
        latest = store.load_latest_results(
            require_valid_vectors=False, allow_mixed_provenance=allow_mixed_provenance,
        )
        pack_cells = store.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
        builtin_cells: dict[int, str | None] = {}
        items = []
        for spec in manifest.perturbations:
            record = latest.get(spec.item_id)
            if record is None or record.status != "ok":
                continue
            item = {"item_id": spec.item_id, "label": spec.label, "matches": []}
            items.append(item)
            if spec.modality != "small_molecule" or not spec.drug_name:
                item["status"] = "unsupported_modality"
                continue
            ctrl = pack_cells.get(record.cell_idx) if pack_cells is not None else None
            line = record.cell_line_id or record.cell_line
            if ctrl is not None:
                control_line = ctrl.cell_line_id or ctrl.cell_line
                if line and control_line and cell_key(line) != cell_key(control_line):
                    item["status"] = "conflicting_control_identity"
                    continue
                line = control_line or line
            if not line and manifest.schema_version == "1.0" and pack_cells is None:
                if record.cell_idx not in builtin_cells:
                    from cellscreen.assets import CellGemmaAssetManager

                    try:
                        legacy = CellGemmaAssetManager(
                            model_id=manifest.model_id, asset_repo_id=manifest.effective_asset_repo_id(),
                            revision=manifest.asset_revision,
                            local_files_only=True,
                        ).load_control_cell(manifest.dataset, record.cell_idx)
                        builtin_cells[record.cell_idx] = legacy.cell_line_id or legacy.cell_line
                    except (OSError, KeyError, IndexError, ValueError):
                        builtin_cells[record.cell_idx] = None
                line = builtin_cells[record.cell_idx]
            if not line or (pack_cells is not None and ctrl is None):
                item["status"] = "missing_control_identity"
                continue
            try:
                compound = compound_identity(spec.drug_name, spec.metadata.get("compound_id"))
            except (TypeError, ValueError, AttributeError) as exc:
                item["status"] = "invalid_condition"
                item["error"] = str(exc)
                continue
            candidates = by_condition[compound, cell_key(line)]
            if not candidates:
                item["status"] = "no_public_match" if mode == "evidence" else "no_measurement_match"
                continue
            valid, vectors = store.load_and_validate_record_vectors(
                record, require_sha256=manifest.schema_version != "1.0",
            )
            if not valid.is_valid or vectors is None:
                item["status"] = "invalid_vectors"
                item["error"] = valid.error
                continue
            item["vector_file"] = record.vector_file
            item["vector_sha256"] = valid.sha256
            genes = vectors["genes"]
            measured_genes = {gene.strip().upper() for gene in genes}
            if ctrl is not None and ctrl.measured_mask is not None:
                measured_genes = {
                    gene.strip().upper()
                    for gene, flag in zip(ctrl.genes, ctrl.measured_mask, strict=True)
                    if flag
                }
            try:
                dose = _resolve_spec_dose_um(spec)
                exposure = _validate_exposure_hours(spec.metadata.get("exposure_hours"))
            except (TypeError, ValueError) as exc:
                item["status"] = "invalid_condition"
                item["error"] = str(exc)
                continue
            prediction = vectors["predicted_expr"].astype(np.float64) - vectors["ctrl_expr"]
            baseline = vectors["baseline"].astype(np.float64) - vectors["ctrl_expr"]
            scale = record.expression_scale or (ctrl.expression_scale if ctrl else None)
            ridge = _ridge_delta(
                train_units, genes, vectors["ctrl_expr"].astype(np.float64), manifest.dataset,
            ) if train_units and _established_scale(scale, packs[0].expression_scale) else None
            for pack, profile in candidates:
                status = _match_status(
                    dose, exposure,
                    normalize_dose_to_um(profile.dose, profile.dose_unit), profile.exposure_hours,
                )
                item["matches"].append(_summarize_profile(
                    pack, profile, status, model_id=manifest.model_id, record=record,
                    expression_scale=scale,
                    genes=genes, measured_genes=measured_genes, prediction=prediction,
                    mean_shift=baseline, ridge=ridge,
                ))
            ranks = {"exact_condition": 0, "unknown_exposure": 1, "different_exposure": 2,
                     "nearby_dose": 3, "unknown_dose": 4}
            item["matches"].sort(key=lambda row: (
                ranks[row["match"]], abs(row["dose_um"] - dose) if dose is not None else 0,
                row["source"], row["profile_id"],
            ))
            item["status"] = "matched"
        payload = {
            "schema_version": "1.0", "mode": mode, "run_id": manifest.run_id,
            "manifest_sha256": compute_file_sha256(store.manifest_path), "items": items,
            "ridge_training_sha256": compute_file_sha256(train_path) if train_path else None,
            "comparisons_scored": sum(row["metrics"] is not None
                                      for item in items for row in item["matches"]),
        }
        filename = LAB_EVIDENCE_FILE if mode == "lab_validation" else EVIDENCE_FILE
        details = store.run_dir / filename
        write_evidence_json(details, payload)
        preview = [
            {
                **item,
                "matches": [{k: v for k, v in row.items() if k != "gene_deltas"}
                            for row in item["matches"][:3]],
            }
            for item in items[:100]
        ]
        write_evidence_json(store.run_dir / _preview_filename(filename), {
            "manifest_sha256": payload["manifest_sha256"], "mode": mode, "items": preview,
            "details_sha256": compute_file_sha256(details),
            "comparisons_scored": payload["comparisons_scored"],
        })
    return payload


def _preview_filename(filename: str) -> str:
    return filename.removesuffix(".json") + "_preview.json"


def render_evidence(store: RunStore, records: list[Any], manifest_sha256: str) -> str:
    return "".join(_render_sidecar(store, records, manifest_sha256, filename) for filename in (
        EVIDENCE_FILE, LAB_EVIDENCE_FILE,
    ))


def _render_sidecar(
    store: RunStore, records: list[Any], manifest_sha256: str, filename: str,
) -> str:
    """Render a compact, safely escaped preview of the comparison sidecar."""
    details = store.run_dir / filename
    if not details.is_file() or details.is_symlink():
        return ""
    path = store.run_dir / _preview_filename(filename)
    try:
        if path.is_symlink():
            raise ValueError("Unexpected evidence preview symlink.")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload["manifest_sha256"] != manifest_sha256
            or payload["details_sha256"] != compute_file_sha256(details)
        ):
            return '<p class="mono-note">Measured evidence needs refreshing for this run.</p>'
        current = {record.item_id: record for record in records if record.status == "ok"}
        rows = []
        stale_items = 0
        verified_scored = 0
        for item in payload["items"][:100]:
            record = current.get(item["item_id"])
            if record is None:
                stale_items += 1
                continue
            if item.get("vector_sha256"):
                try:
                    live_sha = compute_file_sha256(store.resolve_vector_path(record.item_id, record=record))
                except OSError:
                    live_sha = None
                if record.vector_file != item.get("vector_file") or live_sha != item["vector_sha256"]:
                    stale_items += 1
                    continue
            label = html.escape(str(item["label"])[:120])
            for match in item["matches"][:3]:
                if match.get("metrics") is not None:
                    verified_scored += 1
                metrics = (match["metrics"] or {}).get("cellgemma", {})
                agreement = metrics.get("direction_agreement")
                cells = [
                    f'{match["source"]} {match["release"]}'[:100],
                    match["cell_line"][:40],
                    match["match"].replace("_", " ") + (" / cross-assay" if match["cross_assay"] else ""),
                    f'{match["dose_um"]:.4g} µM',
                    f'{match["exposure_hours"]:g} h' if match["exposure_hours"] else "Unknown",
                    "1 (descriptive)" if match.get("preparation_status") else match["replicates"] or "Unknown",
                    match["training_overlap"].replace("_", " "),
                    match["shared_genes"], f"{agreement:.1%}" if agreement is not None else "—",
                ]
                cells_html = [f"<td>{html.escape(str(cell))}</td>" for cell in cells]
                if (url := SOURCE_URLS.get(match["source"])) is not None:
                    source_label = html.escape(str(cells[0]))
                    cells_html[0] = f'<td><a href="{html.escape(url)}">{source_label}</a></td>'
                rows.append(f"<tr><th>{label}</th>" + "".join(cells_html) + "</tr>")
            if not item["matches"]:
                status = re.sub("_", " ", item["status"])
                rows.append(f'<tr><th>{label}</th><td colspan="9">{html.escape(status)}</td></tr>')
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return '<p class="mono-note">Measured evidence could not be read. Rerun the comparison.</p>'
    if stale_items and not rows:
        return '<p class="mono-note">Measured evidence needs refreshing for this run.</p>'
    title = "Measured evidence" if filename == EVIDENCE_FILE else "Lab measurements"
    noun = "comparison" if verified_scored == 1 else "comparisons"
    stale_note = (
        f" {stale_items} condition(s) changed or went missing since this comparison ran; rerun to refresh."
        if stale_items else ""
    )
    return f"""
    <section class="panel">
      <h2>{title}</h2>
      <p class="mono-note">This preview shows {verified_scored} scored {noun}. It checks up to 100 conditions and displays up to three matches per condition. Open {filename} for sources,
        baseline scores, and per-gene changes. An unknown exposure gives a descriptive comparison.{stale_note}</p>
      <div style="overflow-x:auto"><table><thead><tr><th>Condition</th><th>Source</th><th>Cell line</th><th>Match</th>
        <th>Dose</th><th>Exposure</th><th>Replicates</th><th>Training overlap</th><th>Shared genes</th>
        <th>Direction agreement</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    </section>
    """

"""Stateless filesystem-backed run store enabling zero-friction agent handoff.

Run directory layout:
    <run_dir>/
    ├── manifest.json         # Immutable run definition (RunManifest)
    ├── results.jsonl         # Append-only, fsync-flushed ScreenResultRecord lines
    ├── vectors/              # Full float32 predicted_expr & predicted_lfc arrays (<item_id>.npz)
    ├── analysis.json         # Derived WS-2 program & contrast sidecar (optional)
    ├── report.html           # Deterministically generated interactive HTML report
    └── .run.lock             # OS-managed advisory flock (never stale across crashes)
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cellscreen.constants import ProvenanceStatus
from cellscreen.schemas import (
    PerturbationSpec,
    RunManifest,
    RunStatusSummary,
    ScreenResultRecord,
)

if TYPE_CHECKING:
    from cellscreen.assets import ControlCellData
    from cellscreen.decoder import ExpressionDecoder

MANIFEST_FILENAME = "manifest.json"
RESULTS_FILENAME = "results.jsonl"
REPORT_FILENAME = "report.html"
ANALYSIS_FILENAME = "analysis.json"
VECTORS_DIRNAME = "vectors"
LOCK_FILENAME = ".run.lock"

REQUIRED_VECTOR_KEYS: tuple[str, ...] = (
    "genes",
    "ctrl_expr",
    "baseline",
    "predicted_expr",
    "predicted_lfc",
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_gene_array(genes: np.ndarray) -> list[str]:
    """Decode a 1D Unicode or UTF-8 byte-string NumPy gene array to uppercase strings."""
    if genes.ndim != 1 or genes.dtype.kind not in ("U", "S") or genes.size == 0:
        raise ValueError(f"Invalid genes array: shape={genes.shape}, dtype={genes.dtype}")
    if genes.dtype.kind == "S":
        return [item.decode("utf-8").upper() for item in genes.tolist()]
    return [str(item).upper() for item in genes.tolist()]


@dataclass(frozen=True)
class VectorValidationResult:
    """Outcome of validating one saved NPZ vector archive."""

    is_valid: bool
    path: Path
    sha256: str | None = None
    n_genes: int = 0
    max_lfc_err: float = 0.0
    max_decomp_err: float = 0.0
    error: str | None = None


@dataclass(frozen=True)
class StorageAuditResult:
    """Detailed audit of results.jsonl integrity, vector validity, and orphan archives."""

    valid_records: list[ScreenResultRecord]
    malformed_middle_lines: list[int] = field(default_factory=list)
    truncated_tail_line: int | None = None
    invalid_vector_records: dict[str, str] = field(default_factory=dict)
    orphan_vector_files: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LegacyReplayResult:
    """Result of offline replaying a saved v1.0 completion against all 5 NPZ arrays."""

    item_id: str
    passed: bool
    provenance_status: ProvenanceStatus
    vector_sha256: str | None
    max_ctrl_diff: float
    max_baseline_diff: float
    max_expr_diff: float
    max_lfc_diff: float
    max_decomp_diff: float
    error: str | None = None


def compute_gene_order_sha256(genes: list[str]) -> str:
    """Compute a deterministic SHA-256 over the ordered uppercase gene symbol list."""
    payload = "\n".join(g.strip().upper() for g in genes).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_vector_archive(
    npz_path: str | Path,
    *,
    expected_genes: list[str] | None = None,
    expected_genes_sha256: str | None = None,
    trusted_control_genes: list[str] | None = None,
    expected_sha256: str | None = None,
    tol: float = 1e-6,
) -> VectorValidationResult:
    """Validate NPZ schema (unique decoded strings + 4 real finite float32 arrays) & contrasts."""
    path = Path(npz_path)
    if not path.is_file():
        return VectorValidationResult(
            is_valid=False,
            path=path,
            error=f"Vector archive not found: {path}",
        )

    try:
        actual_sha = compute_file_sha256(path)
    except OSError as exc:
        return VectorValidationResult(is_valid=False, path=path, error=f"Read error: {exc}")

    if expected_sha256 is not None and actual_sha != expected_sha256:
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            error=f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}",
        )

    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [k for k in REQUIRED_VECTOR_KEYS if k not in data.files]
            if missing:
                return VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    error=f"Missing required NPZ arrays: {', '.join(missing)}",
                )
            genes = data["genes"]
            ctrl = data["ctrl_expr"]
            base = data["baseline"]
            pred = data["predicted_expr"]
            lfc = data["predicted_lfc"]
    except Exception as exc:  # noqa: BLE001
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            error=f"Corrupt NPZ archive: {exc}",
        )

    try:
        decoded_genes = decode_gene_array(genes)
    except (ValueError, UnicodeDecodeError) as exc:
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            error=str(exc),
        )

    n_genes = len(decoded_genes)
    if any(not g for g in decoded_genes):
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            n_genes=n_genes,
            error="Empty gene identifier found in NPZ archive",
        )
    if len(set(decoded_genes)) != n_genes:
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            n_genes=n_genes,
            error="Duplicate gene identifiers found in NPZ archive",
        )

    converted: dict[str, np.ndarray] = {}
    for name, arr in (
        ("ctrl_expr", ctrl),
        ("baseline", base),
        ("predicted_expr", pred),
        ("predicted_lfc", lfc),
    ):
        is_real_num = np.issubdtype(arr.dtype, np.floating) or np.issubdtype(
            arr.dtype, np.integer
        )
        if arr.ndim != 1 or arr.size != n_genes or not is_real_num:
            return VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error=f"Invalid real numeric array '{name}': shape={arr.shape}, dtype={arr.dtype}",
            )
        with np.errstate(over="ignore", invalid="ignore"):
            arr_f32 = arr.astype(np.float32)
        if not np.all(np.isfinite(arr_f32)):
            return VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error=f"Non-finite or float32-overflowed values in '{name}'",
            )
        converted[name] = arr_f32

    if expected_genes is not None:
        exp_genes = [g.upper() for g in expected_genes]
        if decoded_genes != exp_genes:
            return VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Gene ordering or membership does not match expected control gene list",
            )
    if (
        expected_genes_sha256 is not None
        and compute_gene_order_sha256(decoded_genes) != expected_genes_sha256
    ):
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            n_genes=n_genes,
            error="Gene ordering digest does not match manifest expected_genes_sha256",
        )
    if expected_genes is None and expected_genes_sha256 is None and trusted_control_genes is not None:
        ctrl_upper = [g.upper() for g in trusted_control_genes]
        if len(decoded_genes) == len(ctrl_upper) and decoded_genes != ctrl_upper:
            return VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Gene membership or ordering does not match cached control cell gene list",
            )

    ctrl_f = converted["ctrl_expr"]
    base_f = converted["baseline"]
    pred_f = converted["predicted_expr"]
    lfc_f = converted["predicted_lfc"]

    with np.errstate(over="ignore", invalid="ignore"):
        direct_lfc = pred_f - ctrl_f
        decomp_lfc = (pred_f - base_f) + (base_f - ctrl_f)
        if not (np.all(np.isfinite(direct_lfc)) and np.all(np.isfinite(decomp_lfc))):
            return VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Non-finite contrast values computed from float32 arrays",
            )
        max_lfc_err = float(np.max(np.abs(direct_lfc - lfc_f)))
        max_decomp_err = float(np.max(np.abs(decomp_lfc - lfc_f)))

    if (
        not math.isfinite(max_lfc_err)
        or not math.isfinite(max_decomp_err)
        or max_lfc_err > tol
        or max_decomp_err > tol
    ):
        return VectorValidationResult(
            is_valid=False,
            path=path,
            sha256=actual_sha,
            n_genes=n_genes,
            max_lfc_err=max_lfc_err,
            max_decomp_err=max_decomp_err,
            error=(
                f"Vector contrast identity failed (tol={tol}): "
                f"max_lfc_err={max_lfc_err:.3e}, max_decomp_err={max_decomp_err:.3e}"
            ),
        )

    return VectorValidationResult(
        is_valid=True,
        path=path,
        sha256=actual_sha,
        n_genes=n_genes,
        max_lfc_err=max_lfc_err,
        max_decomp_err=max_decomp_err,
    )


class RunStore:
    """Stateless reader/writer over a self-contained CellScreen run directory."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self._cached_control_genes: dict[tuple[str, int], list[str] | None] = {}

    def _get_offline_control_genes(self, dataset: str, cell_idx: int) -> list[str] | None:
        key = (dataset, cell_idx)
        if key in self._cached_control_genes:
            return self._cached_control_genes[key]
        try:
            from cellscreen.assets import CellGemmaAssetManager

            am = CellGemmaAssetManager(local_files_only=True)
            cell = am.load_control_cell(dataset, cell_idx)
            genes = list(cell.genes)
        except Exception:  # noqa: BLE001
            genes = None
        self._cached_control_genes[key] = genes
        return genes

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / MANIFEST_FILENAME

    @property
    def results_path(self) -> Path:
        return self.run_dir / RESULTS_FILENAME

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_FILENAME

    @property
    def analysis_path(self) -> Path:
        return self.run_dir / ANALYSIS_FILENAME

    @property
    def vectors_dir(self) -> Path:
        return self.run_dir / VECTORS_DIRNAME

    @property
    def lock_path(self) -> Path:
        return self.run_dir / LOCK_FILENAME

    def exists(self) -> bool:
        return self.manifest_path.is_file()

    def init(self, manifest: RunManifest, *, overwrite: bool = False) -> RunManifest:
        """Create a new run directory and atomically write manifest.json."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.vectors_dir.mkdir(parents=True, exist_ok=True)

        if self.manifest_path.exists() and not overwrite:
            raise FileExistsError(
                f"Run manifest already exists at {self.manifest_path}. "
                "Use overwrite=True or pick a new run directory."
            )

        self._atomic_write_text(
            self.manifest_path,
            manifest.model_dump_json(indent=2) + "\n",
        )
        if not self.results_path.exists():
            self.results_path.touch()
        return manifest

    def load_manifest(self) -> RunManifest:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"No CellScreen manifest found at {self.manifest_path}")
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "schema_version" not in raw:
            # Legacy manifests created before schema_version was written default to v1.0
            raw["schema_version"] = "1.0"
        return RunManifest.model_validate(raw)

    def _parse_results_lines(
        self,
    ) -> tuple[list[ScreenResultRecord], list[int], int | None]:
        """Parse results.jsonl by physical LF lines (preserving CR, U+2028, U+2029 inside JSON)."""
        if not self.results_path.is_file():
            return [], [], None
        # Read with newline="" so bare CR inside JSON whitespace is NOT translated into LF
        with self.results_path.open("r", encoding="utf-8", newline="") as fh:
            raw_text = fh.read()
        raw_lines = [line.rstrip("\r") for line in raw_text.split("\n")]
        non_empty = [(idx + 1, line.strip()) for idx, line in enumerate(raw_lines) if line.strip()]
        if not non_empty:
            return [], [], None

        records: list[ScreenResultRecord] = []
        malformed_middle: list[int] = []
        truncated_tail: int | None = None
        last_pos = len(non_empty) - 1

        for pos, (line_no, line) in enumerate(non_empty):
            try:
                records.append(ScreenResultRecord.model_validate_json(line))
            except Exception:  # noqa: BLE001
                if pos == last_pos:
                    truncated_tail = line_no
                else:
                    malformed_middle.append(line_no)
        return records, malformed_middle, truncated_tail

    def load_results_raw(self) -> list[ScreenResultRecord]:
        """Load every valid record in results.jsonl in append order."""
        records, _, _ = self._parse_results_lines()
        return records

    def _ensure_inside_vectors_dir(self, candidate: Path, label: str) -> Path:
        vdir = self.vectors_dir.resolve()
        resolved = candidate.resolve()
        if resolved == vdir or vdir not in resolved.parents:
            raise ValueError(f"Unsafe vector path outside vectors directory: {label}")
        return resolved

    def resolve_vector_path(
        self,
        item_id: str,
        *,
        record: ScreenResultRecord | None = None,
    ) -> Path:
        """Resolve an item's NPZ archive strictly inside vectors/ for both vector_file and item_id."""
        if record is not None and record.vector_file:
            return self._ensure_inside_vectors_dir(
                self.run_dir / record.vector_file,
                record.vector_file,
            )
        if not item_id or "/" in item_id or "\\" in item_id or ".." in item_id:
            raise ValueError(f"Unsafe item_id for vector lookup: {item_id!r}")
        return self._ensure_inside_vectors_dir(
            self.vectors_dir / f"{item_id}.npz",
            item_id,
        )

    def validate_record_vector(
        self,
        record: ScreenResultRecord,
        *,
        require_sha256: bool = False,
        expected_genes: list[str] | None = None,
        tol: float = 1e-6,
    ) -> VectorValidationResult:
        """Validate the NPZ archive referenced by one ScreenResultRecord."""
        try:
            path = self.resolve_vector_path(record.item_id, record=record)
        except ValueError as exc:
            return VectorValidationResult(is_valid=False, path=self.vectors_dir, error=str(exc))

        if require_sha256 and not record.vector_sha256:
            return VectorValidationResult(
                is_valid=False,
                path=path,
                error="Missing vector_sha256 on v1.1+ record",
            )
        manifest_genes_sha: str | None = None
        trusted_genes: list[str] | None = None
        if self.exists():
            manifest = self.load_manifest()
            manifest_genes_sha = manifest.expected_genes_sha256
        if expected_genes is None and manifest_genes_sha is None:
            trusted_genes = self._get_offline_control_genes(record.dataset, record.cell_idx)

        return validate_vector_archive(
            path,
            expected_genes=expected_genes,
            expected_genes_sha256=manifest_genes_sha,
            trusted_control_genes=trusted_genes,
            expected_sha256=record.vector_sha256,
            tol=tol,
        )

    def load_latest_results(
        self,
        *,
        require_valid_vectors: bool = False,
    ) -> dict[str, ScreenResultRecord]:
        """Return deduplicated latest record per item_id (valid 'ok' records stick over errors)."""
        latest: dict[str, ScreenResultRecord] = {}
        for rec in self.load_results_raw():
            prev = latest.get(rec.item_id)
            if prev is None or prev.status != "ok" or rec.status == "ok":
                latest[rec.item_id] = rec
        if not require_valid_vectors:
            return latest
        manifest = self.load_manifest() if self.exists() else None
        require_sha = bool(manifest is not None and manifest.schema_version != "1.0")
        filtered: dict[str, ScreenResultRecord] = {}
        for item_id, rec in latest.items():
            if rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                if not val.is_valid:
                    continue
            filtered[item_id] = rec
        return filtered

    def audit_storage(self) -> StorageAuditResult:
        """Audit results.jsonl line integrity, NPZ validity, and orphaned vector archives."""
        records, malformed_middle, truncated_tail = self._parse_results_lines()
        manifest = self.load_manifest() if self.exists() else None
        require_sha = bool(manifest is not None and manifest.schema_version != "1.0")

        referenced_paths: set[Path] = set()
        invalid_vectors: dict[str, str] = {}

        for rec in records:
            if rec.vector_file or rec.status == "ok":
                try:
                    referenced_paths.add(self.resolve_vector_path(rec.item_id, record=rec))
                except ValueError:
                    pass

        latest = self.load_latest_results(require_valid_vectors=False)
        for item_id, rec in latest.items():
            if rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                if not val.is_valid:
                    invalid_vectors[item_id] = val.error or "Invalid vector archive"

        orphans: list[str] = []
        if self.vectors_dir.is_dir():
            for npz in sorted(self.vectors_dir.glob("*.npz")):
                if npz.resolve() not in referenced_paths:
                    orphans.append(str(npz.relative_to(self.run_dir)))

        return StorageAuditResult(
            valid_records=records,
            malformed_middle_lines=malformed_middle,
            truncated_tail_line=truncated_tail,
            invalid_vector_records=invalid_vectors,
            orphan_vector_files=orphans,
        )

    def pending_perturbations(
        self,
        *,
        retry_errors: bool = False,
        validate_vectors: bool = True,
    ) -> list[PerturbationSpec]:
        """Compute exact remaining perturbations from disk state alone.

        When ``validate_vectors`` is True, an ``ok`` record whose NPZ is missing, corrupt,
        or fails contrast/digest validation is treated as incomplete so recovery is never
        suppressed.
        """
        manifest = self.load_manifest()
        latest = self.load_latest_results(require_valid_vectors=False)
        require_sha = manifest.schema_version != "1.0"
        pending: list[PerturbationSpec] = []
        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None or (retry_errors and rec.status == "error"):
                pending.append(spec)
                continue
            if validate_vectors and rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                if not val.is_valid:
                    pending.append(spec)
        return pending

    def append_result(self, record: ScreenResultRecord) -> None:
        """Append one result record to results.jsonl and fsync immediately.

        If a prior crash left a partial line without a trailing newline, inserts a newline
        separator first so the new record is never concatenated onto a corrupted fragment.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        needs_leading_newline = False
        if self.results_path.exists() and self.results_path.stat().st_size > 0:
            with self.results_path.open("rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                needs_leading_newline = rfh.read(1) != b"\n"

        prefix = "\n" if needs_leading_newline else ""
        payload = prefix + record.model_dump_json() + "\n"
        with self.results_path.open("a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())

    def save_vectors_with_digest(
        self,
        item_id: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        predicted_expr: np.ndarray,
        predicted_lfc: np.ndarray,
        *,
        rel_path: str | None = None,
    ) -> tuple[str, str]:
        """Atomically persist full float32 arrays inside vectors/ and return (rel_path, sha256)."""
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        if rel_path is not None:
            target = self._ensure_inside_vectors_dir(self.run_dir / rel_path, rel_path)
            target_rel = str(target.relative_to(self.run_dir))
        else:
            target = self.resolve_vector_path(item_id)
            target_rel = str(target.relative_to(self.run_dir))
        target.parent.mkdir(parents=True, exist_ok=True)

        max_gene_len = max((len(g) for g in genes), default=32)
        gene_dtype = f"<U{max(32, max_gene_len)}"

        fd, tmp_name = tempfile.mkstemp(prefix=".vec.", suffix=".npz", dir=target.parent)
        os.close(fd)
        try:
            np.savez_compressed(
                tmp_name,
                genes=np.asarray(genes, dtype=gene_dtype),
                ctrl_expr=ctrl_expr.astype(np.float32),
                baseline=baseline.astype(np.float32),
                predicted_expr=predicted_expr.astype(np.float32),
                predicted_lfc=predicted_lfc.astype(np.float32),
            )
            digest = compute_file_sha256(tmp_name)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target_rel, digest

    def save_vectors(
        self,
        item_id: str,
        genes: list[str],
        ctrl_expr: np.ndarray,
        baseline: np.ndarray,
        predicted_expr: np.ndarray,
        predicted_lfc: np.ndarray,
    ) -> str:
        """Atomically persist full continuous expression & LFC vectors for one item."""
        rel_path, _ = self.save_vectors_with_digest(
            item_id,
            genes,
            ctrl_expr,
            baseline,
            predicted_expr,
            predicted_lfc,
        )
        return rel_path

    def load_vectors(
        self,
        item_id: str,
        *,
        record: ScreenResultRecord | None = None,
    ) -> dict[str, np.ndarray]:
        """Load ONLY the 5 validated required vector arrays (never untrusted auxiliary arrays)."""
        path = self.resolve_vector_path(item_id, record=record)
        if not path.is_file():
            raise FileNotFoundError(f"Vector archive not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in REQUIRED_VECTOR_KEYS}

    def replay_v1_record(
        self,
        record: ScreenResultRecord,
        decoder: ExpressionDecoder,
        cell: ControlCellData,
        *,
        tol: float = 1e-6,
    ) -> LegacyReplayResult:
        """Offline-replay a saved v1.0 completion against ALL FIVE NPZ arrays without mutation.

        Verifies ``genes``, ``ctrl_expr``, ``baseline``, ``predicted_expr``, and ``predicted_lfc``
        under bound legacy v1.0 rules (``legacy_dedup_v1`` + ``legacy_last_write`` + clamp)
        and labels newly computed digests ``reconstructed`` only when all 5 arrays pass.
        """
        val = self.validate_record_vector(
            record,
            require_sha256=False,
            expected_genes=cell.genes,
            tol=tol,
        )
        if not val.is_valid:
            return LegacyReplayResult(
                item_id=record.item_id,
                passed=False,
                provenance_status="unknown",
                vector_sha256=val.sha256,
                max_ctrl_diff=float("inf"),
                max_baseline_diff=float("inf"),
                max_expr_diff=float("inf"),
                max_lfc_diff=float("inf"),
                max_decomp_diff=val.max_decomp_err,
                error=val.error,
            )

        saved = self.load_vectors(record.item_id, record=record)
        recon = decoder.reconstruct(
            record.raw_text,
            cell.genes,
            cell.ctrl_expr,
            cell.baseline,
            parse_mode="legacy_dedup_v1",
            collision_policy="legacy_last_write",
            clamp_nonnegative=True,
        )
        max_ctrl_diff = float(np.max(np.abs(cell.ctrl_expr - saved["ctrl_expr"].astype(np.float32))))
        max_base_diff = float(np.max(np.abs(cell.baseline - saved["baseline"].astype(np.float32))))
        max_expr_diff = float(
            np.max(np.abs(recon.predicted_expr - saved["predicted_expr"].astype(np.float32)))
        )
        max_lfc_diff = float(
            np.max(np.abs(recon.predicted_lfc - saved["predicted_lfc"].astype(np.float32)))
        )
        passed = (
            max_ctrl_diff <= tol
            and max_base_diff <= tol
            and max_expr_diff <= tol
            and max_lfc_diff <= tol
        )
        prov: ProvenanceStatus = (
            "recorded" if (passed and record.vector_sha256) else ("reconstructed" if passed else "unknown")
        )
        err = (
            None
            if passed
            else (
                f"Replay mismatch (tol={tol}): ctrl={max_ctrl_diff:.3e}, "
                f"baseline={max_base_diff:.3e}, expr={max_expr_diff:.3e}, lfc={max_lfc_diff:.3e}"
            )
        )
        return LegacyReplayResult(
            item_id=record.item_id,
            passed=passed,
            provenance_status=prov,
            vector_sha256=val.sha256,
            max_ctrl_diff=max_ctrl_diff,
            max_baseline_diff=max_base_diff,
            max_expr_diff=max_expr_diff,
            max_lfc_diff=max_lfc_diff,
            max_decomp_diff=val.max_decomp_err,
            error=err,
        )

    def status(self, *, validate_vectors: bool = True) -> RunStatusSummary:
        """Derive a complete stateless status snapshot using the unified vector validity gate."""
        manifest = self.load_manifest()
        latest = self.load_latest_results(require_valid_vectors=False)
        require_sha = manifest.schema_version != "1.0"
        completed = 0
        failed_ids: list[str] = []
        pending_ids: list[str] = []
        invalid_vector_ids: list[str] = []

        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None:
                pending_ids.append(spec.item_id)
            elif rec.status == "ok":
                if validate_vectors:
                    val = self.validate_record_vector(rec, require_sha256=require_sha)
                    if not val.is_valid:
                        pending_ids.append(spec.item_id)
                        invalid_vector_ids.append(spec.item_id)
                        continue
                completed += 1
            else:
                failed_ids.append(spec.item_id)

        total = len(manifest.perturbations)
        return RunStatusSummary(
            run_dir=str(self.run_dir),
            run_id=manifest.run_id,
            title=manifest.title,
            dataset=manifest.dataset,
            total=total,
            completed=completed,
            failed=len(failed_ids),
            pending=len(pending_ids),
            is_complete=(completed == total and total > 0),
            report_exists=self.report_path.is_file(),
            pending_ids=pending_ids,
            failed_ids=failed_ids,
            invalid_vector_ids=invalid_vector_ids,
        )

    def render_handoff_markdown(self) -> str:
        """Render a concise cross-agent handoff brief from current disk state."""
        manifest = self.load_manifest()
        summary = self.status()
        latest = self.load_latest_results(require_valid_vectors=True)
        ok_records = [r for r in latest.values() if r.status == "ok"]
        ok_records.sort(key=lambda r: r.max_abs_lfc, reverse=True)

        lines = [
            f"# CellScreen Handoff — `{manifest.run_id}`",
            "",
            f"- **Run Directory:** `{self.run_dir}`",
            f"- **Dataset / Decoder:** `{manifest.dataset}` (control cell `{manifest.cell_idx}`)",
            f"- **Server URL:** `{manifest.server_url}`",
            f"- **Progress:** {summary.completed}/{summary.total} completed, {summary.failed} failed, {summary.pending} pending",
            f"- **HTML Report:** {'present (`report.html`)' if summary.report_exists else 'not generated yet'}",
            "",
            "## Next Command (Stateless Resume)",
            "```bash",
            f"uv run cellscreen run {self.run_dir}",
            "```",
        ]
        if summary.failed > 0:
            lines += [
                "",
                "To retry failed items:",
                "```bash",
                f"uv run cellscreen run {self.run_dir} --retry-errors",
                "```",
            ]
        if ok_records:
            lines += [
                "",
                "## Top Perturbations So Far (by max |LFC|)",
                "| Label | Modality | +DEGs | -DEGs | Max |LFC| | Top Up | Top Down |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
            for rec in ok_records[:10]:
                top_u = ", ".join(g.gene for g in rec.top_up[:3]) or "—"
                top_d = ", ".join(g.gene for g in rec.top_down[:3]) or "—"
                lines.append(
                    f"| {rec.label} | {rec.modality} | {rec.n_up} | {rec.n_down} | "
                    f"{rec.max_abs_lfc:.3f} | {top_u} | {top_d} |"
                )
        return "\n".join(lines) + "\n"

    @contextlib.contextmanager
    def acquire_lock(self, *, non_blocking: bool = True) -> Iterator[None]:
        """Acquire an OS-level advisory flock so two agents don't double-dispatch the same run."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(
                f"Another CellScreen worker holds the lock on {self.run_dir}. "
                "Wait for it to finish or inspect progress with `cellscreen status`."
            ) from exc
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps({"pid": os.getpid()}) + "\n")
            fh.flush()
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

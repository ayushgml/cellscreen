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
import io
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cellscreen.constants import ProvenanceStatus
from cellscreen.schemas import (
    PerturbationSpec,
    RunManifest,
    RunStatusSummary,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
    compute_execution_fingerprint,
    validate_safe_item_id,
)

if TYPE_CHECKING:
    from cellscreen.assets import ControlCellData
    from cellscreen.decoder import ExpressionDecoder

MANIFEST_FILENAME = "manifest.json"
RESULTS_FILENAME = "results.jsonl"
REPORT_FILENAME = "report.html"
ANALYSIS_FILENAME = "analysis.json"
TELEMETRY_FILENAME = "telemetry.json"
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


@contextlib.contextmanager
def acquire_path_lock(target_path: Path, *, non_blocking: bool = False) -> Iterator[None]:
    """Acquire an OS advisory flock scoped to a target file path before any run markers exist."""
    resolved = target_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_file = resolved.parent / f".{resolved.name}.lock"
    fh = lock_file.open("a+", encoding="utf-8")
    flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
    try:
        fcntl.flock(fh.fileno(), flags)
    except BlockingIOError as exc:
        fh.close()
        raise RuntimeError(f"Another process holds the publication lock on {resolved}.") from exc
    try:
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def validate_vector_bytes_with_arrays(
    raw_bytes: bytes,
    path: Path,
    *,
    expected_genes: list[str] | None = None,
    expected_genes_sha256: str | None = None,
    trusted_control_genes: list[str] | None = None,
    expected_sha256: str | None = None,
    tol: float = 1e-6,
) -> tuple[VectorValidationResult, dict[str, Any] | None]:
    """Validate in-memory NPZ bytes ONCE (SHA-256, unique genes, dtypes, finiteness, 1e-6 contrasts).

    Returns ``(VectorValidationResult, decoded_payload_or_None)`` from those exact verified bytes.
    """
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()

    if expected_sha256 is not None and actual_sha != expected_sha256:
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                error=f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}",
            ),
            None,
        )

    try:
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
            missing = [k for k in REQUIRED_VECTOR_KEYS if k not in data.files]
            if missing:
                return (
                    VectorValidationResult(
                        is_valid=False,
                        path=path,
                        sha256=actual_sha,
                        error=f"Missing required NPZ arrays: {', '.join(missing)}",
                    ),
                    None,
                )
            genes = data["genes"]
            ctrl = data["ctrl_expr"]
            base = data["baseline"]
            pred = data["predicted_expr"]
            lfc = data["predicted_lfc"]
    except Exception as exc:  # noqa: BLE001
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                error=f"Corrupt NPZ archive: {exc}",
            ),
            None,
        )

    try:
        decoded_genes = decode_gene_array(genes)
    except (ValueError, UnicodeDecodeError) as exc:
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                error=str(exc),
            ),
            None,
        )

    n_genes = len(decoded_genes)
    if any(not g for g in decoded_genes):
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Empty gene identifier found in NPZ archive",
            ),
            None,
        )
    if len(set(decoded_genes)) != n_genes:
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Duplicate gene identifiers found in NPZ archive",
            ),
            None,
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
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    n_genes=n_genes,
                    error=f"Invalid real numeric array '{name}': shape={arr.shape}, dtype={arr.dtype}",
                ),
                None,
            )
        with np.errstate(over="ignore", invalid="ignore"):
            arr_f32 = arr.astype(np.float32)
        if not np.all(np.isfinite(arr_f32)):
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    n_genes=n_genes,
                    error=f"Non-finite or float32-overflowed values in '{name}'",
                ),
                None,
            )
        converted[name] = arr_f32

    if expected_genes is not None:
        exp_genes = [g.upper() for g in expected_genes]
        if decoded_genes != exp_genes:
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    n_genes=n_genes,
                    error="Gene ordering or membership does not match expected control gene list",
                ),
                None,
            )
    if (
        expected_genes_sha256 is not None
        and compute_gene_order_sha256(decoded_genes) != expected_genes_sha256
    ):
        return (
            VectorValidationResult(
                is_valid=False,
                path=path,
                sha256=actual_sha,
                n_genes=n_genes,
                error="Gene ordering digest does not match manifest expected_genes_sha256",
            ),
            None,
        )
    if trusted_control_genes is not None:
        ctrl_upper = [g.upper() for g in trusted_control_genes]
        if decoded_genes != ctrl_upper:
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    n_genes=n_genes,
                    error="Gene membership, length, or ordering does not match trusted control gene list",
                ),
                None,
            )

    ctrl_f = converted["ctrl_expr"]
    base_f = converted["baseline"]
    pred_f = converted["predicted_expr"]
    lfc_f = converted["predicted_lfc"]

    with np.errstate(over="ignore", invalid="ignore"):
        direct_lfc = pred_f - ctrl_f
        decomp_lfc = (pred_f - base_f) + (base_f - ctrl_f)
        if not (np.all(np.isfinite(direct_lfc)) and np.all(np.isfinite(decomp_lfc))):
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    sha256=actual_sha,
                    n_genes=n_genes,
                    error="Non-finite contrast values computed from float32 arrays",
                ),
                None,
            )
        max_lfc_err = float(np.max(np.abs(direct_lfc - lfc_f)))
        max_decomp_err = float(np.max(np.abs(decomp_lfc - lfc_f)))

    if (
        not math.isfinite(max_lfc_err)
        or not math.isfinite(max_decomp_err)
        or max_lfc_err > tol
        or max_decomp_err > tol
    ):
        return (
            VectorValidationResult(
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
            ),
            None,
        )

    res = VectorValidationResult(
        is_valid=True,
        path=path,
        sha256=actual_sha,
        n_genes=n_genes,
        max_lfc_err=max_lfc_err,
        max_decomp_err=max_decomp_err,
    )
    payload = {
        "genes": decoded_genes,
        "ctrl_expr": ctrl_f,
        "baseline": base_f,
        "predicted_expr": pred_f,
        "predicted_lfc": lfc_f,
    }
    return res, payload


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
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return VectorValidationResult(is_valid=False, path=path, error=f"Read error: {exc}")
    res, _ = validate_vector_bytes_with_arrays(
        raw_bytes,
        path,
        expected_genes=expected_genes,
        expected_genes_sha256=expected_genes_sha256,
        trusted_control_genes=trusted_control_genes,
        expected_sha256=expected_sha256,
        tol=tol,
    )
    return res


def validate_control_pins(
    item_id: str,
    *,
    spec_control_digest: str | None,
    manifest_control_pack_sha256: str | None,
    actual_control_digest: str | None,
) -> str | None:
    """Validate every populated control pin independently against each other and the loaded control."""
    if (
        spec_control_digest is not None
        and manifest_control_pack_sha256 is not None
        and spec_control_digest != manifest_control_pack_sha256
    ):
        raise ValueError(
            f"Control digest pin conflict for '{item_id}': "
            f"spec.control_digest={spec_control_digest} != "
            f"manifest.control_pack_sha256={manifest_control_pack_sha256}."
        )
    if actual_control_digest is not None:
        if spec_control_digest is not None and actual_control_digest != spec_control_digest:
            raise ValueError(
                f"Control digest pin mismatch for '{item_id}': "
                f"pinned spec.control_digest={spec_control_digest}, loaded control={actual_control_digest}."
            )
        if (
            manifest_control_pack_sha256 is not None
            and actual_control_digest != manifest_control_pack_sha256
        ):
            raise ValueError(
                f"Control digest pin mismatch for '{item_id}': "
                f"pinned manifest.control_pack_sha256={manifest_control_pack_sha256}, "
                f"loaded control={actual_control_digest}."
            )
    return spec_control_digest or manifest_control_pack_sha256 or actual_control_digest


class RunStore:
    """Stateless reader/writer over a self-contained CellScreen run directory."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self._cached_control_genes: dict[tuple[str | None, str | None, str, int], list[str] | None] = {}
        self._cached_controls_pack: tuple[Path, int, int, str | None, str, dict[int, ControlCellData]] | None = None

    def resolve_controls_pack_path(self, manifest: RunManifest) -> Path | None:
        """Resolve a manifest's run-relative controls_pack_file strictly inside self.run_dir."""
        if not manifest.controls_pack_file:
            return None
        raw = manifest.controls_pack_file
        if Path(raw).is_absolute() or ".." in Path(raw).parts or "\\" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe controls_pack_file path '{raw}': must be run-relative inside {self.run_dir}.")
        candidate = (self.run_dir / raw).resolve()
        run_root = self.run_dir.resolve()
        if candidate == run_root or run_root not in candidate.parents:
            raise ValueError(f"Unsafe controls_pack_file path '{raw}': escapes run directory.")
        return candidate

    def load_controls_pack_cells(self, manifest: RunManifest) -> dict[int, ControlCellData] | None:
        """Load verified ControlCellData map from the run's portable controls_pack.json (stat-cached)."""
        pack_path = self.resolve_controls_pack_path(manifest)
        if pack_path is None:
            return None
        if not manifest.control_pack_sha256:
            raise ValueError(
                f"Manifest for '{manifest.run_id}' declares controls_pack_file='{manifest.controls_pack_file}' "
                "without pinning control_pack_sha256."
            )
        if not pack_path.is_file():
            raise FileNotFoundError(f"Controls pack not found: {pack_path}")
        st = pack_path.stat()
        cached = self._cached_controls_pack
        if (
            cached is not None
            and cached[0] == pack_path
            and cached[1] == st.st_mtime_ns
            and cached[2] == st.st_size
            and cached[3] == manifest.control_pack_sha256
            and cached[4] == manifest.dataset
        ):
            return cached[5]

        from cellscreen.controls import load_controls_pack

        cells = load_controls_pack(
            pack_path,
            expected_sha256=manifest.control_pack_sha256,
            expected_dataset=manifest.dataset,
        )
        self._cached_controls_pack = (
            pack_path,
            st.st_mtime_ns,
            st.st_size,
            manifest.control_pack_sha256,
            manifest.dataset,
            cells,
        )
        return cells

    def _get_offline_control_genes(
        self,
        dataset: str,
        cell_idx: int,
        *,
        asset_repo_id: str | None = None,
        revision: str | None = None,
    ) -> list[str] | None:
        if self.exists():
            m = self.load_manifest()
            if m.controls_pack_file:
                # Fail closed on pack load/hash/missing-cell errors: NEVER fall back to built-in HF controls!
                pack_cells = self.load_controls_pack_cells(m)
                if pack_cells is None or cell_idx not in pack_cells:
                    raise KeyError(
                        f"cell_idx={cell_idx} not found in portable controls pack '{m.controls_pack_file}'."
                    )
                return list(pack_cells[cell_idx].genes)
        key = (asset_repo_id, revision, dataset, cell_idx)
        if key in self._cached_control_genes:
            return self._cached_control_genes[key]
        try:
            from cellscreen.assets import CellGemmaAssetManager

            kwargs: dict[str, Any] = {"local_files_only": True}
            if asset_repo_id is not None:
                kwargs["model_id"] = asset_repo_id
            if revision is not None:
                kwargs["revision"] = revision
            am = CellGemmaAssetManager(**kwargs)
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
    def telemetry_path(self) -> Path:
        return self.run_dir / TELEMETRY_FILENAME

    @property
    def vectors_dir(self) -> Path:
        return self.run_dir / VECTORS_DIRNAME

    @property
    def lock_path(self) -> Path:
        return self.run_dir / LOCK_FILENAME

    def exists(self) -> bool:
        return self.manifest_path.is_file()

    def init(
        self,
        manifest: RunManifest,
        *,
        overwrite: bool = False,
        reset_results: bool = False,
        archive_existing: bool = False,
        staged_controls_pack: Path | None = None,
    ) -> RunManifest:
        """Create a new run directory and atomically write manifest.json under `.run.lock`.

        When ``overwrite=True`` and existing results or vector archives are present, callers
        must explicitly choose ``reset_results=True`` or ``archive_existing=True`` so stale
        results cannot silently collide with a new manifest.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        pack_lock_target = self.resolve_controls_pack_path(manifest) if manifest.controls_pack_file else None
        existing_pack_candidate = self.run_dir / "controls_pack.json"
        run_root_resolved = self.run_dir.resolve()
        # Collect ALL pack paths that may be written or moved (including existing controls_pack.json on archive_existing!)
        path_lock_targets: list[Path] = sorted(
            {
                *(p.resolve() for p in (pack_lock_target,) if p is not None),
                *(
                    (existing_pack_candidate.resolve(),)
                    if archive_existing
                    else ()
                ),
            },
            key=lambda p: str(p),
        )
        # Strict lock ordering matching import_controls_file (zero deadlock):
        # 1. ALL target pack path locks FIRST (sorted lexicographically)
        # 2. ALL owning run roots (outer ancestors + self.run_dir + any nested sub-run) outermost-to-innermost!
        with contextlib.ExitStack() as init_locks:
            outer_ancestors: list[Path] = []
            if path_lock_targets:
                for p_lock in path_lock_targets:
                    init_locks.enter_context(acquire_path_lock(p_lock))
                cand_roots = [
                    anc
                    for p_lock in path_lock_targets
                    for anc in (p_lock.parent, *p_lock.parent.parents)
                    if anc != run_root_resolved
                    and ((anc / "manifest.json").exists() or (anc / ".run.lock").exists())
                ]
                outer_ancestors = sorted(set(cand_roots), key=lambda p: len(p.parts))
                all_lock_roots = sorted({*outer_ancestors, run_root_resolved}, key=lambda p: len(p.parts))
                for root in all_lock_roots:
                    if root == run_root_resolved:
                        init_locks.enter_context(self.acquire_lock())
                    else:
                        init_locks.enter_context(RunStore(root).acquire_lock())
            else:
                init_locks.enter_context(self.acquire_lock())

            # Check ALL outer ancestor pins BEFORE any archive/reset/mutation, validating each
            # ancestor manifest with RunStore.load_manifest() so unreadable/invalid manifests fail closed!
            protected_targets: set[Path] = set()
            if pack_lock_target is not None and staged_controls_pack is not None:
                protected_targets.add(pack_lock_target.resolve())
            if archive_existing and existing_pack_candidate.exists():
                protected_targets.add(existing_pack_candidate.resolve())
            if protected_targets:
                for anc in outer_ancestors:
                    anc_store = RunStore(anc)
                    if anc_store.manifest_path.is_file():
                        anc_manifest = anc_store.load_manifest()
                        anc_pinned = anc_store.resolve_controls_pack_path(anc_manifest)
                        if anc_pinned is not None and anc_pinned.resolve() in protected_targets:
                            raise ValueError(
                                f"Refusing to modify or move controls pack '{anc_pinned}' pinned by outer active run '{anc.name}'."
                            )
            existing_pack = self.run_dir / "controls_pack.json"
            staged_resolved = staged_controls_pack.expanduser().resolve() if staged_controls_pack is not None else None
            # Read exact raw bytes BEFORE any --archive-existing move so CRLF and in-place packs survive intact!
            staged_bytes: bytes | None = None
            if staged_resolved is not None and manifest.controls_pack_file:
                staged_bytes = staged_resolved.read_bytes()
                if manifest.control_pack_sha256:
                    staged_sha = hashlib.sha256(staged_bytes).hexdigest()
                    if staged_sha != manifest.control_pack_sha256:
                        raise ValueError(
                            f"Staged controls pack SHA-256 mismatch: expected {manifest.control_pack_sha256}, "
                            f"got {staged_sha}."
                        )

            in_place_fresh_pack = (
                staged_resolved is not None
                and existing_pack.exists()
                and existing_pack.resolve() == staged_resolved
            )
            has_manifest = self.manifest_path.exists()
            has_results = self.results_path.is_file() and self.results_path.stat().st_size > 0
            has_vectors = self.vectors_dir.is_dir() and any(self.vectors_dir.rglob("*.npz"))
            other_sidecars = any(
                p.exists()
                for p in (self.report_path, self.analysis_path, self.telemetry_path)
            )
            has_existing_pack = existing_pack.exists() and not (
                in_place_fresh_pack and not has_manifest and not has_results and not has_vectors and not other_sidecars
            )
            has_sidecars = other_sidecars or has_existing_pack
            has_existing_state = has_results or has_vectors or has_sidecars

            if has_manifest and not overwrite:
                raise FileExistsError(
                    f"Run manifest already exists at {self.manifest_path}. "
                    "Use overwrite=True (with reset_results=True or archive_existing=True) "
                    "or pick a new run directory."
                )

            # Guard against existing artifacts even if manifest.json was removed/interrupted mid-archive
            if has_existing_state and not (reset_results or archive_existing):
                raise RuntimeError(
                    f"Existing results, vector archives, or sidecars found in {self.run_dir}. "
                    "Pass --reset-results or --archive-existing (with --overwrite if manifest exists)."
                )

            if archive_existing and (has_manifest or has_existing_state):
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
                archive_dir = self.run_dir / "_archive" / stamp
                archive_dir.mkdir(parents=True, exist_ok=True)
                # Move data & sidecars FIRST, and manifest.json LAST so an interrupted archive remains recoverable
                for p in (
                    self.results_path,
                    self.report_path,
                    self.analysis_path,
                    self.telemetry_path,
                    existing_pack,
                ):
                    if p.exists():
                        shutil.move(str(p), str(archive_dir / p.name))
                if self.vectors_dir.is_dir() and any(self.vectors_dir.iterdir()):
                    shutil.move(str(self.vectors_dir), str(archive_dir / VECTORS_DIRNAME))
                if self.manifest_path.exists():
                    shutil.move(str(self.manifest_path), str(archive_dir / self.manifest_path.name))
            elif reset_results:
                # Verify vectors_dir is strictly inside run_dir (not a symlink escape) before unlinking
                run_root = self.run_dir.resolve()
                if self.vectors_dir.exists() or self.vectors_dir.is_symlink():
                    vec_resolved = self.vectors_dir.resolve()
                    if self.vectors_dir.is_symlink() or (
                        vec_resolved != run_root and run_root not in vec_resolved.parents
                    ):
                        raise ValueError(
                            f"Refusing to reset unsafe vectors directory outside run root: {self.vectors_dir}"
                        )
                    if self.vectors_dir.is_dir():
                        for npz in sorted(self.vectors_dir.rglob("*.npz")):
                            if npz.is_symlink():
                                # Unlink symlink entries directly without following/touching targets
                                npz.unlink()
                                continue
                            npz_res = npz.resolve()
                            if vec_resolved in npz_res.parents:
                                npz.unlink()
                        # Prune empty nested directories inside vectors_dir (bottom-up)
                        for sub in sorted(
                            (p for p in self.vectors_dir.rglob("*") if p.is_dir() and not p.is_symlink()),
                            key=lambda p: len(p.parts),
                            reverse=True,
                        ):
                            sub_res = sub.resolve()
                            if vec_resolved in sub_res.parents and not any(sub.iterdir()):
                                sub.rmdir()
                self._atomic_write_text(self.results_path, "")
                for sidecar in (self.report_path, self.analysis_path, self.telemetry_path):
                    if sidecar.exists():
                        sidecar.unlink()

            self.vectors_dir.mkdir(parents=True, exist_ok=True)
            if manifest.controls_pack_file:
                pack_dest = self.resolve_controls_pack_path(manifest)
                assert pack_dest is not None
                if staged_bytes is not None:
                    pack_dest.parent.mkdir(parents=True, exist_ok=True)
                    self._atomic_write_bytes(pack_dest, staged_bytes)
                    if manifest.control_pack_sha256:
                        installed_sha = compute_file_sha256(pack_dest)
                        if installed_sha != manifest.control_pack_sha256:
                            raise ValueError(
                                f"Installed controls pack hash mismatch at {pack_dest}: "
                                f"expected {manifest.control_pack_sha256}, got {installed_sha}."
                            )
                else:
                    # Existing-pack init (staged_controls_pack omitted): verify exact pack bytes under BOTH locks BEFORE publishing manifest!
                    if not pack_dest.is_file():
                        raise FileNotFoundError(
                            f"Declared controls_pack_file not found at {pack_dest} during RunStore.init."
                        )
                    if manifest.control_pack_sha256:
                        existing_sha = compute_file_sha256(pack_dest)
                        if existing_sha != manifest.control_pack_sha256:
                            raise ValueError(
                                f"Existing controls pack SHA-256 mismatch at {pack_dest}: "
                                f"expected {manifest.control_pack_sha256}, got {existing_sha}."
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
        """Parse results.jsonl by raw physical LF lines so torn UTF-8 tails never break earlier rows."""
        if not self.results_path.is_file():
            return [], [], None
        raw_bytes = self.results_path.read_bytes()
        raw_lines = [line.rstrip(b"\r") for line in raw_bytes.split(b"\n")]
        non_empty = [
            (idx + 1, line.strip()) for idx, line in enumerate(raw_lines) if line.strip()
        ]
        if not non_empty:
            return [], [], None

        records: list[ScreenResultRecord] = []
        malformed_middle: list[int] = []
        truncated_tail: int | None = None
        last_pos = len(non_empty) - 1

        for pos, (line_no, line_bytes) in enumerate(non_empty):
            try:
                line_str = line_bytes.decode("utf-8")
                records.append(ScreenResultRecord.model_validate_json(line_str))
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
        require_vector_file: bool | None = None,
    ) -> Path:
        """Resolve an item's NPZ archive strictly inside vectors/ (requiring vector_file on v1.1+)."""
        if record is not None and record.vector_file:
            return self._ensure_inside_vectors_dir(
                self.run_dir / record.vector_file,
                record.vector_file,
            )
        strict_v11 = (
            require_vector_file
            if require_vector_file is not None
            else (self.exists() and self.load_manifest().schema_version != "1.0")
        )
        if strict_v11:
            raise ValueError(
                f"Missing required record.vector_file for v1.1+ item '{item_id}' "
                "(legacy vectors/<item_id>.npz fallback is disabled for v1.1+)"
            )
        if not item_id or "/" in item_id or "\\" in item_id or ".." in item_id:
            raise ValueError(f"Unsafe item_id for vector lookup: {item_id!r}")
        return self._ensure_inside_vectors_dir(
            self.vectors_dir / f"{item_id}.npz",
            item_id,
        )

    def resolve_expected_control_digests(self, manifest: RunManifest) -> dict[str, str]:
        """Resolve per-item expected control digests from portable control pack, explicit pins, or cached HF controls."""
        if manifest.schema_version == "1.0":
            return {}
        resolved: dict[str, str] = {}
        pack_cells = self.load_controls_pack_cells(manifest) if manifest.controls_pack_file else None
        # When controls_pack_file is configured, manifest.control_pack_sha256 pins the pack file
        # itself (already verified by load_controls_pack), NOT an individual cell's digest.
        manifest_cell_pin = None if manifest.controls_pack_file else manifest.control_pack_sha256

        am = None
        if pack_cells is None:
            try:
                from cellscreen.assets import CellGemmaAssetManager

                am = CellGemmaAssetManager(
                    model_id=manifest.effective_asset_repo_id(),
                    revision=manifest.asset_revision,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001
                am = None

        cell_digests: dict[int, str | None] = {}
        for spec in manifest.perturbations:
            cidx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
            actual_ctrl: str | None = None
            if pack_cells is not None:
                if cidx not in pack_cells:
                    raise KeyError(
                        f"cell_idx={cidx} not found in portable controls pack '{manifest.controls_pack_file}'."
                    )
                actual_ctrl = pack_cells[cidx].compute_digest()
            elif am is not None:
                if cidx not in cell_digests:
                    try:
                        cell = am.load_control_cell(manifest.dataset, cidx)
                        cell_digests[cidx] = cell.compute_digest()
                    except Exception:  # noqa: BLE001
                        cell_digests[cidx] = None
                actual_ctrl = cell_digests[cidx]
            ctrl_sha = validate_control_pins(
                spec.item_id,
                spec_control_digest=spec.control_digest,
                manifest_control_pack_sha256=manifest_cell_pin,
                actual_control_digest=actual_ctrl,
            )
            if ctrl_sha is not None:
                resolved[spec.item_id] = ctrl_sha
        return resolved

    def resolve_expected_fingerprints(
        self,
        manifest: RunManifest,
    ) -> dict[str, str] | None:
        """Attempt per-item offline resolution of exact execution_fingerprints from cached assets.

        Validates control pins first (independently of decoder availability) and resolves each
        item independently regardless of historical row fields.
        """
        if manifest.schema_version == "1.0":
            return None
        resolved_ctrls = self.resolve_expected_control_digests(manifest)
        try:
            from cellscreen.assets import CellGemmaAssetManager

            am = CellGemmaAssetManager(
                model_id=manifest.effective_asset_repo_id(),
                revision=manifest.asset_revision,
                local_files_only=True,
            )
            digests = am.load_decoder_digests(
                manifest.dataset,
                tokenizer_model_id=manifest.model_id,
            )
        except Exception:  # noqa: BLE001
            return None

        fps: dict[str, str] = {}
        for spec in manifest.perturbations:
            ctrl_sha = resolved_ctrls.get(spec.item_id)
            if ctrl_sha is None:
                continue
            fps[spec.item_id] = compute_execution_fingerprint(
                manifest,
                spec,
                decoder_sha256=digests.get("decoder_sha256"),
                mean_delta_sha256=digests.get("mean_delta_sha256"),
                control_sha256=ctrl_sha,
                tokenizer_sha256=digests.get("tokenizer_sha256"),
                asset_revision=digests.get("asset_revision"),
            )
        return fps or None

    def _resolve_record_validation_inputs(
        self,
        record: ScreenResultRecord,
        *,
        require_sha256: bool = False,
        expected_genes: list[str] | None = None,
        trusted_control_genes: list[str] | None = None,
    ) -> tuple[Path | None, str | None, list[str] | None, VectorValidationResult | None]:
        manifest = self.load_manifest() if self.exists() else None
        is_v11 = bool(manifest is not None and manifest.schema_version != "1.0")
        try:
            path = self.resolve_vector_path(
                record.item_id,
                record=record,
                require_vector_file=is_v11,
            )
        except ValueError as exc:
            return None, None, None, VectorValidationResult(is_valid=False, path=self.vectors_dir, error=str(exc))

        if (require_sha256 or is_v11) and not record.vector_sha256:
            return (
                path,
                None,
                None,
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    error="Missing vector_sha256 on v1.1+ record",
                ),
            )
        manifest_genes_sha = manifest.expected_genes_sha256 if manifest is not None else None
        effective_genes_sha = manifest_genes_sha or record.gene_order_sha256
        if (
            manifest_genes_sha is not None
            and record.gene_order_sha256 is not None
            and manifest_genes_sha != record.gene_order_sha256
        ):
            return (
                path,
                None,
                None,
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    error="Record gene_order_sha256 conflicts with manifest expected_genes_sha256",
                ),
            )
        eff_trusted_genes = trusted_control_genes
        if eff_trusted_genes is None and expected_genes is None:
            asset_repo = manifest.effective_asset_repo_id() if manifest is not None else None
            asset_rev = manifest.asset_revision if manifest is not None else None
            offline_genes = self._get_offline_control_genes(
                record.dataset,
                record.cell_idx,
                asset_repo_id=asset_repo,
                revision=asset_rev,
            )
            if offline_genes is not None:
                eff_trusted_genes = offline_genes
        return path, effective_genes_sha, eff_trusted_genes, None

    def load_and_validate_record_vectors(
        self,
        record: ScreenResultRecord,
        *,
        require_sha256: bool = False,
        expected_genes: list[str] | None = None,
        trusted_control_genes: list[str] | None = None,
        expected_sha256: str | None = None,
        tol: float = 1e-6,
    ) -> tuple[VectorValidationResult, dict[str, Any] | None]:
        """Read an item's NPZ bytes ONCE, run FULL store validation on those bytes, and return decoded arrays."""
        path, effective_genes_sha, eff_trusted_genes, early_err = self._resolve_record_validation_inputs(
            record,
            require_sha256=require_sha256,
            expected_genes=expected_genes,
            trusted_control_genes=trusted_control_genes,
        )
        if early_err is not None or path is None:
            return early_err or VectorValidationResult(is_valid=False, path=self.vectors_dir, error="Invalid path"), None

        if not path.is_file():
            return VectorValidationResult(is_valid=False, path=path, error=f"Vector archive not found: {path}"), None
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            return VectorValidationResult(is_valid=False, path=path, error=f"Read error: {exc}"), None

        if expected_sha256 is not None and record.vector_sha256 and expected_sha256 != record.vector_sha256:
            return (
                VectorValidationResult(
                    is_valid=False,
                    path=path,
                    error=(
                        f"Expected SHA-256 ({expected_sha256}) conflicts with "
                        f"record vector_sha256 ({record.vector_sha256})"
                    ),
                ),
                None,
            )
        eff_sha = expected_sha256 or record.vector_sha256
        return validate_vector_bytes_with_arrays(
            raw_bytes,
            path,
            expected_genes=expected_genes,
            expected_genes_sha256=effective_genes_sha,
            trusted_control_genes=eff_trusted_genes,
            expected_sha256=eff_sha,
            tol=tol,
        )

    def validate_record_vector(
        self,
        record: ScreenResultRecord,
        *,
        require_sha256: bool = False,
        expected_genes: list[str] | None = None,
        trusted_control_genes: list[str] | None = None,
        tol: float = 1e-6,
    ) -> VectorValidationResult:
        """Validate the NPZ archive referenced by one ScreenResultRecord."""
        path, effective_genes_sha, eff_trusted_genes, early_err = self._resolve_record_validation_inputs(
            record,
            require_sha256=require_sha256,
            expected_genes=expected_genes,
            trusted_control_genes=trusted_control_genes,
        )
        if early_err is not None or path is None:
            return early_err or VectorValidationResult(is_valid=False, path=self.vectors_dir, error="Invalid path")
        return validate_vector_archive(
            path,
            expected_genes=expected_genes,
            expected_genes_sha256=effective_genes_sha,
            trusted_control_genes=eff_trusted_genes,
            expected_sha256=record.vector_sha256,
            tol=tol,
        )

    def _record_matches_execution(
        self,
        rec: ScreenResultRecord,
        *,
        manifest: RunManifest | None,
        spec_map: Mapping[str, PerturbationSpec],
        expected_fingerprints: Mapping[str, str] | None,
        expected_control_digests: Mapping[str, str] | None,
        allow_mixed_provenance: bool,
    ) -> bool:
        if manifest is not None and rec.item_id not in spec_map:
            # Enforce active manifest membership so removed items never leak into results/tables/handoff
            return False
        spec = spec_map.get(rec.item_id)
        is_v11 = bool(manifest is not None and manifest.schema_version != "1.0")

        # On v1.1+, ALWAYS require:
        # 1. Non-null execution_fingerprint (so mixed reports can always display exact provenance)
        # 2. Matching canonical condition_sha256
        # 3. Matching resolved control identity (even under allow_mixed_provenance)
        exp_ctrl: str | None = None
        if is_v11 and manifest is not None and spec is not None:
            if not rec.execution_fingerprint:
                return False
            exp_cond = compute_condition_digest(manifest, spec)
            if rec.condition_sha256 != exp_cond:
                return False
            manifest_cell_pin = None if manifest.controls_pack_file else manifest.control_pack_sha256
            exp_ctrl = (
                expected_control_digests.get(rec.item_id)
                if expected_control_digests is not None
                else None
            ) or spec.control_digest or manifest_cell_pin
            if exp_ctrl is not None and rec.control_sha256 != exp_ctrl:
                return False

        # Reserve exact-match early return strictly for a verified execution_fingerprint match.
        has_verified_exec_fp = (
            expected_fingerprints is not None
            and rec.item_id in expected_fingerprints
            and rec.execution_fingerprint == expected_fingerprints[rec.item_id]
        )
        if has_verified_exec_fp:
            return True

        if not allow_mixed_provenance:
            if expected_fingerprints is not None and rec.item_id in expected_fingerprints:
                return False
            if is_v11 and manifest is not None and spec is not None:
                exp_cfg = compute_config_fingerprint(manifest, spec)
                return bool(
                    rec.config_fingerprint == exp_cfg and rec.execution_fingerprint is not None
                )
            return True

        # Cross-execution / config-only reuse under allow_mixed_provenance strictly requires a
        # valid 'ok' record AND (on v1.1+) a non-null verified control digest match.
        if rec.status != "ok":
            return False
        if is_v11:
            return bool(
                rec.execution_fingerprint
                and exp_ctrl is not None
                and rec.control_sha256 is not None
                and rec.control_sha256 == exp_ctrl
            )
        return True

    def load_latest_results(
        self,
        *,
        require_valid_vectors: bool = False,
        expected_fingerprints: Mapping[str, str] | None = None,
        expected_control_digests: Mapping[str, str] | None = None,
        allow_mixed_provenance: bool = False,
    ) -> dict[str, ScreenResultRecord]:
        """Return deduplicated latest record per item_id filtered by active execution provenance.

        When ``expected_fingerprints`` is supplied (or resolved offline from cached assets) and
        ``allow_mixed_provenance=False``, only matching ``ok`` records satisfy completion—allowing
        ``full-cap -> short-cap -> full-cap`` resume to find each fingerprint's immutable NPZ
        without overwriting prior executions.
        """
        manifest = self.load_manifest() if self.exists() else None
        spec_map = {s.item_id: s for s in manifest.perturbations} if manifest is not None else {}
        require_sha = bool(manifest is not None and manifest.schema_version != "1.0")
        raw_recs = self.load_results_raw()
        eff_fps = expected_fingerprints
        eff_ctrls = expected_control_digests
        if manifest is not None and manifest.schema_version != "1.0":
            if eff_fps is None:
                eff_fps = self.resolve_expected_fingerprints(manifest)
            if eff_ctrls is None:
                eff_ctrls = self.resolve_expected_control_digests(manifest)

        latest: dict[str, ScreenResultRecord] = {}
        for rec in raw_recs:
            if not self._record_matches_execution(
                rec,
                manifest=manifest,
                spec_map=spec_map,
                expected_fingerprints=eff_fps,
                expected_control_digests=eff_ctrls,
                allow_mixed_provenance=allow_mixed_provenance,
            ):
                continue
            prev = latest.get(rec.item_id)
            if prev is None or prev.status != "ok" or rec.status == "ok":
                latest[rec.item_id] = rec
        if not require_valid_vectors:
            return latest
        filtered: dict[str, ScreenResultRecord] = {}
        for item_id, rec in latest.items():
            if rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                if not val.is_valid:
                    continue
            filtered[item_id] = rec
        return filtered

    def audit_storage(
        self,
        *,
        records_snapshot: Mapping[str, ScreenResultRecord] | None = None,
    ) -> StorageAuditResult:
        """Audit results.jsonl line integrity, NPZ validity, and orphaned vector archives."""
        records, malformed_middle, truncated_tail = self._parse_results_lines()
        manifest = self.load_manifest() if self.exists() else None
        require_sha = bool(manifest is not None and manifest.schema_version != "1.0")

        referenced_paths: set[Path] = set()
        invalid_vectors: dict[str, str] = {}

        for rec in records:
            if rec.vector_file or (rec.status == "ok" and not require_sha):
                try:
                    referenced_paths.add(
                        self.resolve_vector_path(
                            rec.item_id, record=rec, require_vector_file=require_sha
                        )
                    )
                except ValueError:
                    pass

        latest = (
            dict(records_snapshot)
            if records_snapshot is not None
            else self.load_latest_results(require_valid_vectors=False)
        )
        for item_id, rec in latest.items():
            if rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                if not val.is_valid:
                    invalid_vectors[item_id] = val.error or "Invalid vector archive"

        orphans: list[str] = []
        if self.vectors_dir.is_dir():
            for npz in sorted(self.vectors_dir.rglob("*.npz")):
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
        expected_fingerprints: Mapping[str, str] | None = None,
        expected_control_digests: Mapping[str, str] | None = None,
        allow_mixed_provenance: bool = False,
    ) -> list[PerturbationSpec]:
        """Compute exact remaining perturbations from disk state alone.

        When ``validate_vectors`` is True, an ``ok`` record whose NPZ is missing, corrupt,
        or fails contrast/digest validation is treated as incomplete so recovery is never
        suppressed.
        """
        manifest = self.load_manifest()
        latest = self.load_latest_results(
            require_valid_vectors=False,
            expected_fingerprints=expected_fingerprints,
            expected_control_digests=expected_control_digests,
            allow_mixed_provenance=allow_mixed_provenance,
        )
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

    def allocate_immutable_vector_path(
        self,
        item_id: str,
        execution_fingerprint: str,
    ) -> str:
        """Allocate a collision-free immutable vector path `vectors/<item_id>__<fp[:12]>_<seq>.npz`.

        Reserves both existing files on disk AND every historical `vector_file` recorded in
        `results.jsonl` so a previously published filename is never reissued even if deleted.
        """
        safe_id = validate_safe_item_id(item_id)
        fp_tag = re.sub(r"[^a-zA-Z0-9]", "", execution_fingerprint)[:12] or "nofp"
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        historical_rels: set[str] = set()
        if self.results_path.is_file():
            for rec in self.load_results_raw():
                if rec.vector_file:
                    historical_rels.add(str(Path(rec.vector_file)))
        for seq in range(1, 10000):
            rel = f"{VECTORS_DIRNAME}/{safe_id}__{fp_tag}_{seq:03d}.npz"
            candidate = self._ensure_inside_vectors_dir(self.run_dir / rel, rel)
            norm_rel = str(candidate.relative_to(self.run_dir))
            if not candidate.exists() and not candidate.is_symlink() and norm_rel not in historical_rels:
                return norm_rel
        raise RuntimeError(f"Exhausted immutable vector sequence numbers for {safe_id}__{fp_tag}")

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
        allow_overwrite: bool = False,
    ) -> tuple[str, str]:
        """Atomically persist full float32 arrays inside vectors/ and return (rel_path, sha256)."""
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        is_v11 = self.exists() and self.load_manifest().schema_version != "1.0"
        if is_v11 and allow_overwrite:
            raise ValueError(
                "Overwriting published vector archives (allow_overwrite=True) is forbidden on schema v1.1+ runs."
            )
        if rel_path is not None:
            target = self._ensure_inside_vectors_dir(self.run_dir / rel_path, rel_path)
            target_rel = str(target.relative_to(self.run_dir))
        else:
            if is_v11:
                rel_alloc = self.allocate_immutable_vector_path(item_id, "direct")
                target = self._ensure_inside_vectors_dir(self.run_dir / rel_alloc, rel_alloc)
                target_rel = str(target.relative_to(self.run_dir))
            else:
                target = self.resolve_vector_path(item_id, require_vector_file=False)
                target_rel = str(target.relative_to(self.run_dir))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not allow_overwrite and target.exists():
            raise FileExistsError(f"Refusing to overwrite immutable vector archive: {target_rel}")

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
            if allow_overwrite:
                os.replace(tmp_name, target)
            else:
                # Atomic non-overwriting publish via hard link + unlink tmp
                os.link(tmp_name, target)
                os.unlink(tmp_name)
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
        *,
        allow_overwrite: bool | None = None,
    ) -> str:
        """Atomically persist full continuous expression & LFC vectors.

        Enforces immutable publishing (`allow_overwrite=False`) by default on v1.1+ runs;
        legacy v1.0 runs allow in-place overwrite unless explicitly disabled.
        """
        is_v11 = self.exists() and self.load_manifest().schema_version != "1.0"
        eff_overwrite = (not is_v11) if allow_overwrite is None else allow_overwrite
        rel_path, _ = self.save_vectors_with_digest(
            item_id,
            genes,
            ctrl_expr,
            baseline,
            predicted_expr,
            predicted_lfc,
            allow_overwrite=eff_overwrite,
        )
        return rel_path

    def load_vectors(
        self,
        item_id: str,
        *,
        record: ScreenResultRecord | None = None,
    ) -> dict[str, np.ndarray]:
        """Load ONLY the 5 validated required vector arrays (never untrusted auxiliary arrays)."""
        resolved_rec = record
        if resolved_rec is None and self.results_path.is_file():
            resolved_rec = self.load_latest_results(require_valid_vectors=False).get(item_id)
        path = self.resolve_vector_path(item_id, record=resolved_rec)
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

    def status(
        self,
        *,
        validate_vectors: bool = True,
        expected_fingerprints: Mapping[str, str] | None = None,
        expected_control_digests: Mapping[str, str] | None = None,
        allow_mixed_provenance: bool = False,
    ) -> RunStatusSummary:
        """Derive a complete stateless status snapshot using the unified vector validity gate."""
        manifest = self.load_manifest()
        eff_fps = expected_fingerprints
        eff_ctrls = expected_control_digests
        if manifest.schema_version != "1.0":
            if eff_fps is None:
                eff_fps = self.resolve_expected_fingerprints(manifest)
            if eff_ctrls is None:
                eff_ctrls = self.resolve_expected_control_digests(manifest)
        latest = self.load_latest_results(
            require_valid_vectors=False,
            expected_fingerprints=eff_fps,
            expected_control_digests=eff_ctrls,
            allow_mixed_provenance=allow_mixed_provenance,
        )
        require_sha = manifest.schema_version != "1.0"
        completed = 0
        failed_ids: list[str] = []
        pending_ids: list[str] = []
        invalid_vector_ids: list[str] = []
        seen_fps: set[str] = set()
        reused_other_fp = False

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
                if rec.execution_fingerprint:
                    seen_fps.add(rec.execution_fingerprint)
                if manifest.schema_version != "1.0":
                    if eff_fps is not None and spec.item_id in eff_fps:
                        if rec.execution_fingerprint != eff_fps[spec.item_id]:
                            reused_other_fp = True
                    elif rec.config_fingerprint != compute_config_fingerprint(manifest, spec):
                        reused_other_fp = True
            else:
                failed_ids.append(spec.item_id)

        total = len(manifest.perturbations)
        sorted_fps = sorted(seen_fps)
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
            mixed_provenance=reused_other_fp,
            execution_fingerprints=sorted_fps,
        )

    def write_telemetry_sidecar(
        self,
        *,
        expected_fingerprints: Mapping[str, str] | None = None,
        expected_control_digests: Mapping[str, str] | None = None,
        allow_mixed_provenance: bool = False,
        records_snapshot: Mapping[str, ScreenResultRecord] | None = None,
    ) -> Path:
        """Atomically publish telemetry.json from current manifest + vector-validated results."""
        manifest = self.load_manifest()
        require_sha = manifest.schema_version != "1.0"
        latest = (
            dict(records_snapshot)
            if records_snapshot is not None
            else self.load_latest_results(
                require_valid_vectors=False,
                expected_fingerprints=expected_fingerprints,
                expected_control_digests=expected_control_digests,
                allow_mixed_provenance=allow_mixed_provenance,
            )
        )
        items: list[dict[str, Any]] = []
        n_invalid_vectors = 0
        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None:
                continue
            item_status = rec.status
            vector_valid: bool | None = None
            vector_error: str | None = None
            if rec.status == "ok":
                val = self.validate_record_vector(rec, require_sha256=require_sha)
                vector_valid = val.is_valid
                if not val.is_valid:
                    item_status = "invalid_vector"
                    vector_error = val.error or "Invalid vector archive"
                    n_invalid_vectors += 1
            items.append(
                {
                    "item_id": rec.item_id,
                    "label": rec.label,
                    "status": item_status,
                    "vector_valid": vector_valid,
                    "vector_error": vector_error,
                    "condition_sha256": rec.condition_sha256,
                    "execution_fingerprint": rec.execution_fingerprint,
                    "tokenizer_sha256": rec.tokenizer_sha256,
                    "server_model": rec.server_model,
                    "finish_reason": rec.finish_reason,
                    "at_token_cap": rec.at_token_cap,
                    "effective_seed": rec.effective_seed,
                    "effective_max_tokens": rec.effective_max_tokens,
                    "effective_temperature": rec.effective_temperature,
                    "effective_top_p": rec.effective_top_p,
                    "effective_top_k": rec.effective_top_k,
                    "parse_mode": rec.parse_mode,
                    "collision_policy": rec.collision_policy,
                    "prompt_tokens": rec.prompt_tokens,
                    "completion_tokens": rec.completion_tokens,
                    "latency_ms": rec.latency_ms,
                    "client_semaphore_wait_ms": rec.client_semaphore_wait_ms,
                    "http_attempts": rec.http_attempts,
                    "http_attempt_latencies_ms": rec.http_attempt_latencies_ms,
                    "server_latency_ms": rec.server_latency_ms,
                    "server_lock_wait_ms": rec.server_lock_wait_ms,
                    "server_service_ms": rec.server_service_ms,
                    "server_prompt_tps": rec.server_prompt_tps,
                    "server_generation_tps": rec.server_generation_tps,
                    "server_peak_memory_gb": rec.server_peak_memory_gb,
                    "decode_and_write_ms": rec.decode_and_write_ms,
                }
            )
        payload = {
            "schema_version": manifest.schema_version,
            "run_id": manifest.run_id,
            "dataset": manifest.dataset,
            "generated_at": datetime.now(UTC).isoformat(),
            "n_invalid_vectors": n_invalid_vectors,
            "items": items,
        }
        self._atomic_write_text(self.telemetry_path, json.dumps(payload, indent=2) + "\n")
        return self.telemetry_path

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
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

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

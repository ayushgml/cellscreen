"""Stateless filesystem-backed run store enabling zero-friction agent handoff.

Run directory layout:
    <run_dir>/
    ├── manifest.json         # Immutable run definition (RunManifest)
    ├── results.jsonl         # Append-only, fsync-flushed ScreenResultRecord lines
    ├── vectors/              # Full float32 predicted_expr & predicted_lfc arrays (<item_id>.npz)
    ├── report.html           # Deterministically generated interactive HTML report
    └── .run.lock             # OS-managed advisory flock (never stale across crashes)
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cellscreen.schemas import (
    PerturbationSpec,
    RunManifest,
    RunStatusSummary,
    ScreenResultRecord,
)

MANIFEST_FILENAME = "manifest.json"
RESULTS_FILENAME = "results.jsonl"
REPORT_FILENAME = "report.html"
VECTORS_DIRNAME = "vectors"
LOCK_FILENAME = ".run.lock"


class RunStore:
    """Stateless reader/writer over a self-contained CellScreen run directory."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()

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
        return RunManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def load_results_raw(self) -> list[ScreenResultRecord]:
        """Load every valid record in results.jsonl in append order.

        Tolerates a trailing partial line from a hard kill (SIGKILL/power loss)
        so resume remains safe across interrupted agent sessions.
        """
        if not self.results_path.is_file():
            return []
        records: list[ScreenResultRecord] = []
        with self.results_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    records.append(ScreenResultRecord.model_validate_json(line))
                except Exception:  # noqa: BLE001
                    # Only silently skip a truncated final line; malformed middle lines are skipped
                    # defensively so one corrupted entry cannot block resuming the rest of the run.
                    _ = line_no
                    continue
        return records

    def load_latest_results(self) -> dict[str, ScreenResultRecord]:
        """Return deduplicated latest record per item_id (an 'ok' record is sticky over older errors)."""
        latest: dict[str, ScreenResultRecord] = {}
        for rec in self.load_results_raw():
            prev = latest.get(rec.item_id)
            if prev is None or prev.status != "ok" or rec.status == "ok":
                latest[rec.item_id] = rec
        return latest

    def pending_perturbations(
        self,
        *,
        retry_errors: bool = False,
    ) -> list[PerturbationSpec]:
        """Compute exact remaining perturbations from disk state alone (zero in-memory state)."""
        manifest = self.load_manifest()
        latest = self.load_latest_results()
        pending: list[PerturbationSpec] = []
        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None or (retry_errors and rec.status == "error"):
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
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"{VECTORS_DIRNAME}/{item_id}.npz"
        target = self.run_dir / rel_path
        fd, tmp_name = tempfile.mkstemp(prefix=f".{item_id}.", suffix=".npz", dir=self.vectors_dir)
        os.close(fd)
        try:
            np.savez_compressed(
                tmp_name,
                genes=np.asarray(genes, dtype="<U32"),
                ctrl_expr=ctrl_expr.astype(np.float32),
                baseline=baseline.astype(np.float32),
                predicted_expr=predicted_expr.astype(np.float32),
                predicted_lfc=predicted_lfc.astype(np.float32),
            )
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return rel_path

    def load_vectors(self, item_id: str) -> dict[str, np.ndarray]:
        path = self.vectors_dir / f"{item_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Vector archive not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def status(self) -> RunStatusSummary:
        """Derive a complete stateless status snapshot from manifest.json + results.jsonl."""
        manifest = self.load_manifest()
        latest = self.load_latest_results()
        completed = 0
        failed_ids: list[str] = []
        pending_ids: list[str] = []

        for spec in manifest.perturbations:
            rec = latest.get(spec.item_id)
            if rec is None:
                pending_ids.append(spec.item_id)
            elif rec.status == "ok":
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
        )

    def render_handoff_markdown(self) -> str:
        """Render a concise cross-agent handoff brief from current disk state."""
        manifest = self.load_manifest()
        summary = self.status()
        latest = self.load_latest_results()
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

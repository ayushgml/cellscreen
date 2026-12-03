"""Stateless async perturbation fanner for CellScreen.

Reads pending perturbations from a run directory's manifest.json + results.jsonl,
fans out concurrent requests to the local CellScreen MLX server, reconstructs continuous
post-perturbation expression & LFC via Stage-2 ExpressionDecoder, and atomically appends
each result to results.jsonl so any coding agent can pause/resume seamlessly.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from cellscreen.assets import CellGemmaAssetManager, ControlCellData
from cellscreen.constants import (
    DEFAULT_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT_S,
    GEMMA4_EOS_TOKEN_ID,
    GEMMA4_TURN_END,
    GEMMA4_TURN_END_TOKEN_ID,
)
from cellscreen.decoder import ExpressionDecoder
from cellscreen.prompts import (
    build_cellgemma_prompt,
    format_perturbation_text,
    wrap_gemma4_turn,
)
from cellscreen.schemas import PerturbationSpec, RunManifest, RunStatusSummary, ScreenResultRecord
from cellscreen.store import RunStore

ProgressCallback = Callable[[ScreenResultRecord, int, int], None]


class AsyncScreenFanner:
    """Stateless async fan-out runner backed by RunStore + local MLX server + ExpressionDecoder."""

    def __init__(
        self,
        store: RunStore,
        *,
        assets: CellGemmaAssetManager | None = None,
        decoder: ExpressionDecoder | None = None,
        control_cells: dict[int, ControlCellData] | None = None,
        kg_sentences: dict[str, str] | None = None,
        server_url: str | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.store = store
        self._assets = assets
        self._decoder = decoder
        self._control_cells: dict[int, ControlCellData] = dict(control_cells or {})
        self._kg_sentences = kg_sentences
        self.server_url_override = server_url
        self.concurrency = max(1, int(concurrency))
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self._external_client = http_client

    def _get_assets(self, manifest: RunManifest) -> CellGemmaAssetManager:
        if self._assets is None:
            self._assets = CellGemmaAssetManager(model_id=manifest.model_id)
        return self._assets

    def _get_decoder(self, manifest: RunManifest) -> ExpressionDecoder:
        if self._decoder is None:
            assets = self._get_assets(manifest)
            cfg, weights_path, _ = assets.load_decoder_artifacts(manifest.dataset)
            self._decoder = ExpressionDecoder.from_safetensors(cfg, weights_path)
        return self._decoder

    def _get_control_cell(self, manifest: RunManifest, cell_idx: int) -> ControlCellData:
        if cell_idx not in self._control_cells:
            assets = self._get_assets(manifest)
            self._control_cells[cell_idx] = assets.load_control_cell(manifest.dataset, cell_idx)
        return self._control_cells[cell_idx]

    def _needs_kg(self, specs: list[PerturbationSpec]) -> bool:
        for spec in specs:
            for comp in spec.as_components():
                if comp.modality in ("crispr", "cytokine") and not comp.kg_sentence:
                    return True
        return False

    def _get_kg_sentences(
        self, manifest: RunManifest, specs: list[PerturbationSpec]
    ) -> dict[str, str] | None:
        if self._kg_sentences is not None:
            return self._kg_sentences
        if self._needs_kg(specs):
            self._kg_sentences = self._get_assets(manifest).load_kg_sentences()
        return self._kg_sentences

    async def _request_completion(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        manifest: RunManifest,
        wrapped_prompt: str,
    ) -> dict:
        payload = {
            "model": manifest.model_id,
            "prompt": wrapped_prompt,
            "max_tokens": manifest.generation.max_new_tokens,
            "temperature": manifest.generation.temperature,
            "top_p": manifest.generation.top_p,
            "top_k": manifest.generation.top_k,
            "stop": [GEMMA4_TURN_END],
            "stop_token_ids": [GEMMA4_EOS_TOKEN_ID, GEMMA4_TURN_END_TOKEN_ID],
            "add_special_tokens": False,
        }
        if manifest.generation.seed is not None:
            payload["seed"] = manifest.generation.seed

        endpoint = f"{base_url.rstrip('/')}/v1/completions"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(endpoint, json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
                else:
                    raise

        assert last_exc is not None
        raise last_exc

    async def run(
        self,
        *,
        retry_errors: bool = False,
        limit: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> RunStatusSummary:
        """Execute all pending perturbations in the run directory and return final disk status."""
        with self.store.acquire_lock():
            manifest = self.store.load_manifest()
            pending = self.store.pending_perturbations(retry_errors=retry_errors)
            if limit is not None and limit >= 0:
                pending = pending[:limit]

            if not pending:
                return self.store.status()

            base_url = self.server_url_override or manifest.server_url
            decoder = self._get_decoder(manifest)
            kg_sentences = self._get_kg_sentences(manifest, pending)

            # Preload unique control cells used by pending items
            needed_cells = {
                spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
                for spec in pending
            }
            for cidx in needed_cells:
                self._get_control_cell(manifest, cidx)

            sem = asyncio.Semaphore(self.concurrency)
            write_lock = asyncio.Lock()
            total_batch = len(pending)
            done_count = 0

            async def _process_one(
                client: httpx.AsyncClient, spec: PerturbationSpec
            ) -> ScreenResultRecord:
                nonlocal done_count
                cidx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
                cell = self._control_cells[cidx]
                t0 = time.perf_counter()

                async with sem:
                    try:
                        sort_mode = manifest.effective_prompt_sort_mode()
                        parse_mode = manifest.effective_parse_mode()
                        collision_policy = manifest.effective_collision_policy()
                        direction_mode = manifest.effective_crispr_direction_mode()
                        pert_text = format_perturbation_text(
                            spec,
                            kg_sentences=kg_sentences,
                            dataset=manifest.dataset,
                            direction_mode=direction_mode,
                        )
                        inner_prompt = build_cellgemma_prompt(
                            pert_text,
                            cell.genes,
                            cell.ctrl_expr,
                            cell.baseline,
                            sort_mode=sort_mode,
                        )
                        wrapped = wrap_gemma4_turn(inner_prompt)
                        data = await self._request_completion(client, base_url, manifest, wrapped)

                        raw_text = data["choices"][0]["text"]
                        usage = data.get("usage", {})
                        prompt_tokens = int(usage.get("prompt_tokens", 0))
                        completion_tokens = int(usage.get("completion_tokens", 0))

                        recon = decoder.reconstruct(
                            raw_text,
                            cell.genes,
                            cell.ctrl_expr,
                            cell.baseline,
                            parse_mode=parse_mode,
                            collision_policy=collision_policy,
                        )
                        vector_rel, vector_sha = self.store.save_vectors_with_digest(
                            spec.item_id,
                            cell.genes,
                            cell.ctrl_expr,
                            cell.baseline,
                            recon.predicted_expr,
                            recon.predicted_lfc,
                        )
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        record = ScreenResultRecord(
                            item_id=spec.item_id,
                            label=spec.label,
                            modality=spec.modality,
                            dataset=manifest.dataset,
                            cell_idx=cidx,
                            status="ok",
                            latency_ms=round(elapsed_ms, 2),
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            perturbation_text=pert_text,
                            raw_text=raw_text,
                            up_genes=recon.up_genes,
                            down_genes=recon.down_genes,
                            top_up=recon.top_up,
                            top_down=recon.top_down,
                            n_up=len(recon.up_genes),
                            n_down=len(recon.down_genes),
                            max_abs_lfc=round(recon.max_abs_lfc, 5),
                            mean_abs_lfc=round(recon.mean_abs_lfc, 5),
                            l2_lfc=round(recon.l2_lfc, 5),
                            max_abs_model_increment=round(recon.max_abs_model_increment, 5),
                            l2_model_increment=round(recon.l2_model_increment, 5),
                            vector_file=vector_rel,
                            vector_sha256=vector_sha,
                            provenance_status="recorded",
                            cell_line=cell.cell_line,
                            cell_line_id=cell.cell_line_id,
                            expression_scale=cell.expression_scale,
                            parse_diagnostics=recon.parse_diagnostics,
                            metadata=spec.metadata,
                        )
                    except Exception as exc:  # noqa: BLE001
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        record = ScreenResultRecord(
                            item_id=spec.item_id,
                            label=spec.label,
                            modality=spec.modality,
                            dataset=manifest.dataset,
                            cell_idx=cidx,
                            status="error",
                            latency_ms=round(elapsed_ms, 2),
                            error=f"{type(exc).__name__}: {exc}",
                            metadata=spec.metadata,
                        )

                async with write_lock:
                    self.store.append_result(record)
                    done_count += 1
                    if on_progress is not None:
                        on_progress(record, done_count, total_batch)
                return record

            if self._external_client is not None:
                await asyncio.gather(*(_process_one(self._external_client, s) for s in pending))
            else:
                async with httpx.AsyncClient() as client:
                    await asyncio.gather(*(_process_one(client, s) for s in pending))

            return self.store.status()


def run_fanner_sync(
    run_dir: str | Path,
    *,
    server_url: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    retry_errors: bool = False,
    limit: int | None = None,
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    max_retries: int = 2,
    on_progress: ProgressCallback | None = None,
) -> RunStatusSummary:
    """Synchronous wrapper used by both `cellscreen run` and `cellscreen-fan`."""
    store = RunStore(run_dir)
    fanner = AsyncScreenFanner(
        store,
        server_url=server_url,
        concurrency=concurrency,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )
    return asyncio.run(
        fanner.run(
            retry_errors=retry_errors,
            limit=limit,
            on_progress=on_progress,
        )
    )


def main() -> None:
    """Standalone console entrypoint (`cellscreen-fan`)."""
    import argparse

    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    parser = argparse.ArgumentParser(
        description="Stateless async fanner for a CellScreen run directory"
    )
    parser.add_argument("run_dir", help="Path to CellScreen run directory containing manifest.json")
    parser.add_argument("--server-url", default=None, help="Override server URL from manifest.json")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    args = parser.parse_args()

    console = Console()
    store = RunStore(args.run_dir)
    pre_status = store.status()
    pending_n = len(store.pending_perturbations(retry_errors=args.retry_errors))
    if args.limit is not None:
        pending_n = min(pending_n, args.limit)

    if pending_n == 0:
        console.print(
            f"[green]Run '{pre_status.run_id}' already up to date[/green] "
            f"({pre_status.completed}/{pre_status.total} completed, {pre_status.failed} failed)."
        )
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Screening {pre_status.run_id}", total=pending_n)

        def _on_prog(rec: ScreenResultRecord, done: int, total: int) -> None:
            icon = "[green]OK[/green]" if rec.status == "ok" else "[red]ERR[/red]"
            progress.update(
                task_id,
                completed=done,
                description=f"{icon} {rec.label[:34]} (+{rec.n_up}/-{rec.n_down})",
            )

        summary = run_fanner_sync(
            args.run_dir,
            server_url=args.server_url,
            concurrency=args.concurrency,
            retry_errors=args.retry_errors,
            limit=args.limit,
            timeout_s=args.timeout,
            on_progress=_on_prog,
        )

    console.print(
        f"[bold]Done:[/bold] {summary.completed}/{summary.total} ok, "
        f"{summary.failed} failed, {summary.pending} pending."
    )

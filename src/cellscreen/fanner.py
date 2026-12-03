"""Stateless async perturbation fanner for CellScreen.

Reads pending perturbations from a run directory's manifest.json + results.jsonl,
fans out concurrent requests to the local CellScreen MLX server (or vLLM), reconstructs
continuous post-perturbation expression & LFC via Stage-2 ExpressionDecoder, publishes
immutable per-publication vector archives on v1.1+ runs, and atomically appends each
result (with separated client/attempt/server/decode telemetry and full provenance digests)
to results.jsonl so any coding agent can pause/resume seamlessly.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from cellscreen.schemas import (
    GenerationConfig,
    PerturbationSpec,
    RunManifest,
    RunStatusSummary,
    ScreenResultRecord,
    compute_condition_digest,
    compute_config_fingerprint,
    compute_execution_fingerprint,
)
from cellscreen.store import RunStore, compute_gene_order_sha256, validate_control_pins

ProgressCallback = Callable[[ScreenResultRecord, int, int], None]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _opt_float(mapping: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(mapping, dict) or mapping.get(key) is None:
        return None
    try:
        return float(mapping[key])
    except (TypeError, ValueError):
        return None


class AsyncScreenFanner:
    """Stateless async fan-out runner backed by RunStore + MLX/vLLM server + ExpressionDecoder."""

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
        send_top_k: bool | None = None,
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
        self.send_top_k_override = send_top_k
        self._external_client = http_client
        self._decoder_digests_cache: dict[str, dict[str, str | None]] = {}

    def _get_assets(self, manifest: RunManifest) -> CellGemmaAssetManager:
        if self._assets is None:
            self._assets = CellGemmaAssetManager(
                model_id=manifest.effective_asset_repo_id(),
                revision=manifest.asset_revision,
            )
        return self._assets

    def _get_decoder(self, manifest: RunManifest) -> ExpressionDecoder:
        if self._decoder is None:
            assets = self._get_assets(manifest)
            cfg, weights_path, _ = assets.load_decoder_artifacts(manifest.dataset)
            self._decoder = ExpressionDecoder.from_safetensors(cfg, weights_path)
        return self._decoder

    def _get_decoder_digests(self, manifest: RunManifest) -> dict[str, str | None]:
        ds = manifest.dataset
        if ds in self._decoder_digests_cache:
            return self._decoder_digests_cache[ds]
        digests: dict[str, str | None] = {
            "decoder_sha256": None,
            "mean_delta_sha256": None,
            "tokenizer_sha256": None,
            "asset_revision": manifest.asset_revision,
        }
        # Only query asset manager when assets were provided or decoder was loaded from disk
        if self._assets is not None or self._decoder is None:
            digests = self._get_assets(manifest).load_decoder_digests(
                ds,
                tokenizer_model_id=manifest.model_id,
            )
        self._decoder_digests_cache[ds] = digests
        return digests

    def _get_control_cell(self, manifest: RunManifest, cell_idx: int) -> ControlCellData:
        if manifest.controls_pack_file:
            # Always resolve against the pinned portable controls pack (stat-cached in RunStore)
            # and enforce qualification on EVERY execution path (never let injected/cached cells bypass!)
            pack_cells = self.store.load_controls_pack_cells(manifest)
            if pack_cells is None or cell_idx not in pack_cells:
                raise KeyError(
                    f"cell_idx={cell_idx} not found in portable controls pack '{manifest.controls_pack_file}'."
                )
            cell = pack_cells[cell_idx]
            if (
                cell.qualification_status != "scale_validated"
                and not manifest.allow_unvalidated_reference
            ):
                raise RuntimeError(
                    f"Controls pack '{manifest.controls_pack_file}' has qualification_status="
                    f"'{cell.qualification_status}' (not 'scale_validated'). "
                    "Pass --allow-unvalidated-reference (or set allow_unvalidated_reference=True) for exploratory runs."
                )
            return cell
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

    def _build_completion_payload(
        self,
        manifest: RunManifest,
        effective_gen: GenerationConfig,
        wrapped_prompt: str,
    ) -> dict[str, Any]:
        include_top_k = (
            self.send_top_k_override
            if self.send_top_k_override is not None
            else manifest.send_top_k
        )
        payload: dict[str, Any] = {
            "model": manifest.model_id,
            "prompt": wrapped_prompt,
            "max_tokens": effective_gen.max_new_tokens,
            "temperature": effective_gen.temperature,
            "top_p": effective_gen.top_p,
            "stop": [GEMMA4_TURN_END],
            "stop_token_ids": [GEMMA4_EOS_TOKEN_ID, GEMMA4_TURN_END_TOKEN_ID],
            "add_special_tokens": False,
        }
        if include_top_k and effective_gen.top_k is not None:
            payload["top_k"] = effective_gen.top_k
        if effective_gen.seed is not None:
            payload["seed"] = effective_gen.seed
        return payload

    async def _request_completion(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        manifest: RunManifest,
        wrapped_prompt: str,
        *,
        effective_gen: GenerationConfig | None = None,
        attempt_latencies_out: list[float] | None = None,
    ) -> tuple[dict[str, Any], list[float]]:
        gen = effective_gen if effective_gen is not None else manifest.generation
        payload = self._build_completion_payload(manifest, gen, wrapped_prompt)

        endpoint = f"{base_url.rstrip('/')}/v1/completions"
        last_exc: Exception | None = None
        attempt_latencies_ms = attempt_latencies_out if attempt_latencies_out is not None else []

        for attempt in range(self.max_retries + 1):
            t_attempt = time.perf_counter()
            try:
                resp = await client.post(endpoint, json=payload, timeout=self.timeout_s)
                attempt_latencies_ms.append(round((time.perf_counter() - t_attempt) * 1000.0, 2))
                resp.raise_for_status()
                return resp.json(), attempt_latencies_ms
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                if len(attempt_latencies_ms) <= attempt:
                    attempt_latencies_ms.append(
                        round((time.perf_counter() - t_attempt) * 1000.0, 2)
                    )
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
        allow_mixed_provenance: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> RunStatusSummary:
        """Execute all pending perturbations in the run directory and return final disk status."""
        with self.store.acquire_lock():
            manifest = self.store.load_manifest()
            if self.send_top_k_override is not None and manifest.send_top_k != self.send_top_k_override:
                manifest = manifest.model_copy(update={"send_top_k": self.send_top_k_override})

            base_url = self.server_url_override or manifest.server_url
            decoder = self._get_decoder(manifest)
            decoder_digests = self._get_decoder_digests(manifest)

            # Preload unique control cells used by all manifest items to compute exact fingerprints
            needed_cells = {
                spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
                for spec in manifest.perturbations
            }
            resolved_cells = {cidx: self._get_control_cell(manifest, cidx) for cidx in needed_cells}

            expected_fps: dict[str, str] = {}
            expected_ctrl_map: dict[str, str] = {}
            control_digests: dict[int, str] = {
                cidx: cell.compute_digest() for cidx, cell in resolved_cells.items()
            }
            manifest_cell_pin = (
                None if manifest.controls_pack_file else manifest.control_pack_sha256
            )
            for spec in manifest.perturbations:
                cidx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
                actual_ctrl = control_digests[cidx]
                validate_control_pins(
                    spec.item_id,
                    spec_control_digest=spec.control_digest,
                    manifest_control_pack_sha256=manifest_cell_pin,
                    actual_control_digest=actual_ctrl,
                )
                expected_ctrl_map[spec.item_id] = actual_ctrl
                expected_fps[spec.item_id] = compute_execution_fingerprint(
                    manifest,
                    spec,
                    decoder_sha256=decoder_digests.get("decoder_sha256"),
                    mean_delta_sha256=decoder_digests.get("mean_delta_sha256"),
                    control_sha256=actual_ctrl,
                    tokenizer_sha256=decoder_digests.get("tokenizer_sha256"),
                    asset_revision=decoder_digests.get("asset_revision"),
                )
            self._last_expected_fingerprints = dict(expected_fps)
            self._last_expected_control_digests = dict(expected_ctrl_map)

            eff_fps_arg = expected_fps if manifest.schema_version != "1.0" else None
            eff_ctrl_arg = expected_ctrl_map if manifest.schema_version != "1.0" else None

            raw_history = self.store.load_results_raw()

            pending = self.store.pending_perturbations(
                retry_errors=retry_errors,
                expected_fingerprints=eff_fps_arg,
                expected_control_digests=eff_ctrl_arg,
                allow_mixed_provenance=allow_mixed_provenance,
            )
            if limit is not None and limit >= 0:
                pending = pending[:limit]

            if not pending:
                self.store.write_telemetry_sidecar(
                    expected_fingerprints=eff_fps_arg,
                    expected_control_digests=eff_ctrl_arg,
                    allow_mixed_provenance=allow_mixed_provenance,
                )
                return self.store.status(
                    expected_fingerprints=eff_fps_arg,
                    expected_control_digests=eff_ctrl_arg,
                    allow_mixed_provenance=allow_mixed_provenance,
                )

            kg_sentences = self._get_kg_sentences(manifest, pending)

            sem = asyncio.Semaphore(self.concurrency)
            write_lock = asyncio.Lock()
            total_batch = len(pending)
            done_count = 0

            def _find_reconstructable_history(
                item_id: str,
                exec_fp: str,
                cond_sha: str,
                ctrl_sha: str,
            ) -> ScreenResultRecord | None:
                """Search full exact-fingerprint history (newest first) for a digest-verified completion."""
                for rec in reversed(raw_history):
                    if rec.item_id != item_id:
                        continue
                    if manifest.schema_version != "1.0":
                        if (
                            rec.execution_fingerprint != exec_fp
                            or rec.condition_sha256 != cond_sha
                            or rec.control_sha256 != ctrl_sha
                        ):
                            continue
                        # v1.1+ strictly requires a non-null verified raw_completion_sha256 digest
                        if (
                            rec.raw_completion_sha256 is not None
                            and _sha256_text(rec.raw_text) == rec.raw_completion_sha256
                        ):
                            return rec
                    else:
                        if rec.status != "ok":
                            continue
                        # Never reuse a legacy row carrying a known DIFFERENT execution_fingerprint
                        if (
                            rec.execution_fingerprint is not None
                            and rec.execution_fingerprint != exec_fp
                        ):
                            continue
                        if rec.raw_completion_sha256 is not None:
                            if _sha256_text(rec.raw_text) == rec.raw_completion_sha256:
                                return rec
                        elif bool(rec.raw_text) or (rec.n_up == 0 and rec.n_down == 0):
                            return rec
                return None

            async def _process_one(
                client: httpx.AsyncClient, spec: PerturbationSpec
            ) -> ScreenResultRecord:
                nonlocal done_count
                cidx = spec.cell_idx if spec.cell_idx is not None else manifest.cell_idx
                cell = resolved_cells[cidx]
                eff_gen = manifest.effective_generation_for(spec)
                eff_top_k = eff_gen.top_k if manifest.send_top_k else None
                exec_fp = expected_fps[spec.item_id]
                cfg_fp = compute_config_fingerprint(manifest, spec)
                cond_sha = compute_condition_digest(manifest, spec)
                sort_mode = manifest.effective_prompt_sort_mode()
                parse_mode = manifest.effective_parse_mode()
                collision_policy = manifest.effective_collision_policy()
                direction_mode = manifest.effective_crispr_direction_mode()
                gene_order_sha = compute_gene_order_sha256(cell.genes)
                t_enqueued = time.perf_counter()
                attempt_latencies_ms: list[float] = []
                sem_wait_ms: float | None = None

                # Prefer offline Stage-2 reconstruction whenever full exact-fingerprint history
                # retains a digest-verified raw completion (even if masked by mixed/error rows).
                prior_rec = _find_reconstructable_history(
                    spec.item_id, exec_fp, cond_sha, control_digests[cidx]
                )
                if prior_rec is not None:
                    try:
                        t_decode = time.perf_counter()
                        rec_parse_mode = prior_rec.parse_mode or parse_mode
                        rec_collision_policy = prior_rec.collision_policy or collision_policy
                        recon = decoder.reconstruct(
                            prior_rec.raw_text,
                            cell.genes,
                            cell.ctrl_expr,
                            cell.baseline,
                            parse_mode=rec_parse_mode,  # type: ignore[arg-type]
                            collision_policy=rec_collision_policy,  # type: ignore[arg-type]
                        )
                        async with write_lock:
                            if manifest.schema_version != "1.0":
                                imm_rel = self.store.allocate_immutable_vector_path(
                                    spec.item_id, exec_fp
                                )
                                vector_rel, vector_sha = self.store.save_vectors_with_digest(
                                    spec.item_id,
                                    cell.genes,
                                    cell.ctrl_expr,
                                    cell.baseline,
                                    recon.predicted_expr,
                                    recon.predicted_lfc,
                                    rel_path=imm_rel,
                                    allow_overwrite=False,
                                )
                            else:
                                vector_rel, vector_sha = self.store.save_vectors_with_digest(
                                    spec.item_id,
                                    cell.genes,
                                    cell.ctrl_expr,
                                    cell.baseline,
                                    recon.predicted_expr,
                                    recon.predicted_lfc,
                                    allow_overwrite=True,
                                )
                            decode_and_write_ms = round((time.perf_counter() - t_decode) * 1000.0, 2)
                            elapsed_ms = (time.perf_counter() - t_enqueued) * 1000.0
                            recovered = prior_rec.model_copy(
                                update={
                                    "status": "ok",
                                    "latency_ms": round(elapsed_ms, 2),
                                    "effective_seed": prior_rec.effective_seed
                                    if prior_rec.effective_seed is not None
                                    else eff_gen.seed,
                                    "effective_max_tokens": prior_rec.effective_max_tokens
                                    if prior_rec.effective_max_tokens is not None
                                    else eff_gen.max_new_tokens,
                                    "effective_temperature": prior_rec.effective_temperature
                                    if prior_rec.effective_temperature is not None
                                    else eff_gen.temperature,
                                    "effective_top_p": prior_rec.effective_top_p
                                    if prior_rec.effective_top_p is not None
                                    else eff_gen.top_p,
                                    "effective_top_k": prior_rec.effective_top_k
                                    if prior_rec.effective_top_k is not None
                                    else eff_top_k,
                                    "parse_mode": rec_parse_mode,
                                    "collision_policy": rec_collision_policy,
                                    "condition_sha256": cond_sha,
                                    "execution_fingerprint": (
                                        exec_fp
                                        if manifest.schema_version != "1.0"
                                        else prior_rec.execution_fingerprint
                                    ),
                                    "config_fingerprint": cfg_fp,
                                    "control_sha256": control_digests[cidx],
                                    "gene_order_sha256": gene_order_sha,
                                    "raw_completion_sha256": _sha256_text(prior_rec.raw_text),
                                    "decoder_sha256": decoder_digests.get("decoder_sha256"),
                                    "mean_delta_sha256": decoder_digests.get("mean_delta_sha256"),
                                    "tokenizer_sha256": decoder_digests.get("tokenizer_sha256"),
                                    "asset_revision": decoder_digests.get("asset_revision"),
                                    "client_semaphore_wait_ms": 0.0,
                                    "http_attempt_latencies_ms": [],
                                    "http_attempts": 0,
                                    "decode_and_write_ms": decode_and_write_ms,
                                    "up_genes": recon.up_genes,
                                    "down_genes": recon.down_genes,
                                    "top_up": recon.top_up,
                                    "top_down": recon.top_down,
                                    "n_up": len(recon.up_genes),
                                    "n_down": len(recon.down_genes),
                                    "max_abs_lfc": round(recon.max_abs_lfc, 5),
                                    "mean_abs_lfc": round(recon.mean_abs_lfc, 5),
                                    "l2_lfc": round(recon.l2_lfc, 5),
                                    "max_abs_model_increment": round(recon.max_abs_model_increment, 5),
                                    "l2_model_increment": round(recon.l2_model_increment, 5),
                                    "vector_file": vector_rel,
                                    "vector_sha256": vector_sha,
                                    "provenance_status": "reconstructed",
                                    "cell_line": cell.cell_line,
                                    "cell_line_id": cell.cell_line_id,
                                    "expression_scale": cell.expression_scale,
                                    "parse_diagnostics": recon.parse_diagnostics,
                                    "error": None,
                                }
                            )
                            self.store.append_result(recovered)
                            done_count += 1
                            if on_progress is not None:
                                on_progress(recovered, done_count, total_batch)
                        return recovered
                    except Exception:  # noqa: BLE001, S110
                        # Fall back to normal LLM inference if offline reconstruction fails
                        pass

                async with sem:
                    sem_wait_ms = round((time.perf_counter() - t_enqueued) * 1000.0, 2)
                    try:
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
                        data, _ = await self._request_completion(
                            client,
                            base_url,
                            manifest,
                            wrapped,
                            effective_gen=eff_gen,
                            attempt_latencies_out=attempt_latencies_ms,
                        )

                        choice0 = data["choices"][0]
                        raw_text = str(choice0.get("text", ""))
                        finish_reason = (
                            str(choice0["finish_reason"])
                            if choice0.get("finish_reason") is not None
                            else None
                        )
                        server_model = (
                            str(data["model"]) if data.get("model") is not None else None
                        )
                        usage = data.get("usage")
                        if isinstance(usage, dict) and usage.get("prompt_tokens") is not None:
                            prompt_tokens: int | None = int(usage["prompt_tokens"])
                        else:
                            prompt_tokens = None
                        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                            completion_tokens: int | None = int(usage["completion_tokens"])
                            at_token_cap: bool | None = completion_tokens >= eff_gen.max_new_tokens
                        else:
                            completion_tokens = None
                            # Never report at_token_cap=False when usage is missing (especially if finish_reason=='length')
                            at_token_cap = None

                        cs_metrics = data.get("cellscreen_metrics")
                        t_decode = time.perf_counter()
                        recon = decoder.reconstruct(
                            raw_text,
                            cell.genes,
                            cell.ctrl_expr,
                            cell.baseline,
                            parse_mode=parse_mode,
                            collision_policy=collision_policy,
                        )
                        # v1.1+ publishes to immutable per-execution paths (never overwriting prior NPZs)
                        async with write_lock:
                            if manifest.schema_version != "1.0":
                                imm_rel = self.store.allocate_immutable_vector_path(
                                    spec.item_id, exec_fp
                                )
                                vector_rel, vector_sha = self.store.save_vectors_with_digest(
                                    spec.item_id,
                                    cell.genes,
                                    cell.ctrl_expr,
                                    cell.baseline,
                                    recon.predicted_expr,
                                    recon.predicted_lfc,
                                    rel_path=imm_rel,
                                    allow_overwrite=False,
                                )
                            else:
                                vector_rel, vector_sha = self.store.save_vectors_with_digest(
                                    spec.item_id,
                                    cell.genes,
                                    cell.ctrl_expr,
                                    cell.baseline,
                                    recon.predicted_expr,
                                    recon.predicted_lfc,
                                    allow_overwrite=True,
                                )
                        decode_and_write_ms = round((time.perf_counter() - t_decode) * 1000.0, 2)
                        elapsed_ms = (time.perf_counter() - t_enqueued) * 1000.0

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
                            finish_reason=finish_reason,
                            at_token_cap=at_token_cap,
                            server_model=server_model,
                            server_backend=(
                                str(cs_metrics["backend"])
                                if isinstance(cs_metrics, dict) and cs_metrics.get("backend") is not None
                                else None
                            ),
                            checkpoint_sha256=(
                                str(cs_metrics["checkpoint_sha256"])
                                if isinstance(cs_metrics, dict) and cs_metrics.get("checkpoint_sha256") is not None
                                else None
                            ),
                            effective_seed=eff_gen.seed,
                            effective_max_tokens=eff_gen.max_new_tokens,
                            effective_temperature=eff_gen.temperature,
                            effective_top_p=eff_gen.top_p,
                            effective_top_k=eff_top_k,
                            parse_mode=parse_mode,
                            collision_policy=collision_policy,
                            condition_sha256=cond_sha,
                            execution_fingerprint=exec_fp,
                            config_fingerprint=cfg_fp,
                            prompt_sha256=_sha256_text(wrapped),
                            control_sha256=control_digests[cidx],
                            gene_order_sha256=gene_order_sha,
                            raw_completion_sha256=_sha256_text(raw_text),
                            decoder_sha256=decoder_digests.get("decoder_sha256"),
                            mean_delta_sha256=decoder_digests.get("mean_delta_sha256"),
                            tokenizer_sha256=decoder_digests.get("tokenizer_sha256"),
                            asset_revision=decoder_digests.get("asset_revision"),
                            server_latency_ms=_opt_float(cs_metrics, "latency_ms"),
                            server_lock_wait_ms=_opt_float(cs_metrics, "lock_wait_ms"),
                            server_service_ms=_opt_float(cs_metrics, "service_ms"),
                            server_prompt_tps=_opt_float(cs_metrics, "prompt_tps"),
                            server_generation_tps=_opt_float(cs_metrics, "generation_tps"),
                            server_peak_memory_gb=_opt_float(cs_metrics, "peak_memory_gb"),
                            client_semaphore_wait_ms=sem_wait_ms,
                            http_attempt_latencies_ms=list(attempt_latencies_ms),
                            http_attempts=len(attempt_latencies_ms),
                            decode_and_write_ms=decode_and_write_ms,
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
                        elapsed_ms = (time.perf_counter() - t_enqueued) * 1000.0
                        record = ScreenResultRecord(
                            item_id=spec.item_id,
                            label=spec.label,
                            modality=spec.modality,
                            dataset=manifest.dataset,
                            cell_idx=cidx,
                            status="error",
                            latency_ms=round(elapsed_ms, 2),
                            prompt_tokens=None,
                            completion_tokens=None,
                            effective_seed=eff_gen.seed,
                            effective_max_tokens=eff_gen.max_new_tokens,
                            effective_temperature=eff_gen.temperature,
                            effective_top_p=eff_gen.top_p,
                            effective_top_k=eff_top_k,
                            parse_mode=parse_mode,
                            collision_policy=collision_policy,
                            condition_sha256=cond_sha,
                            execution_fingerprint=exec_fp,
                            config_fingerprint=cfg_fp,
                            control_sha256=control_digests[cidx],
                            gene_order_sha256=gene_order_sha,
                            decoder_sha256=decoder_digests.get("decoder_sha256"),
                            mean_delta_sha256=decoder_digests.get("mean_delta_sha256"),
                            tokenizer_sha256=decoder_digests.get("tokenizer_sha256"),
                            asset_revision=decoder_digests.get("asset_revision"),
                            client_semaphore_wait_ms=sem_wait_ms,
                            http_attempt_latencies_ms=list(attempt_latencies_ms),
                            http_attempts=len(attempt_latencies_ms),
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

            self.store.write_telemetry_sidecar(
                expected_fingerprints=eff_fps_arg,
                expected_control_digests=eff_ctrl_arg,
                allow_mixed_provenance=allow_mixed_provenance,
            )
            return self.store.status(
                expected_fingerprints=eff_fps_arg,
                expected_control_digests=eff_ctrl_arg,
                allow_mixed_provenance=allow_mixed_provenance,
            )


def run_fanner_sync(
    run_dir: str | Path,
    *,
    server_url: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    retry_errors: bool = False,
    limit: int | None = None,
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    max_retries: int = 2,
    allow_mixed_provenance: bool = False,
    send_top_k: bool | None = None,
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
        send_top_k=send_top_k,
    )
    return asyncio.run(
        fanner.run(
            retry_errors=retry_errors,
            limit=limit,
            allow_mixed_provenance=allow_mixed_provenance,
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
    parser.add_argument("--allow-mixed-provenance", action="store_true")
    parser.add_argument("--no-top-k", action="store_true", help="Omit top_k for strict OpenAI proxies")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    args = parser.parse_args()

    console = Console()
    store = RunStore(args.run_dir)
    pre_status = store.status(allow_mixed_provenance=args.allow_mixed_provenance)
    total_est = max(1, len(store.load_manifest().perturbations))
    if args.limit is not None:
        total_est = min(total_est, args.limit)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Screening {pre_status.run_id}", total=total_est)

        def _on_prog(rec: ScreenResultRecord, done: int, total: int) -> None:
            icon = "[green]OK[/green]" if rec.status == "ok" else "[red]ERR[/red]"
            progress.update(
                task_id,
                total=total,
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
            allow_mixed_provenance=args.allow_mixed_provenance,
            send_top_k=False if args.no_top_k else None,
            on_progress=_on_prog,
        )

    console.print(
        f"[bold]Done:[/bold] {summary.completed}/{summary.total} ok, "
        f"{summary.failed} failed, {summary.pending} pending."
    )

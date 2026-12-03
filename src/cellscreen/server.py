"""Thin, stateless Apple MLX inference server for CellGemma E4B.

Exposes OpenAI-compatible /v1/completions + /v1/models alongside /health and /metrics.
Zero session state is held in memory: any coding agent or fanner process can connect,
disconnect, restart the server, and resume screening runs from disk cleanly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from cellscreen import __version__
from cellscreen.constants import (
    DEFAULT_HF_MODEL_ID,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    DEFAULT_TEMPERATURE,
    GEMMA4_TURN_END,
)


class CompletionRequest(BaseModel):
    """OpenAI-compatible text completion request tailored for CellGemma."""

    model: str = DEFAULT_HF_MODEL_ID
    prompt: str
    max_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=1, le=16384)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    stop: list[str] | str | None = None
    stop_token_ids: list[int] | None = None
    seed: int | None = None
    # CellGemma prompts are pre-wrapped with <bos><|turn>user... so default False avoids duplicate <bos>.
    add_special_tokens: bool = False


@dataclass
class EngineGeneration:
    """Normalized generation result returned by an InferenceEngine."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory_gb: float = 0.0


class InferenceEngine(Protocol):
    """Protocol implemented by both the real MLX engine and the deterministic mock engine."""

    model_id: str
    backend: str

    def generate(self, req: CompletionRequest) -> EngineGeneration: ...


def compute_checkpoint_sha256(model_path: str) -> str | None:
    """Compute a deterministic 64-hex SHA-256 provenance digest for a local checkpoint directory.

    Streams full contents of config/index/tokenizer JSONs AND every ``.safetensors`` weight shard
    (in 4 MiB chunks) into the digest so any weight tensor value change—even preserving shape,
    header, and byte length—produces a distinct digest. Returns None if not a local dir.
    """
    root = Path(model_path).expanduser()
    if not root.is_dir():
        return None
    json_files = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.name in {
            "config.json",
            "model.safetensors.index.json",
            "tokenizer_config.json",
            "generation_config.json",
        }
    )
    st_files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix == ".safetensors")
    if not json_files and not st_files:
        return None
    manifest_entries: list[dict[str, Any]] = []
    for jf in json_files:
        manifest_entries.append(
            {
                "name": jf.name,
                "size": jf.stat().st_size,
                "sha256": hashlib.sha256(jf.read_bytes()).hexdigest(),
            }
        )
    chunk_size = 4 * 1024 * 1024
    for sf in st_files:
        sz = sf.stat().st_size
        fh_hash = hashlib.sha256()
        with sf.open("rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                fh_hash.update(buf)
        manifest_entries.append(
            {
                "name": sf.name,
                "size": sz,
                "sha256": fh_hash.hexdigest(),
            }
        )
    h = hashlib.sha256()
    h.update(json.dumps(manifest_entries, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


class MLXCellGemmaEngine:
    """Apple Silicon MLX inference backend for quantized CellGemma E4B."""

    backend = "mlx"

    def __init__(self, model_path: str, *, served_model_name: str | None = None) -> None:
        # MLX streams are thread-local: the model must be loaded and run on one thread, or
        # generation fails with "There is no Stream(gpu, N) in current thread". All MLX work
        # goes through this single-worker executor (the pattern mlx-lm's own server uses).
        self._mlx_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cellscreen-mlx")
        self.model_path = model_path
        self.model_id = served_model_name or model_path
        self.checkpoint_sha256 = compute_checkpoint_sha256(model_path)
        self._mlx_thread.submit(self._load, model_path).result()

    def _load(self, model_path: str) -> None:
        import mlx.core as mx
        from mlx_lm import load

        self._mx = mx
        self.model, self.tokenizer = load(model_path)

        # Resolve Gemma 4 end-of-turn token id (<turn|>) so generation stops right after DEG list
        self._stop_token_ids: set[int] = set()
        raw_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        eot_id = raw_tok.convert_tokens_to_ids(GEMMA4_TURN_END)
        if isinstance(eot_id, int) and eot_id >= 0:
            self._stop_token_ids.add(eot_id)
        if hasattr(self.tokenizer, "eos_token_ids"):
            self._stop_token_ids.update(self.tokenizer.eos_token_ids)
        elif getattr(raw_tok, "eos_token_id", None) is not None:
            self._stop_token_ids.add(int(raw_tok.eos_token_id))

    def generate(self, req: CompletionRequest) -> EngineGeneration:
        return self._mlx_thread.submit(self._generate, req).result()

    def _generate(self, req: CompletionRequest) -> EngineGeneration:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if req.seed is not None:
            self._mx.random.seed(req.seed)

        raw_tok = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        prompt_ids: list[int] = raw_tok.encode(
            req.prompt,
            add_special_tokens=req.add_special_tokens,
        )

        stop_strings = self._normalize_stop_strings(req.stop)
        effective_stop_ids = set(self._stop_token_ids)
        if req.stop_token_ids:
            effective_stop_ids.update(int(tid) for tid in req.stop_token_ids)
        sampler = make_sampler(
            temp=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k if req.top_k is not None else 0,
        )

        chunks: list[str] = []
        prompt_tokens = len(prompt_ids)
        completion_tokens = 0
        prompt_tps = 0.0
        generation_tps = 0.0
        peak_memory = 0.0
        finish_reason = "length"

        for resp in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt_ids,
            max_tokens=req.max_tokens,
            sampler=sampler,
        ):
            prompt_tokens = resp.prompt_tokens
            completion_tokens = resp.generation_tokens
            prompt_tps = resp.prompt_tps
            generation_tps = resp.generation_tps
            peak_memory = resp.peak_memory

            if resp.token in effective_stop_ids:
                finish_reason = "stop"
                break

            chunks.append(resp.text)
            if resp.finish_reason == "stop":
                finish_reason = "stop"
                break

            if stop_strings:
                joined = "".join(chunks)
                hit = next((s for s in stop_strings if s in joined), None)
                if hit is not None:
                    chunks = [joined.split(hit, 1)[0]]
                    finish_reason = "stop"
                    break

        text = "".join(chunks).strip()
        return EngineGeneration(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            prompt_tps=prompt_tps,
            generation_tps=generation_tps,
            peak_memory_gb=peak_memory,
        )

    @staticmethod
    def _normalize_stop_strings(stop: list[str] | str | None) -> list[str]:
        stops = [GEMMA4_TURN_END]
        if isinstance(stop, str):
            stops.append(stop)
        elif isinstance(stop, list):
            stops.extend(s for s in stop if s)
        return stops


class MockCellGemmaEngine:
    """Deterministic lightweight engine for offline smoke tests and CI without 16 GB weights."""

    backend = "mock"

    def __init__(self, model_id: str = "mock/cellgemma-e4b") -> None:
        self.model_id = model_id

    def generate(self, req: CompletionRequest) -> EngineGeneration:
        # Extract candidate genes from the prompt's Source: line so mock DEGs always match the dataset
        source_genes: list[str] = []
        for line in req.prompt.splitlines():
            if line.startswith("Source:"):
                source_genes = [g.strip().upper() for g in line[len("Source:") :].split() if g.strip()]
                break
        if len(source_genes) < 12:
            source_genes = [
                "CDKN1A", "GDF15", "HSPA1A", "DDIT3", "ATF3", "MYC",
                "TP53", "MKI67", "TOP2A", "CDK1", "CCNB1", "BIRC5",
                "FOS", "JUN", "EGR1", "STAT1", "ISG15", "IFIT1",
            ]

        seed_salt = f"\n__seed__:{req.seed}" if req.seed is not None else ""
        digest = hashlib.sha256((req.prompt + seed_salt).encode("utf-8")).digest()
        n = len(source_genes)
        used: set[str] = set()
        tokens: list[str] = []
        cap = min(18, n, max(1, req.max_tokens))
        for i in range(cap):
            idx = (digest[i % len(digest)] + i * 7) % n
            gene = source_genes[idx]
            if gene in used:
                continue
            used.add(gene)
            sign = "+" if (digest[(i + 5) % len(digest)] % 2 == 0) else "-"
            tokens.append(f"{sign}{gene}")

        text = " ".join(tokens)
        return EngineGeneration(
            text=text,
            prompt_tokens=max(1, len(req.prompt.split())),
            completion_tokens=len(tokens),
            finish_reason="length" if len(tokens) >= req.max_tokens else "stop",
            prompt_tps=1200.0,
            generation_tps=140.0,
            peak_memory_gb=0.1,
        )


class ServerTelemetry:
    """In-process stateless operational counters for /health and /metrics."""

    def __init__(self) -> None:
        self.started_at = time.monotonic()
        self.active_requests = 0
        self.requests_total = 0
        self.requests_ok = 0
        self.requests_err = 0
        self.prompt_tokens_total = 0
        self.completion_tokens_total = 0
        self.total_generation_seconds = 0.0
        self.peak_memory_gb = 0.0

    def snapshot(self, *, model_id: str, backend: str) -> dict[str, Any]:
        uptime = max(0.001, time.monotonic() - self.started_at)
        avg_tps = (
            self.completion_tokens_total / self.total_generation_seconds
            if self.total_generation_seconds > 0
            else 0.0
        )
        return {
            "model": model_id,
            "backend": backend,
            "uptime_s": round(uptime, 2),
            "active_requests": self.active_requests,
            "requests_total": self.requests_total,
            "requests_ok": self.requests_ok,
            "requests_err": self.requests_err,
            "prompt_tokens_total": self.prompt_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "avg_generation_tps": round(avg_tps, 2),
            "peak_memory_gb": round(self.peak_memory_gb, 3),
        }


def create_app(engine: InferenceEngine) -> FastAPI:
    """Build the stateless FastAPI application around any InferenceEngine."""
    app = FastAPI(
        title="CellScreen MLX Inference Server",
        version=__version__,
        description="Stateless local Apple MLX inference server for DeepMind CellGemma E4B.",
    )
    gpu_lock = asyncio.Lock()
    telemetry = ServerTelemetry()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        metal_available = False
        try:
            import mlx.core as mx

            metal_available = bool(mx.metal.is_available())
        except Exception:  # noqa: BLE001
            metal_available = False

        return {
            "status": "ok",
            "model": engine.model_id,
            "backend": engine.backend,
            "metal_available": metal_available,
            "active_requests": telemetry.active_requests,
            "uptime_s": round(time.monotonic() - telemetry.started_at, 2),
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return telemetry.snapshot(model_id=engine.model_id, backend=engine.backend)

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": engine.model_id,
            "object": "model",
            "owned_by": "google-deepmind",
            "backend": engine.backend,
        }
        max_len = getattr(engine, "max_model_len", None)
        if max_len is not None:
            entry["max_model_len"] = int(max_len)
        return {
            "object": "list",
            "data": [entry],
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> dict[str, Any]:
        telemetry.requests_total += 1
        telemetry.active_requests += 1
        t_req = time.perf_counter()
        try:
            # Serialize Metal GPU execution cleanly so concurrent HTTP clients never contend on Metal buffers;
            # measure gpu_lock queue wait separately from actual engine generation service time.
            async with gpu_lock:
                t_acquired = time.perf_counter()
                lock_wait_s = t_acquired - t_req
                gen = await asyncio.to_thread(engine.generate, req)
                service_s = time.perf_counter() - t_acquired
            elapsed = lock_wait_s + service_s
            telemetry.requests_ok += 1
            telemetry.prompt_tokens_total += gen.prompt_tokens
            telemetry.completion_tokens_total += gen.completion_tokens
            telemetry.total_generation_seconds += service_s
            telemetry.peak_memory_gb = max(telemetry.peak_memory_gb, gen.peak_memory_gb)

            return {
                "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": engine.model_id,
                "choices": [
                    {
                        "index": 0,
                        "text": gen.text,
                        "logprobs": None,
                        "finish_reason": gen.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": gen.prompt_tokens,
                    "completion_tokens": gen.completion_tokens,
                    "total_tokens": gen.prompt_tokens + gen.completion_tokens,
                },
                "cellscreen_metrics": {
                    "backend": engine.backend,
                    "checkpoint_path": getattr(engine, "model_path", None),
                    "checkpoint_sha256": getattr(engine, "checkpoint_sha256", None),
                    "latency_ms": round(elapsed * 1000.0, 2),
                    "lock_wait_ms": round(lock_wait_s * 1000.0, 2),
                    "service_ms": round(service_s * 1000.0, 2),
                    "prompt_tps": round(gen.prompt_tps, 2),
                    "generation_tps": round(gen.generation_tps, 2),
                    "peak_memory_gb": round(gen.peak_memory_gb, 3),
                },
            }
        except Exception as exc:
            telemetry.requests_err += 1
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            telemetry.active_requests -= 1

    return app


def run_server(
    model_path: str = DEFAULT_HF_MODEL_ID,
    *,
    host: str = DEFAULT_SERVER_HOST,
    port: int = DEFAULT_SERVER_PORT,
    mock: bool = False,
    served_model_name: str | None = None,
) -> None:
    """Launch the local stateless CellScreen MLX server."""
    engine: InferenceEngine = (
        MockCellGemmaEngine(model_id=served_model_name or model_path)
        if mock
        else MLXCellGemmaEngine(model_path, served_model_name=served_model_name)
    )
    app = create_app(engine)
    uvicorn.run(app, host=host, port=port, log_level="info")


def main() -> None:
    """Standalone console entrypoint (`cellscreen-server`)."""
    import argparse

    parser = argparse.ArgumentParser(description="CellScreen local MLX inference server")
    parser.add_argument(
        "--model",
        default=DEFAULT_HF_MODEL_ID,
        help="Path to PLE-safe MLX model directory or Hugging Face repo id",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional model ID advertised on /v1/models (defaults to --model)",
    )
    parser.add_argument("--host", default=DEFAULT_SERVER_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run deterministic mock engine for testing without downloading weights",
    )
    args = parser.parse_args()
    run_server(
        args.model,
        served_model_name=args.served_model_name,
        host=args.host,
        port=args.port,
        mock=args.mock,
    )

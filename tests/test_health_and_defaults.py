"""Tests for vLLM/OpenAI-compatible server health probing and request timeout defaults."""

from __future__ import annotations

import inspect
from pathlib import Path

import httpx
import pytest

from cellscreen.cli import probe_server_health, run_cmd
from cellscreen.constants import DEFAULT_REQUEST_TIMEOUT_S
from cellscreen.fanner import AsyncScreenFanner, run_fanner_sync
from cellscreen.store import RunStore


def test_default_timeout_is_1800_seconds(tmp_path: Path) -> None:
    assert DEFAULT_REQUEST_TIMEOUT_S == 1800.0
    fanner = AsyncScreenFanner(RunStore(tmp_path / "run"))
    assert fanner.timeout_s == 1800.0
    assert inspect.signature(run_fanner_sync).parameters["timeout_s"].default == 1800.0
    assert inspect.signature(run_cmd).parameters["timeout"].default.default == 1800.0


def test_probe_server_health_cellscreen_native() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "backend": "mlx",
                    "model": "models/cellgemma-e4b-q8",
                    "metal_available": True,
                },
            )
        if request.url.path == "/metrics":
            return httpx.Response(
                200,
                json={
                    "requests_ok": 4,
                    "requests_total": 4,
                    "avg_generation_tps": 28.5,
                    "peak_memory_gb": 7.1,
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = probe_server_health("http://localhost:8410", client=client)

    assert out["health"]["backend"] == "mlx"
    assert out["health"]["metal_available"] is True
    assert out["metrics"]["requests_ok"] == 4


def test_probe_server_health_vllm_fallback() -> None:
    """vLLM serves an empty 200 on /health and Prometheus text on /metrics."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, content=b"")
        if request.url.path == "/metrics":
            return httpx.Response(200, text="# HELP vllm:num_requests_running\n")
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"id": "google/cellgemma-e4b", "owned_by": "vllm"}],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = probe_server_health("http://localhost:8410", client=client)

    assert out["health"]["status"] == "ok"
    assert out["health"]["backend"] == "vllm"
    assert out["health"]["model"] == "google/cellgemma-e4b"
    assert out["metrics"] is None


def test_probe_server_health_generic_openai_when_health_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(404)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "custom-cellgemma", "owned_by": "org"}]},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = probe_server_health("http://localhost:8410", client=client)

    assert out["health"]["backend"] == "openai-compatible"
    assert out["health"]["model"] == "custom-cellgemma"


def test_probe_server_health_raises_when_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.ConnectError),
    ):
        probe_server_health("http://localhost:8410", client=client)

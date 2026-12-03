"""Gate 2 verification tests: execution identity, immutable vectors, locking, preflight, and separated telemetry."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from cellscreen.assets import ControlCellData
from cellscreen.cli import app
from cellscreen.decoder import ExpressionDecoder
from cellscreen.fanner import AsyncScreenFanner
from cellscreen.preflight import run_preflight
from cellscreen.report import generate_report
from cellscreen.schemas import (
    GenerationConfig,
    PerturbationSpec,
    RunManifest,
    compute_execution_fingerprint,
)
from cellscreen.server import CompletionRequest, EngineGeneration, MockCellGemmaEngine, create_app
from cellscreen.store import RunStore

runner = CliRunner()


def _make_tiny_decoder_and_cell() -> tuple[ExpressionDecoder, ControlCellData]:
    d = 13
    weights = {
        "bn0.weight": np.ones(d, dtype=np.float32),
        "bn0.bias": np.zeros(d, dtype=np.float32),
        "bn0.running_mean": np.zeros(d, dtype=np.float32),
        "bn0.running_var": np.ones(d, dtype=np.float32),
        "mlp.1.weight": np.zeros((4, d), dtype=np.float32),
        "mlp.1.bias": np.zeros(4, dtype=np.float32),
        "mlp.3.weight": np.zeros((1, 4), dtype=np.float32),
        "mlp.3.bias": np.zeros(1, dtype=np.float32),
    }
    weights["mlp.1.weight"][0, 0] = 1.0
    weights["mlp.1.weight"][1, 0] = -1.0
    weights["mlp.1.bias"][1] = 1.0
    weights["mlp.3.weight"][0, 0] = 0.6
    weights["mlp.3.weight"][0, 1] = -0.6
    decoder = ExpressionDecoder(12, [4], weights)

    genes = [f"G{i}" for i in range(20)]
    genes[0], genes[1], genes[2], genes[3] = "ISG15", "IFIT2", "MYC", "TP53"
    ctrl = np.linspace(0.5, 2.5, len(genes), dtype=np.float32)
    delta = np.full(len(genes), 0.1, dtype=np.float32)
    base = np.maximum(0.0, ctrl + delta).astype(np.float32)
    cell = ControlCellData(
        dataset="tahoe",
        cell_idx=0,
        genes=genes,
        ctrl_expr=ctrl,
        mean_delta=delta,
        baseline=base,
        cell_metadata={"cell_id": "test-cell-0"},
        cell_line="A549",
        cell_line_id="CVCL_0023",
        expression_scale="ln_cp1543",
    )
    return decoder, cell


def test_condition_item_id_stability_vs_execution_fingerprint_and_validation() -> None:
    spec_a = PerturbationSpec(
        label="Panobinostat 0.5 uM",
        modality="small_molecule",
        drug_name="Panobinostat",
        smiles="CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
        concentration="0.5 uM",
        seed=42,
    )
    spec_a_same = PerturbationSpec(
        label="Panobinostat 0.5 uM",
        modality="small_molecule",
        drug_name="Panobinostat",
        smiles="CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
        concentration="0.5 uM",
        seed=42,
    )
    spec_a_seed99 = PerturbationSpec(
        label="Panobinostat 0.5 uM",
        modality="small_molecule",
        drug_name="Panobinostat",
        smiles="CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
        concentration="0.5 uM",
        seed=99,
    )
    assert spec_a.item_id == spec_a_same.item_id
    assert spec_a.item_id != spec_a_seed99.item_id

    # Hybrid Mac-MLX <-> GPU-vLLM resume: changing model_id/quant_recipe/server_url preserves item_id
    # while cleanly changing execution_fingerprint!
    m_mlx = RunManifest(
        run_id="hybrid",
        dataset="tahoe",
        model_id="models/cellgemma-e4b-mlx-4bit-pleq8",
        quant_recipe="ple_q8",
        server_url="http://127.0.0.1:8410",
        perturbations=[spec_a],
    )
    m_vllm = RunManifest(
        run_id="hybrid",
        dataset="tahoe",
        model_id="google/cellgemma-e4b",
        quant_recipe="bf16",
        server_url="http://gpu-box:8410",
        perturbations=[spec_a_same],
    )
    assert m_mlx.perturbations[0].item_id == m_vllm.perturbations[0].item_id
    assert compute_execution_fingerprint(m_mlx, spec_a) != compute_execution_fingerprint(
        m_vllm, spec_a_same
    )

    # Path traversal in caller-supplied item_id rejected
    for bad in ("../escape", "sub/dir", "a..b", "bad space"):
        with pytest.raises(ValueError, match="item_id"):
            PerturbationSpec(
                item_id=bad,
                label="X",
                modality="small_molecule",
                drug_name="X",
                smiles="C",
                concentration="1 uM",
            )

    # Duplicate item_id across manifest.perturbations rejected
    with pytest.raises(ValueError, match="Duplicate item_id"):
        RunManifest(
            run_id="dup",
            dataset="tahoe",
            perturbations=[spec_a, spec_a_same],
        )


def test_locked_init_overwrite_requires_reset_or_archive_and_respects_lock(tmp_path: Path) -> None:
    run_dir = tmp_path / "locked-run"
    spec = PerturbationSpec(
        label="Drug A", modality="small_molecule", drug_name="A", smiles="C", concentration="1 uM"
    )
    m1 = RunManifest(run_id="r1", dataset="tahoe", perturbations=[spec])
    m2 = RunManifest(run_id="r2", dataset="tahoe", perturbations=[spec])
    store = RunStore(run_dir)
    store.init(m1)

    # Write a result so overwrite without reset_results/archive_existing MUST fail
    store.results_path.write_text('{"dummy":1}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="reset-results"):
        store.init(m2, overwrite=True)

    # Holding .run.lock MUST block competing init()
    with store.acquire_lock(), pytest.raises(RuntimeError, match="holds the lock"):
        store.init(m2, overwrite=True, reset_results=True)

    # archive_existing moves old manifest/results into _archive/<timestamp>/
    store.init(m2, overwrite=True, archive_existing=True)
    assert store.load_manifest().run_id == "r2"
    assert store.results_path.read_text(encoding="utf-8") == ""
    archives = list((run_dir / "_archive").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "manifest.json").is_file()
    assert (archives[0] / "results.jsonl").read_text(encoding="utf-8") == '{"dummy":1}\n'

    # reset_results clears results.jsonl & vectors/*.npz cleanly
    store.results_path.write_text('{"dummy":2}\n', encoding="utf-8")
    (store.vectors_dir / "old.npz").write_bytes(b"old")
    store.init(m1, overwrite=True, reset_results=True)
    assert store.load_manifest().run_id == "r1"
    assert store.results_path.read_text(encoding="utf-8") == ""
    assert list(store.vectors_dir.glob("*.npz")) == []


def test_full_cap_short_cap_full_cap_resume_preserves_immutable_vectors_and_mixed_provenance(
    tmp_path: Path,
) -> None:
    decoder, cell = _make_tiny_decoder_and_cell()
    run_dir = tmp_path / "cap-resume"
    spec = PerturbationSpec(
        label="Vorinostat 1 uM",
        modality="small_molecule",
        drug_name="Vorinostat",
        smiles="O=C(CCCCCCC(=O)Nc1ccccc1)NO",
        concentration="1 uM",
    )
    m_full = RunManifest(
        run_id="cap-test",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        control_pack_sha256=cell.compute_digest(),
        generation=GenerationConfig(max_new_tokens=8192, temperature=0.7),
        perturbations=[spec],
    )
    spec = m_full.perturbations[0]
    store = RunStore(run_dir)
    store.init(m_full)

    call_log: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        call_log.append(body)
        txt = "+ISG15 -IFIT2" if body["max_tokens"] == 8192 else "+MYC -TP53"
        return httpx.Response(
            200,
            json={
                "model": "mock-model",
                "choices": [{"text": txt, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 2},
                "cellscreen_metrics": {
                    "latency_ms": 25.0,
                    "lock_wait_ms": 3.0,
                    "service_ms": 22.0,
                    "prompt_tps": 900.0,
                    "generation_tps": 110.0,
                    "peak_memory_gb": 6.4,
                },
            },
        )

    async def _run_once(allow_mixed: bool = False) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            fanner = AsyncScreenFanner(
                store,
                decoder=decoder,
                control_cells={0: cell},
                http_client=client,
            )
            return await fanner.run(allow_mixed_provenance=allow_mixed)

    # 1. Full-cap run (8192)
    s1 = asyncio.run(_run_once())
    assert s1.completed == 1
    assert len(call_log) == 1
    rec1 = store.load_results_raw()[-1]
    assert rec1.vector_file is not None
    assert f"{spec.item_id}__" in rec1.vector_file
    assert rec1.execution_fingerprint is not None
    fp_8192 = rec1.execution_fingerprint
    vec_8192 = run_dir / rec1.vector_file
    assert vec_8192.is_file()
    assert store.telemetry_path.is_file()

    # 2. Switch manifest to short-cap (2048) -> triggers new immutable NPZ WITHOUT overwriting 8192 NPZ
    m_short = m_full.model_copy(
        update={"generation": GenerationConfig(max_new_tokens=2048, temperature=0.7)}
    )
    store._atomic_write_text(store.manifest_path, m_short.model_dump_json(indent=2) + "\n")
    assert store.status().completed == 0
    assert store.status().pending == 1

    s2 = asyncio.run(_run_once())
    assert s2.completed == 1
    assert len(call_log) == 2
    rec2 = store.load_results_raw()[-1]
    assert rec2.vector_file is not None
    assert rec2.vector_file != rec1.vector_file
    assert rec2.execution_fingerprint != fp_8192
    vec_2048 = run_dir / rec2.vector_file
    assert vec_8192.is_file() and vec_2048.is_file()

    # 3. Switch back to full-cap (8192) -> reuses existing 8192 record with ZERO new HTTP calls!
    store._atomic_write_text(store.manifest_path, m_full.model_dump_json(indent=2) + "\n")
    s3 = asyncio.run(_run_once())
    assert s3.completed == 1
    assert len(call_log) == 2  # No redundant inference!
    assert vec_8192.is_file() and vec_2048.is_file()

    # 4. Change temperature with allow_mixed_provenance=True -> reuses prior completion AND report displays FULL reused FP
    m_mixed = m_full.model_copy(
        update={"generation": GenerationConfig(max_new_tokens=8192, temperature=0.2)}
    )
    store._atomic_write_text(store.manifest_path, m_mixed.model_dump_json(indent=2) + "\n")
    s4 = asyncio.run(_run_once(allow_mixed=True))
    assert s4.completed == 1
    assert s4.mixed_provenance is True
    assert len(call_log) == 2
    rep_html = generate_report(run_dir, allow_mixed_provenance=True).read_text(encoding="utf-8")
    assert rec2.execution_fingerprint is not None
    assert rec2.execution_fingerprint in rep_html
    assert "MIXED PROVENANCE" in rep_html


def test_per_item_seeds_top_k_omission_retry_telemetry_and_vllm_none_metrics(
    tmp_path: Path,
) -> None:
    decoder, cell = _make_tiny_decoder_and_cell()
    run_dir = tmp_path / "seed-telemetry"
    spec1 = PerturbationSpec(
        label="Drug Seed 101",
        modality="small_molecule",
        drug_name="DrugX",
        smiles="CCO",
        concentration="1 uM",
        seed=101,
        generation=GenerationConfig(max_new_tokens=64, temperature=0.5),
    )
    spec2 = PerturbationSpec(
        label="Drug Seed 202",
        modality="small_molecule",
        drug_name="DrugX",
        smiles="CCO",
        concentration="1 uM",
        seed=202,
        generation=GenerationConfig(max_new_tokens=32, temperature=0.5),
    )
    manifest = RunManifest(
        run_id="seed-vllm",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        send_top_k=False,
        perturbations=[spec1, spec2],
    )
    spec1, spec2 = manifest.perturbations
    store = RunStore(run_dir)
    store.init(manifest)

    seen_payloads: list[dict[str, Any]] = []
    attempts_by_seed: dict[int, int] = {}

    def _vllm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        seed = int(body["seed"])
        attempts_by_seed[seed] = attempts_by_seed.get(seed, 0) + 1
        # Fail first attempt for seed 101 to verify per-attempt retry timing separation
        if seed == 101 and attempts_by_seed[seed] == 1:
            return httpx.Response(503, text="temporary overload")
        # Return pure OpenAI/vLLM response WITHOUT cellscreen_metrics
        return httpx.Response(
            200,
            json={
                "model": "vllm/cellgemma-e4b",
                "choices": [
                    {
                        "text": "+ISG15 -IFIT2",
                        "finish_reason": "length" if seed == 202 else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 32 if seed == 202 else 2,
                },
            },
        )

    async def _go() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_vllm_handler)) as client:
            fanner = AsyncScreenFanner(
                store,
                decoder=decoder,
                control_cells={0: cell},
                max_retries=2,
                http_client=client,
            )
            return await fanner.run()

    summary = asyncio.run(_go())
    assert summary.completed == 2
    assert all("top_k" not in p for p in seen_payloads)
    assert {p["seed"] for p in seen_payloads} == {101, 202}
    assert {p["max_tokens"] for p in seen_payloads} == {64, 32}

    latest = store.load_latest_results()
    r1 = latest[spec1.item_id]
    r2 = latest[spec2.item_id]
    assert r1.effective_seed == 101
    assert r1.http_attempts == 2
    assert len(r1.http_attempt_latencies_ms) == 2
    assert r1.finish_reason == "stop"
    assert r1.at_token_cap is False
    assert r1.server_model == "vllm/cellgemma-e4b"
    # vLLM response has no cellscreen_metrics -> all native server metrics must be None
    assert r1.server_lock_wait_ms is None
    assert r1.server_service_ms is None
    assert r1.server_peak_memory_gb is None
    assert r1.client_semaphore_wait_ms is not None
    assert r1.decode_and_write_ms is not None
    assert r1.prompt_sha256 is not None and r1.control_sha256 is not None and r1.raw_completion_sha256 is not None

    assert r2.effective_seed == 202
    assert r2.finish_reason == "length"
    assert r2.at_token_cap is True


def test_native_server_separates_gpu_lock_wait_from_engine_service_time() -> None:
    class SlowMockEngine(MockCellGemmaEngine):
        def generate(self, req: CompletionRequest) -> EngineGeneration:
            time.sleep(0.08)
            return super().generate(req)

    fastapi_app = create_app(SlowMockEngine("mock/slow"))

    async def _send_two() -> list[dict[str, Any]]:
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "model": "mock/slow",
                "prompt": "Source: ISG15 MYC\nTarget: ",
                "max_tokens": 16,
                "seed": 7,
            }
            r1, r2 = await asyncio.gather(
                client.post("/v1/completions", json=payload),
                client.post("/v1/completions", json=payload),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            return [r1.json(), r2.json()]

    resps = asyncio.run(_send_two())
    lock_waits = sorted(r["cellscreen_metrics"]["lock_wait_ms"] for r in resps)
    services = [r["cellscreen_metrics"]["service_ms"] for r in resps]
    # First request acquires lock immediately; second waits behind first (~80ms)
    assert lock_waits[0] < 30.0
    assert lock_waits[1] >= 50.0
    assert all(s >= 60.0 for s in services)


def test_preflight_4800_4801_boundary_and_proxy_wire_rejections(tmp_path: Path) -> None:
    _, cell = _make_tiny_decoder_and_cell()
    run_dir = tmp_path / "pf-run"
    spec = PerturbationSpec(
        label="Drug P", modality="small_molecule", drug_name="DrugP", smiles="CCO", concentration="1 uM"
    )
    manifest = RunManifest(
        run_id="pf-test",
        dataset="tahoe",
        generation=GenerationConfig(max_new_tokens=8192),
        perturbations=[spec],
    )
    store = RunStore(run_dir)
    store.init(manifest)

    def _ok_vllm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, text="")
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": manifest.model_id, "owned_by": "vllm", "max_model_len": 12992}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"text": "", "finish_reason": "length"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
        )

    # 1. Exact 4,800 input tokens -> PASS (12992 - 8192 == 4800)
    with httpx.Client(transport=httpx.MockTransport(_ok_vllm_handler)) as client:
        rep_4800 = run_preflight(
            run_dir,
            control_cells={0: cell},
            token_counter=lambda _s: 4800,
            http_client=client,
        )
    assert rep_4800.passed is True
    assert rep_4800.max_model_len == 12992
    assert rep_4800.max_model_len_source == "server:/v1/models"
    assert rep_4800.items[0].available_input_tokens == 4800
    assert rep_4800.items[0].overflow is False

    # 2. Exact 4,801 input tokens -> HARD FAIL overflow
    with httpx.Client(transport=httpx.MockTransport(_ok_vllm_handler)) as client:
        rep_4801 = run_preflight(
            run_dir,
            control_cells={0: cell},
            token_counter=lambda _s: 4801,
            http_client=client,
        )
    assert rep_4801.passed is False
    assert rep_4801.items[0].overflow is True
    assert any("4801" in e for e in rep_4801.errors)

    # 3. Proxy rejects stop_token_ids -> HARD FAIL
    def _reject_stop_ids(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": manifest.model_id, "max_model_len": 12992}]})
        if request.url.path == "/v1/completions":
            body = json.loads(request.content.decode("utf-8"))
            if "stop_token_ids" in body:
                return httpx.Response(400, text="Unknown field: stop_token_ids")
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(_reject_stop_ids)) as client:
        rep_stop = run_preflight(
            run_dir, control_cells={0: cell}, token_counter=lambda _s: 4100, http_client=client
        )
    assert rep_stop.passed is False
    assert rep_stop.required_wire_fields_ok is False
    assert any("stop_token_ids" in e for e in rep_stop.errors)

    # 4. Proxy rejects add_special_tokens -> HARD FAIL
    def _reject_ast(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": manifest.model_id, "max_model_len": 12992}]})
        if request.url.path == "/v1/completions":
            body = json.loads(request.content.decode("utf-8"))
            if "add_special_tokens" in body:
                return httpx.Response(422, text="Extra inputs are not permitted: add_special_tokens")
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(_reject_ast)) as client:
        rep_ast = run_preflight(
            run_dir, control_cells={0: cell}, token_counter=lambda _s: 4100, http_client=client
        )
    assert rep_ast.passed is False
    assert rep_ast.required_wire_fields_ok is False
    assert any("add_special_tokens" in e for e in rep_ast.errors)

    # 5. Proxy rejects ONLY optional top_k -> fails with top_k_rejected=True when send_top_k=True, PASSES with send_top_k=False!
    def _reject_top_k(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": manifest.model_id, "max_model_len": 12992}]})
        if request.url.path == "/v1/completions":
            body = json.loads(request.content.decode("utf-8"))
            if "top_k" in body:
                return httpx.Response(400, text="Unsupported parameter: top_k")
            return httpx.Response(200, json={"choices": [{"text": ""}], "usage": {"prompt_tokens": 5, "completion_tokens": 0}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_reject_top_k)) as client:
        rep_tk_fail = run_preflight(
            run_dir, control_cells={0: cell}, token_counter=lambda _s: 4100, send_top_k=True, http_client=client
        )
        rep_tk_pass = run_preflight(
            run_dir, control_cells={0: cell}, token_counter=lambda _s: 4100, send_top_k=False, http_client=client
        )
    assert rep_tk_fail.passed is False and rep_tk_fail.top_k_rejected is True
    assert rep_tk_pass.passed is True and rep_tk_pass.top_k_sent is False

    # 6. Unreachable remote server marks remote capabilities 'unknown'
    def _unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with httpx.Client(transport=httpx.MockTransport(_unreachable)) as client:
        rep_remote = run_preflight(
            run_dir,
            server_url="http://remote-gpu.internal:8410",
            control_cells={0: cell},
            token_counter=lambda _s: 4100,
            http_client=client,
        )
    assert rep_remote.passed is False
    assert rep_remote.wire_probe_status == "unreachable"
    assert rep_remote.remote_memory_gb == "unknown"
    assert rep_remote.remote_tokenizer_capability == "unknown"
    assert rep_remote.local_ram_gb == "unknown"


def test_real_local_tokenizer_preflight_on_saved_tahoe_q8_without_loading_weights() -> None:
    """Verify lightweight tokenizer.json preflight against local models/cellgemma-e4b-mlx-4bit-pleq8 if present."""
    repo_root = Path(__file__).resolve().parent.parent
    q8_dir = repo_root / "runs" / "tahoe-local-q8"
    tok_dir = repo_root / "models" / "cellgemma-e4b-mlx-4bit-pleq8"
    if not (q8_dir / "manifest.json").is_file() or not (tok_dir / "tokenizer.json").is_file():
        pytest.skip("Local runs/tahoe-local-q8 or models/cellgemma-e4b-mlx-4bit-pleq8 not present")

    rep = run_preflight(
        q8_dir,
        max_model_len=12992,
        tokenizer_ref=str(tok_dir),
        probe_server=False,
        local_files_only=True,
    )
    assert rep.passed is True
    assert len(rep.items) == 4
    assert rep.tokenizer_sha256 is not None
    # Saved Q8 Tahoe prompts are verified at ~4,115–4,155 tokens (well under 4,800 L4 ceiling)
    for item in rep.items:
        assert 4000 <= item.prompt_tokens <= 4800
        assert item.overflow is False

    # Also test CLI `cellscreen preflight --json` exit codes (0 on 12992, 1 on tiny max_model_len)
    res_ok = runner.invoke(
        app,
        [
            "preflight",
            str(q8_dir),
            "--max-model-len",
            "12992",
            "--tokenizer",
            str(tok_dir),
            "--no-probe-server",
            "--json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert json.loads(res_ok.output)["passed"] is True

    res_fail = runner.invoke(
        app,
        [
            "preflight",
            str(q8_dir),
            "--max-model-len",
            "9000",
            "--tokenizer",
            str(tok_dir),
            "--no-probe-server",
            "--json",
        ],
    )
    assert res_fail.exit_code == 1
    assert json.loads(res_fail.output)["passed"] is False


def test_codex_gate2_followup_edge_cases(tmp_path: Path) -> None:
    """Verify all Codex Gate 2 audit edge cases end to end."""
    decoder, cell = _make_tiny_decoder_and_cell()

    # 1. Resolved v1.1 item_id includes dataset, inherited cell_idx, and inherited seed; newline rejected
    with pytest.raises(ValueError, match="item_id"):
        PerturbationSpec(
            item_id="safe-id\n",
            label="Bad",
            modality="small_molecule",
            drug_name="D",
            smiles="C",
            concentration="1 uM",
        )
    s_base = {"label": "D", "modality": "small_molecule", "drug_name": "D", "smiles": "C", "concentration": "1 uM"}
    m_ds1 = RunManifest(run_id="r", dataset="tahoe", cell_idx=0, generation=GenerationConfig(seed=1), perturbations=[PerturbationSpec(**s_base)])
    m_ds2 = RunManifest(run_id="r", dataset="k562", cell_idx=0, generation=GenerationConfig(seed=1), perturbations=[PerturbationSpec(**s_base)])
    m_cell1 = RunManifest(run_id="r", dataset="tahoe", cell_idx=1, generation=GenerationConfig(seed=1), perturbations=[PerturbationSpec(**s_base)])
    m_seed2 = RunManifest(run_id="r", dataset="tahoe", cell_idx=0, generation=GenerationConfig(seed=2), perturbations=[PerturbationSpec(**s_base)])
    ids = {
        m_ds1.perturbations[0].item_id,
        m_ds2.perturbations[0].item_id,
        m_cell1.perturbations[0].item_id,
        m_seed2.perturbations[0].item_id,
    }
    assert len(ids) == 4

    # 2. Partial per-item generation override merges ONLY explicit fields over manifest defaults (even after JSON reload!)
    m_partial = RunManifest(
        run_id="partial",
        dataset="tahoe",
        generation=GenerationConfig(max_new_tokens=2048, top_k=None, temperature=0.7),
        perturbations=[
            PerturbationSpec(**s_base, generation={"temperature": 0.3}),
        ],
    )
    reloaded = RunManifest.model_validate_json(m_partial.model_dump_json())
    eff = reloaded.effective_generation_for(reloaded.perturbations[0])
    assert eff.temperature == 0.3
    assert eff.max_new_tokens == 2048
    assert eff.top_k is None

    # Same temperature-only override with manifest top_k=64 MUST preserve top_k=64 across JSON round-trip!
    m_partial_64 = RunManifest(
        run_id="partial-64",
        dataset="tahoe",
        generation=GenerationConfig(max_new_tokens=2048, top_k=64, temperature=0.7),
        perturbations=[
            PerturbationSpec(**s_base, generation={"temperature": 0.3}),
        ],
    )
    reloaded_64 = RunManifest.model_validate_json(m_partial_64.model_dump_json())
    eff_64 = reloaded_64.effective_generation_for(reloaded_64.perturbations[0])
    assert eff_64.temperature == 0.3
    assert eff_64.max_new_tokens == 2048
    assert eff_64.top_k == 64

    # Reusing the SAME PerturbationSpec object across two manifests with different datasets yields distinct IDs
    shared_spec = PerturbationSpec(**s_base)
    m_reuse_1 = RunManifest(run_id="u1", dataset="tahoe", perturbations=[shared_spec])
    m_reuse_2 = RunManifest(run_id="u2", dataset="k562", perturbations=[shared_spec])
    assert m_reuse_1.perturbations[0].item_id != m_reuse_2.perturbations[0].item_id

    # Legacy `raw` modality and `raw_text` field remain supported
    raw_spec = PerturbationSpec(label="Raw", modality="raw", raw_text="Custom prompt block")
    assert raw_spec.as_components()[0].raw_text == "Custom prompt block"

    # Nested vector path blocks silent init and is cleaned by reset_results
    nested_dir = tmp_path / "nested-init"
    nested_store = RunStore(nested_dir)
    (nested_store.vectors_dir / "subdir").mkdir(parents=True)
    (nested_store.vectors_dir / "subdir" / "x.npz").write_bytes(b"nested")
    with pytest.raises(RuntimeError, match="Existing results"):
        nested_store.init(m_reuse_1)
    nested_store.init(m_reuse_1, overwrite=True, reset_results=True)
    assert list(nested_store.vectors_dir.rglob("*.npz")) == []

    # 3. Error from execution A does NOT suppress execution B; terminal HTTP 503 preserves attempt timings;
    #    missing usage on finish_reason='length' yields at_token_cap=None (never False);
    #    editing treatment while keeping custom item_id blocks stale reuse even under allow_mixed_provenance!
    run_dir = tmp_path / "exec-errors"
    custom_spec = PerturbationSpec(
        item_id="custom-slot",
        label="Drug A",
        modality="small_molecule",
        drug_name="DrugA",
        smiles="CCO",
        concentration="1 uM",
    )
    m_a = RunManifest(
        run_id="err-test",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        generation=GenerationConfig(max_new_tokens=64),
        perturbations=[custom_spec],
    )
    store = RunStore(run_dir)
    store.init(m_a)

    def _fail_503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    async def _run_with(handler: Any, allow_mixed: bool = False) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            f = AsyncScreenFanner(store, decoder=decoder, control_cells={0: cell}, max_retries=1, http_client=client)
            return await f.run(allow_mixed_provenance=allow_mixed)

    asyncio.run(_run_with(_fail_503))
    err_rec = store.load_results_raw()[-1]
    assert err_rec.status == "error"
    assert err_rec.http_attempts == 2
    assert len(err_rec.http_attempt_latencies_ms) == 2
    telem = json.loads(store.telemetry_path.read_text(encoding="utf-8"))
    assert telem["items"][0]["http_attempts"] == 2

    # Switch to execution B (max_new_tokens=128) -> prior error from execution A must NOT suppress B!
    m_b = m_a.model_copy(update={"generation": GenerationConfig(max_new_tokens=128)})
    store._atomic_write_text(store.manifest_path, m_b.model_dump_json(indent=2) + "\n")
    assert len(store.pending_perturbations(retry_errors=False)) == 1

    def _ok_no_usage(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "vllm-m", "choices": [{"text": "+ISG15", "finish_reason": "length"}]})

    s_b = asyncio.run(_run_with(_ok_no_usage))
    assert s_b.completed == 1
    ok_rec = store.load_results_raw()[-1]
    assert ok_rec.finish_reason == "length"
    assert ok_rec.completion_tokens is None
    assert ok_rec.at_token_cap is None

    # Change treatment while keeping item_id='custom-slot' -> MUST NOT reuse old vector even with allow_mixed_provenance=True!
    changed_spec = PerturbationSpec(
        item_id="custom-slot",
        label="Drug B",
        modality="small_molecule",
        drug_name="DrugB",
        smiles="CCCC",
        concentration="5 uM",
    )
    m_changed = m_b.model_copy(update={"perturbations": [changed_spec]})
    store._atomic_write_text(store.manifest_path, m_changed.model_dump_json(indent=2) + "\n")
    assert len(store.pending_perturbations(allow_mixed_provenance=True)) == 1

    # 4. Torn UTF-8 multibyte tail byte boundary recovers ALL preceding valid JSONL rows
    with store.results_path.open("ab") as fh:
        fh.write(b'{"item_id": "torn-\xe2\x80')  # Incomplete 3-byte UTF-8 sequence
    audit = store.audit_storage()
    assert len(audit.valid_records) == 2
    assert audit.malformed_middle_lines == []
    assert audit.truncated_tail_line == 3

    # 5. Interrupted archival (manifest.json missing but results/vectors still present) blocks silent init
    store.manifest_path.unlink()
    with pytest.raises(RuntimeError, match="Existing results"):
        store.init(m_a)

    # 6. Preflight: per-item top_k=7 probed even when manifest top_k=None; unrelated model max_model_len not inherited;
    #    ReadTimeout returns structured report; remote mlx server does NOT emit client local_ram_gb
    pf_dir = tmp_path / "pf-edge"
    m_pf = RunManifest(
        run_id="pf-edge",
        dataset="tahoe",
        model_id="requested/model",
        generation=GenerationConfig(max_new_tokens=1024, top_k=None),
        perturbations=[PerturbationSpec(**s_base, generation={"top_k": 7})],
    )
    RunStore(pf_dir).init(m_pf)

    def _reject_tk_and_wrong_model(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "other/model", "max_model_len": 4096}]})
        if req.url.path == "/v1/completions":
            body = json.loads(req.content.decode("utf-8"))
            if "top_k" in body:
                return httpx.Response(400, text="Unsupported field: top_k")
            return httpx.Response(200, json={"choices": [{"text": ""}]})
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "backend": "mlx"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_reject_tk_and_wrong_model)) as client:
        rep_pf = run_preflight(
            pf_dir,
            server_url="http://remote-mac.internal:8410",
            control_cells={0: cell},
            token_counter=lambda _s: 100,
            http_client=client,
        )
    assert rep_pf.passed is False
    assert rep_pf.top_k_rejected is True
    assert rep_pf.max_model_len is None  # Did NOT inherit other/model's 4096!
    assert rep_pf.local_ram_gb == "unknown"  # Remote host -> do NOT apply client RAM!

    def _timeout_on_completions(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "requested/model", "max_model_len": 12992}]})
        if req.url.path == "/v1/completions":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_timeout_on_completions)) as client:
        rep_to = run_preflight(
            pf_dir,
            control_cells={0: cell},
            token_counter=lambda _s: 100,
            http_client=client,
        )
    assert rep_to.passed is False
    assert rep_to.wire_probe_status == "unreachable"


def test_codex_gate2_signoff_all_14_invariants(tmp_path: Path) -> None:
    """Direct regression coverage for all 14 Gate 2 sign-off invariants."""
    from unittest.mock import patch

    from cellscreen.analytics import analyze_run
    from cellscreen.schemas import (
        GenerationOverride,
        ScreenResultRecord,
        compute_condition_digest,
        compute_config_fingerprint,
    )
    from cellscreen.store import VectorValidationResult

    decoder, cell = _make_tiny_decoder_and_cell()

    # 1. Generated-ID provenance persists across reload; editing cell_idx recomputes item_id;
    #    display-only label rename preserves item_id!
    s_orig = PerturbationSpec(
        label="Original Display Name",
        modality="small_molecule",
        drug_name="Vorinostat",
        smiles="CCO",
        concentration="1 uM",
    )
    s_renamed = PerturbationSpec(
        label="Completely Different Display Name",
        modality="small_molecule",
        drug_name="Vorinostat",
        smiles="CCO",
        concentration="1 uM",
    )
    m_orig = RunManifest(run_id="id-pers", dataset="tahoe", cell_idx=0, perturbations=[s_orig])
    m_renamed = RunManifest(run_id="id-pers", dataset="tahoe", cell_idx=0, perturbations=[s_renamed])
    assert m_orig.perturbations[0].item_id == m_renamed.perturbations[0].item_id
    assert m_orig.perturbations[0].item_id_user_supplied is False

    raw_json = json.loads(m_orig.model_dump_json())
    raw_json["cell_idx"] = 2
    m_reloaded = RunManifest.model_validate(raw_json)
    assert m_reloaded.perturbations[0].item_id != m_orig.perturbations[0].item_id
    assert m_reloaded.perturbations[0].item_id.endswith(
        compute_condition_digest(m_reloaded, m_reloaded.perturbations[0])[:12]
    )

    # 2 & 3. Manifest membership required; v1.1 mixed mode requires non-null execution_fingerprint
    #        AND matching resolved control identity!
    run_dir = tmp_path / "membership-ctrl"
    spec_keep = PerturbationSpec(
        item_id="keep-slot", label="Keep", modality="raw", raw_text="Drug A"
    )
    m_mem = RunManifest(
        run_id="mem",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        perturbations=[spec_keep],
    )
    store = RunStore(run_dir)
    store.init(m_mem)
    cfg_fp = compute_config_fingerprint(m_mem, spec_keep)
    cond_sha = compute_condition_digest(m_mem, spec_keep)
    ctrl_sha_a = cell.compute_digest()
    cell_b = ControlCellData(
        dataset=cell.dataset,
        cell_idx=cell.cell_idx,
        genes=list(cell.genes),
        ctrl_expr=(cell.ctrl_expr + 0.5).astype(np.float32),
        mean_delta=cell.mean_delta.copy(),
        baseline=np.maximum(0.0, cell.ctrl_expr + 0.5 + cell.mean_delta).astype(np.float32),
        cell_metadata=dict(cell.cell_metadata),
        cell_line=cell.cell_line,
        cell_line_id=cell.cell_line_id,
        expression_scale=cell.expression_scale,
    )
    ctrl_sha_b = cell_b.compute_digest()
    assert ctrl_sha_a != ctrl_sha_b

    rel, sha = store.save_vectors_with_digest(
        "keep-slot", cell.genes, cell.ctrl_expr, cell.baseline, cell.baseline, cell.baseline - cell.ctrl_expr
    )
    # Removed item row + null-fp ok row + control-A ok row
    store.append_result(
        ScreenResultRecord(
            item_id="removed-slot", label="Removed", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", execution_fingerprint="fp-removed", vector_file=rel, vector_sha256=sha,
        )
    )
    store.append_result(
        ScreenResultRecord(
            item_id="keep-slot", label="Keep", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", condition_sha256=cond_sha, execution_fingerprint=None, config_fingerprint=cfg_fp,
            control_sha256=ctrl_sha_a, vector_file=rel, vector_sha256=sha,
        )
    )
    # Neither removed item nor null-fp record enters load_latest_results even under allow_mixed_provenance=True!
    assert store.load_latest_results(allow_mixed_provenance=True) == {}

    store.append_result(
        ScreenResultRecord(
            item_id="keep-slot", label="Keep", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", condition_sha256=cond_sha, execution_fingerprint="fp-ctrl-a",
            config_fingerprint=cfg_fp, control_sha256=ctrl_sha_a, vector_file=rel, vector_sha256=sha,
        )
    )
    # Matching control A allowed under mixed mode; different control B REJECTED even under mixed mode!
    assert "keep-slot" in store.load_latest_results(
        expected_fingerprints={"keep-slot": "fp-other"},
        expected_control_digests={"keep-slot": ctrl_sha_a},
        allow_mixed_provenance=True,
    )
    assert (
        store.load_latest_results(
            expected_fingerprints={"keep-slot": "fp-other"},
            expected_control_digests={"keep-slot": ctrl_sha_b},
            allow_mixed_provenance=True,
        )
        == {}
    )

    # 4, 5, 7. Error-only offline resolution; trusted gene order enforced even when record.gene_order_sha256 set;
    #          analyze_run() and write_telemetry_sidecar() accurately surface invalid vectors!
    audit_dir = tmp_path / "audit-dir"
    m_aud = RunManifest(
        run_id="aud",
        dataset="tahoe",
        perturbations=[PerturbationSpec(label="Ex", modality="raw", raw_text="x")],
    )
    s_aud = m_aud.perturbations[0]
    st_aud = RunStore(audit_dir)
    st_aud.init(m_aud)
    ok_missing_vec = ScreenResultRecord(
        item_id=s_aud.item_id, label=s_aud.label, modality=s_aud.modality, dataset="tahoe", cell_idx=0,
        status="ok", condition_sha256=compute_condition_digest(m_aud, s_aud),
        config_fingerprint=compute_config_fingerprint(m_aud, s_aud),
        execution_fingerprint="old-fp", gene_order_sha256="self-reported-digest",
        vector_file="vectors/missing.npz", vector_sha256="fake-sha",
    )
    err_only = ok_missing_vec.model_copy(update={"status": "error"})

    with (
        patch.object(st_aud, "load_results_raw", return_value=[err_only]),
        patch.object(st_aud, "resolve_expected_fingerprints", return_value={s_aud.item_id: "new-fp"}) as mock_res,
        patch.object(st_aud, "resolve_expected_control_digests", return_value={}),
    ):
        st_res = st_aud.status()
        assert mock_res.call_count >= 1
        assert st_res.failed == 0
        assert st_res.pending == 1

    with (
        patch.object(st_aud, "_get_offline_control_genes", return_value=["A", "B"]) as mock_ctrl,
        patch("cellscreen.store.validate_vector_archive") as mock_val,
    ):
        st_aud.validate_record_vector(ok_missing_vec)
        assert mock_ctrl.call_count == 1
        assert mock_val.call_args.kwargs["trusted_control_genes"] == ["A", "B"]

    with (
        patch.object(st_aud, "load_results_raw", return_value=[ok_missing_vec]),
        patch.object(st_aud, "_parse_results_lines", return_value=([ok_missing_vec], [], None)),
        patch.object(st_aud, "resolve_expected_fingerprints", return_value={s_aud.item_id: "old-fp"}),
        patch.object(st_aud, "resolve_expected_control_digests", return_value={}),
        patch.object(
            st_aud,
            "validate_record_vector",
            return_value=VectorValidationResult(is_valid=False, path=Path("missing"), error="missing"),
        ),
    ):
        an = analyze_run(st_aud, write_sidecar=False)
        assert s_aud.item_id in an["storage_audit"]["invalid_vector_records"]
        telem_path = st_aud.write_telemetry_sidecar()
        telem_data = json.loads(telem_path.read_text(encoding="utf-8"))
        assert telem_data["n_invalid_vectors"] == 1
        assert telem_data["items"][0]["status"] == "invalid_vector"
        assert telem_data["items"][0]["vector_valid"] is False

    # 6. Public save_vectors enforces immutability on v1.1; allocator reserves deleted historical filenames;
    #    reset_results unlinks .npz symlinks without touching targets outside vectors/!
    imm_dir = tmp_path / "imm-dir"
    imm_store = RunStore(imm_dir)
    imm_store.init(m_mem)
    p1 = imm_store.save_vectors("item1", cell.genes, cell.ctrl_expr, cell.baseline, cell.baseline, cell.baseline - cell.ctrl_expr)
    p2 = imm_store.save_vectors("item1", cell.genes, cell.ctrl_expr, cell.baseline, cell.baseline, cell.baseline - cell.ctrl_expr)
    assert p1 != p2
    hist_rel = imm_store.allocate_immutable_vector_path("keep-slot", "abcdef123456")
    imm_store.append_result(
        ScreenResultRecord(
            item_id="keep-slot", label="Keep", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", condition_sha256=cond_sha, execution_fingerprint="abcdef123456",
            config_fingerprint=cfg_fp, vector_file=hist_rel, vector_sha256="x",
        )
    )
    # Even without hist_rel existing on disk, allocator MUST NOT reissue it!
    next_rel = imm_store.allocate_immutable_vector_path("keep-slot", "abcdef123456")
    assert next_rel != hist_rel

    outside_target = tmp_path / "outside.npz"
    outside_target.write_bytes(b"keep-me")
    sym_npz = imm_store.vectors_dir / "link.npz"
    sym_npz.symlink_to(outside_target)
    imm_store.init(m_mem, overwrite=True, reset_results=True)
    assert not sym_npz.exists() and not sym_npz.is_symlink()
    assert outside_target.read_bytes() == b"keep-me"

    # 8 & 9. Offline reconstruction avoids redundant HTTP inference when NPZ is corrupted;
    #        generate_report acquires lock AND reparses reused records with their recorded collision_policy!
    recov_dir = tmp_path / "recov-dir"
    m_recov = RunManifest(
        run_id="recov",
        dataset="tahoe",
        asset_repo_id="mock/synthetic-test",
        control_pack_sha256=cell.compute_digest(),
        collision_policy="drop_ambiguous",
        perturbations=[spec_keep],
    )
    recov_store = RunStore(recov_dir)
    recov_store.init(m_recov)
    http_calls = 0

    def _recov_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={
                "model": "mock-m",
                "choices": [{"text": "+ISG15 -ISG15 +IFIT2", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 3},
            },
        )

    async def _run_recov(allow_mixed: bool = False) -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_recov_handler)) as client:
            f = AsyncScreenFanner(recov_store, decoder=decoder, control_cells={0: cell}, http_client=client)
            return await f.run(allow_mixed_provenance=allow_mixed)

    assert asyncio.run(_run_recov()).completed == 1
    assert http_calls == 1
    first_rec = recov_store.load_results_raw()[-1]
    assert first_rec.effective_temperature == m_recov.generation.temperature
    assert first_rec.effective_top_p == m_recov.generation.top_p
    assert first_rec.effective_top_k == m_recov.generation.top_k
    assert first_rec.collision_policy == "drop_ambiguous"

    # Corrupt NPZ -> rerun MUST reconstruct offline with ZERO new HTTP calls!
    assert first_rec.vector_file is not None
    (recov_dir / first_rec.vector_file).write_bytes(b"corrupt")
    assert asyncio.run(_run_recov()).completed == 1
    assert http_calls == 1  # Zero LLM re-inference!
    rebuilt_rec = recov_store.load_results_raw()[-1]
    assert rebuilt_rec.provenance_status == "reconstructed"
    assert rebuilt_rec.vector_file != first_rec.vector_file

    # Lock check on generate_report
    with recov_store.acquire_lock(), pytest.raises(RuntimeError, match="holds the lock"):
        generate_report(recov_dir)

    # Switch active manifest to first_occurrence under mixed mode -> reused drop_ambiguous record
    # MUST still display ISG15 as 'ambiguous' (not 'up') matching its published NPZ!
    m_recov_mixed = m_recov.model_copy(update={"collision_policy": "first_occurrence"})
    recov_store._atomic_write_text(recov_store.manifest_path, m_recov_mixed.model_dump_json(indent=2) + "\n")
    rep_html = generate_report(recov_dir, allow_mixed_provenance=True).read_text(encoding="utf-8")
    m_json = re.search(r'<script id="cellscreen-data" type="application/json">(.*?)</script>', rep_html, re.DOTALL)
    assert m_json is not None
    rep_data = json.loads(m_json.group(1))
    hm_cells = rep_data["heatmap"]["rows"][0]["cells"]
    isg_cell = next((c for c in hm_cells if c["gene"] == "ISG15"), None)
    if isg_cell is not None:
        assert isg_cell["direction"] == "ambiguous"

    # 10, 11, 12, 13. Typed GenerationOverride(top_k=None) round-trips as None; CompletionRequest omission keeps None;
    #                 preflight probes ALL distinct top_k values (7 and 999); local vLLM skips MLX PLE guidance;
    #                 missing usage deserializes as None (not 0)!
    ov_typed = GenerationOverride(top_k=None)
    assert ov_typed.disable_top_k is True
    ov_rt = GenerationOverride.model_validate_json(ov_typed.model_dump_json())
    m_ov = RunManifest(
        run_id="ov",
        dataset="tahoe",
        generation=GenerationConfig(top_k=64),
        perturbations=[PerturbationSpec(label="A", modality="raw", raw_text="x", generation=ov_rt)],
    )
    assert m_ov.effective_generation_for(m_ov.perturbations[0]).top_k is None

    req_omitted = CompletionRequest(prompt="hi")
    assert req_omitted.top_k is None

    no_usage_rec = ScreenResultRecord.model_validate(
        {"item_id": "x", "label": "X", "modality": "raw", "dataset": "tahoe", "cell_idx": 0, "status": "ok"}
    )
    assert no_usage_rec.prompt_tokens is None
    assert no_usage_rec.completion_tokens is None

    pf2_dir = tmp_path / "pf2"
    m_pf2 = RunManifest(
        run_id="pf2",
        dataset="tahoe",
        model_id="models/local-mlx-q8",
        asset_repo_id="google/cellgemma-e4b",
        perturbations=[
            PerturbationSpec(label="A", modality="raw", raw_text="a", generation=GenerationOverride(top_k=7)),
            PerturbationSpec(label="B", modality="raw", raw_text="b", generation=GenerationOverride(top_k=999)),
        ],
    )
    RunStore(pf2_dir).init(m_pf2)

    def _vllm_reject_999(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, content=b"")
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "models/local-mlx-q8", "owned_by": "vllm", "max_model_len": 12992}]},
            )
        if req.url.path == "/v1/completions":
            body = json.loads(req.content.decode("utf-8"))
            if body.get("top_k") == 999:
                return httpx.Response(400, text="Invalid top_k=999")
            return httpx.Response(200, json={"choices": [{"text": ""}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_vllm_reject_999)) as client:
        rep_pf2 = run_preflight(
            pf2_dir,
            server_url="http://127.0.0.1:8410",
            control_cells={0: cell},
            token_counter=lambda _s: 100,
            http_client=client,
        )
    assert rep_pf2.backend == "vllm"
    assert rep_pf2.passed is False  # Caught top_k=999 even though top_k=7 succeeded!
    assert rep_pf2.top_k_rejected is True
    assert rep_pf2.local_ram_gb == "unknown"  # Local vLLM MUST NOT emit MLX PLE unified-RAM advice!

    # Extra sign-off checks for the 9 micro-invariants:
    # (a) Legacy HEAD-serialized v1.1 manifest without item_id_user_supplied recomputes ID on cell_idx edit
    import hashlib as _hl

    legacy_spec_dict = {
        "label": "Vorinostat 1 uM",
        "modality": "small_molecule",
        "drug_name": "Vorinostat",
        "smiles": "CCO",
        "concentration": "1 uM",
        "components": [],
    }
    leg_h = _hl.sha256(json.dumps(legacy_spec_dict, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    legacy_spec_dict["item_id"] = f"vorinostat-1-um-{leg_h}"
    m_leg = RunManifest.model_validate(
        {"schema_version": "1.1", "run_id": "leg", "dataset": "tahoe", "cell_idx": 3, "perturbations": [legacy_spec_dict]}
    )
    assert m_leg.perturbations[0].item_id_user_supplied is False
    assert m_leg.perturbations[0].item_id.endswith(compute_condition_digest(m_leg, m_leg.perturbations[0])[:12])

    # (b) Mixed mode rejects null-control reuse when no expected control digest is known
    assert (
        store.load_latest_results(
            expected_fingerprints={"keep-slot": "fp-other"},
            expected_control_digests={},
            allow_mixed_provenance=True,
        )
        == {}
    )

    # (c) Fanner rejects control-pin mismatch before inference
    m_bad_pin = m_recov.model_copy(update={"control_pack_sha256": "deadbeef" * 8})
    bad_pin_dir = tmp_path / "bad-pin"
    RunStore(bad_pin_dir).init(m_bad_pin)
    with pytest.raises(ValueError, match="Control digest pin mismatch"):
        asyncio.run(
            AsyncScreenFanner(RunStore(bad_pin_dir), decoder=decoder, control_cells={0: cell}).run()
        )

    # (d) Explicit save_vectors(..., allow_overwrite=True) forbidden on v1.1
    with pytest.raises(ValueError, match="forbidden on schema v1.1"):
        imm_store.save_vectors(
            "item1", cell.genes, cell.ctrl_expr, cell.baseline, cell.baseline, cell.baseline - cell.ctrl_expr,
            allow_overwrite=True,
        )

    # (e) Full-history recovery works even when a newer error row masks the earlier exact-fp completion
    recov_store.append_result(
        rebuilt_rec.model_copy(update={"status": "error", "vector_file": None, "vector_sha256": None, "raw_text": "", "raw_completion_sha256": None})
    )
    (recov_dir / rebuilt_rec.vector_file).write_bytes(b"corrupt-again")  # type: ignore[arg-type]
    recov_store._atomic_write_text(recov_store.manifest_path, m_recov.model_dump_json(indent=2) + "\n")
    calls_before = http_calls
    assert asyncio.run(_run_recov()).completed == 1
    assert http_calls == calls_before  # Recovered from earlier history with ZERO HTTP calls!

    # (f) Custom HF repo model_id preserved by effective_asset_repo_id() when asset_repo_id is None
    m_custom_hf = RunManifest(run_id="chf", dataset="tahoe", model_id="my-org/custom-cellgemma")
    assert m_custom_hf.effective_asset_repo_id() == "my-org/custom-cellgemma"

    # (g) Local directory without decoders/ falls back to google/cellgemma-e4b
    local_q8 = tmp_path / "local-q8"
    local_q8.mkdir()
    m_local_q8 = RunManifest(run_id="lq8", dataset="tahoe", model_id=str(local_q8))
    assert m_local_q8.effective_asset_repo_id() == "google/cellgemma-e4b"

    # (h) Intel Darwin + probe_server=False does NOT emit MLX PLE unified-RAM recommendation
    with patch("cellscreen.preflight.platform.system", return_value="Darwin"), patch(
        "cellscreen.preflight.platform.machine", return_value="x86_64"
    ):
        rep_intel = run_preflight(
            pf2_dir,
            server_url="http://127.0.0.1:8410",
            probe_server=False,
            control_cells={0: cell},
            token_counter=lambda _s: 100,
        )
        assert rep_intel.local_ram_gb == "unknown"
        assert rep_intel.recommended_ple_recipe == "unknown"

    # (i) Legacy HEAD auto-IDs with 'A / B' multi-dash slug, Unicode label, and 2-component combo
    for raw_spec in (
        {"label": "A / B", "modality": "raw", "raw_text": "x", "components": []},
        {"label": "IFN-α / TNF", "modality": "raw", "raw_text": "y", "components": []},
        {
            "label": "Combo A + B",
            "modality": "combinatorial",
            "components": [
                {"modality": "crispr", "gene": "MYC"},
                {"modality": "crispr", "gene": "TP53"},
            ],
        },
    ):
        probe_spec = PerturbationSpec.model_validate(raw_spec)
        leg_id = probe_spec._legacy_head_auto_id()
        serialized = {**raw_spec, "item_id": leg_id}
        m_mig = RunManifest.model_validate(
            {"schema_version": "1.1", "run_id": "mig", "dataset": "tahoe", "cell_idx": 4, "perturbations": [serialized]}
        )
        assert m_mig.perturbations[0].item_id_user_supplied is False
        assert m_mig.perturbations[0].item_id.endswith(
            compute_condition_digest(m_mig, m_mig.perturbations[0])[:12]
        )

    # (j) Per-item control_digest matching actual while manifest.control_pack_sha256 conflicts MUST fail!
    conflict_spec = spec_keep.model_copy(update={"control_digest": cell.compute_digest()})
    m_pin_conflict = m_recov.model_copy(
        update={"control_pack_sha256": "11111111" * 8, "perturbations": [conflict_spec]}
    )
    pin_conflict_dir = tmp_path / "pin-conflict"
    RunStore(pin_conflict_dir).init(m_pin_conflict)
    with pytest.raises(ValueError, match="Control digest pin"):
        RunStore(pin_conflict_dir).resolve_expected_control_digests(m_pin_conflict)
    with pytest.raises(ValueError, match="Control digest pin"):
        asyncio.run(
            AsyncScreenFanner(RunStore(pin_conflict_dir), decoder=decoder, control_cells={0: cell}).run()
        )

    # (k) Config-only candidate with control_sha256=None rejected in mixed mode when expected_fingerprints is None
    null_ctrl_dir = tmp_path / "null-ctrl"
    m_nc = RunManifest(
        run_id="nc", dataset="tahoe", asset_repo_id="mock/synthetic-test", perturbations=[spec_keep]
    )
    st_nc = RunStore(null_ctrl_dir)
    st_nc.init(m_nc)
    nc_rel, nc_sha = st_nc.save_vectors_with_digest(
        "keep-slot", cell.genes, cell.ctrl_expr, cell.baseline, cell.baseline, cell.baseline - cell.ctrl_expr
    )
    st_nc.append_result(
        ScreenResultRecord(
            item_id="keep-slot", label="Keep", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", condition_sha256=compute_condition_digest(m_nc, spec_keep),
            config_fingerprint=compute_config_fingerprint(m_nc, spec_keep),
            execution_fingerprint="fp-nc", control_sha256=None, vector_file=nc_rel, vector_sha256=nc_sha,
        )
    )
    assert st_nc.load_latest_results(allow_mixed_provenance=True) == {}

    # (l) v1.0 offline recovery skips history rows with a known DIFFERENT execution_fingerprint
    v10_dir = tmp_path / "v10-fp-mismatch"
    m_v10 = RunManifest(
        schema_version="1.0", run_id="v10-fp", dataset="tahoe", asset_repo_id="mock/synthetic-test",
        perturbations=[spec_keep],
    )
    st_v10 = RunStore(v10_dir)
    st_v10.init(m_v10)
    st_v10.append_result(
        ScreenResultRecord(
            item_id="keep-slot", label="Keep", modality="raw", dataset="tahoe", cell_idx=0,
            status="ok", raw_text="+ISG15", raw_completion_sha256=_hl.sha256(b"+ISG15").hexdigest(),
            execution_fingerprint="b" * 64, vector_file="vectors/missing.npz",
        )
    )
    v10_http_calls = 0

    def _v10_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal v10_http_calls
        v10_http_calls += 1
        return httpx.Response(
            200,
            json={"model": "mock-m", "choices": [{"text": "+IFIT2", "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1}},
        )

    async def _run_v10() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_v10_handler)) as client:
            return await AsyncScreenFanner(st_v10, decoder=decoder, control_cells={0: cell}, http_client=client).run()

    assert asyncio.run(_run_v10()).completed == 1
    assert v10_http_calls == 1  # Did NOT silently recover a v1.0 row with a known mismatched fingerprint!



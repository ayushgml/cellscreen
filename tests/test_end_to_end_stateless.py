"""End-to-end tests for stateless server, async fanner, mid-task agent handoff, and HTML report."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from cellscreen.assets import ControlCellData
from cellscreen.decoder import ExpressionDecoder
from cellscreen.fanner import AsyncScreenFanner
from cellscreen.report import generate_report
from cellscreen.schemas import PerturbationComponent, PerturbationSpec, RunManifest
from cellscreen.server import MockCellGemmaEngine, create_app
from cellscreen.store import RunStore


def _make_test_decoder() -> ExpressionDecoder:
    rng = np.random.default_rng(7)
    d = 13
    weights = {
        "bn0.weight": np.ones(d, dtype=np.float32),
        "bn0.bias": np.zeros(d, dtype=np.float32),
        "bn0.running_mean": np.zeros(d, dtype=np.float32),
        "bn0.running_var": np.ones(d, dtype=np.float32),
        "mlp.1.weight": rng.normal(0, 0.3, size=(16, d)).astype(np.float32),
        "mlp.1.bias": np.zeros(16, dtype=np.float32),
        "mlp.3.weight": rng.normal(0, 0.3, size=(1, 16)).astype(np.float32),
        "mlp.3.bias": np.array([0.25], dtype=np.float32),
    }
    return ExpressionDecoder(12, [16], weights)


def _make_test_control_cell() -> ControlCellData:
    genes = [
        "CDKN1A", "GDF15", "HSPA1A", "DDIT3", "ATF3", "MYC",
        "TP53", "MKI67", "TOP2A", "CDK1", "CCNB1", "BIRC5",
        "FOS", "JUN", "EGR1", "STAT1", "ISG15", "IFIT1",
    ]
    ctrl = np.linspace(0.5, 4.0, len(genes), dtype=np.float32)
    delta = np.full(len(genes), 0.05, dtype=np.float32)
    baseline = np.maximum(0.0, ctrl + delta)
    return ControlCellData(
        dataset="tahoe",
        cell_idx=0,
        genes=genes,
        ctrl_expr=ctrl,
        mean_delta=delta,
        baseline=baseline,
        cell_metadata={"cell_line": "A549"},
    )


@pytest.mark.asyncio
async def test_stateless_server_endpoints() -> None:
    app = create_app(MockCellGemmaEngine("mock/cellgemma-e4b"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["backend"] == "mock"

        m = await client.get("/v1/models")
        assert m.status_code == 200
        assert m.json()["data"][0]["id"] == "mock/cellgemma-e4b"

        c = await client.post(
            "/v1/completions",
            json={
                "model": "mock/cellgemma-e4b",
                "prompt": "<bos><|turn>user\nSource: MYC TP53 CDKN1A\nTarget: <turn|>\n<|turn>model\n",
                "max_tokens": 128,
                "temperature": 0.7,
                "add_special_tokens": False,
            },
        )
        assert c.status_code == 200
        body = c.json()
        assert body["choices"][0]["text"]
        assert body["usage"]["completion_tokens"] > 0

        met = await client.get("/metrics")
        assert met.status_code == 200
        assert met.json()["requests_ok"] == 1


@pytest.mark.asyncio
async def test_stateless_mid_task_agent_handoff_and_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "handoff-demo"
    manifest = RunManifest(
        run_id="handoff-demo",
        title="Stateless Cross-Agent Screening Demo",
        notes="Verifies Agent A -> crash/pause -> Agent B resume -> HTML report.",
        dataset="tahoe",
        cell_idx=0,
        asset_repo_id="mock/synthetic-test",
        server_url="http://testserver",
        perturbations=[
            PerturbationSpec(
                label="Panobinostat 0.5 uM",
                modality="small_molecule",
                drug_name="Panobinostat",
                smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
                concentration="0.5 uM",
            ),
            PerturbationSpec(
                label="MYC knockdown",
                modality="crispr",
                gene="MYC",
            ),
            PerturbationSpec(
                label="IFNG cytokine",
                modality="cytokine",
                gene="IFNG",
            ),
            PerturbationSpec(
                label="MYC + TP53 dual knockdown",
                modality="combinatorial",
                components=[
                    PerturbationComponent(modality="crispr", gene="MYC"),
                    PerturbationComponent(modality="crispr", gene="TP53"),
                ],
            ),
        ],
    )

    store_agent_a = RunStore(run_dir)
    store_agent_a.init(manifest)

    app = create_app(MockCellGemmaEngine())
    transport = httpx.ASGITransport(app=app)
    kg = {
        "MYC": "MYC is a master transcriptional regulator of proliferation.",
        "TP53": "TP53 is a tumor suppressor gene activated by DNA damage.",
        "IFNG": "IFNG encodes interferon gamma activating JAK-STAT signaling.",
    }
    cell = _make_test_control_cell()
    decoder = _make_test_decoder()

    # --- Phase 1: Agent A (e.g. Claude Code) processes first 2 perturbations and stops ---
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        fanner_a = AsyncScreenFanner(
            store_agent_a,
            decoder=decoder,
            control_cells={0: cell},
            kg_sentences=kg,
            concurrency=2,
            http_client=client,
        )
        status_a = await fanner_a.run(limit=2)
        assert status_a.completed == 2
        assert status_a.pending == 2
        assert status_a.failed == 0
        assert not status_a.is_complete

    # Simulate an abrupt SIGKILL leaving a partial trailing JSON line in results.jsonl
    with store_agent_a.results_path.open("a", encoding="utf-8") as fh:
        fh.write('{"item_id": "corrupted-partial-line"')

    # --- Phase 2: Agent B (e.g. Codex or Antigravity) resumes purely from disk ---
    store_agent_b = RunStore(run_dir)
    assert store_agent_b.status().completed == 2
    assert store_agent_b.status().pending == 2

    # Fresh server instance proves zero server-side state dependency!
    app_restarted = create_app(MockCellGemmaEngine())
    transport_b = httpx.ASGITransport(app=app_restarted)
    async with httpx.AsyncClient(transport=transport_b, base_url="http://testserver") as client_b:
        fanner_b = AsyncScreenFanner(
            store_agent_b,
            decoder=decoder,
            control_cells={0: cell},
            kg_sentences=kg,
            concurrency=2,
            http_client=client_b,
        )
        status_b = await fanner_b.run()
        assert status_b.completed == 4
        assert status_b.pending == 0
        assert status_b.is_complete

        # Server only processed the 2 remaining items (zero duplicate work!)
        met_b = (await client_b.get("/metrics")).json()
        assert met_b["requests_ok"] == 2

    # Verify full float32 vectors exist on disk for every perturbation
    for spec in manifest.perturbations:
        vecs = store_agent_b.load_vectors(spec.item_id)
        assert set(vecs.keys()) == {"genes", "ctrl_expr", "baseline", "predicted_expr", "predicted_lfc"}
        assert vecs["predicted_lfc"].shape == (len(cell.genes),)

    # Verify handoff markdown
    handoff_md = store_agent_b.render_handoff_markdown()
    assert "4/4 completed" in handoff_md
    assert "Panobinostat 0.5 uM" in handoff_md

    # Verify interactive HTML report generation & Modern Web Guidance semantics
    report_path = generate_report(run_dir)
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert "Includes simulated predictions from the demo server." in html_text
    assert '<meta name="color-scheme" content="light dark">' in html_text
    assert "light-dark(" in html_text
    assert 'command="--sort"' in html_text
    assert 'aria-sort="descending"' in html_text
    assert "Panobinostat 0.5 uM" in html_text
    assert "MYC + TP53 dual knockdown" in html_text
    assert "volcano-container" in html_text
    assert "heatmap-container" in html_text


@pytest.mark.asyncio
async def test_completion_payload_stops_on_gemma4_token_ids(tmp_path: Path) -> None:
    """vLLM skips special tokens before matching `stop` strings, so `<turn|>` never matches
    there; the payload must also carry the model card's stop ids [<eos>=1, <turn|>=106]."""
    import json

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"text": "+A -B"}], "usage": {}})

    manifest = RunManifest(
        run_id="payload",
        dataset="tahoe",
        perturbations=[PerturbationSpec(label="MYC kd", modality="crispr", gene="MYC")],
    )
    fanner = AsyncScreenFanner(RunStore(tmp_path / "run"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await fanner._request_completion(client, "http://vm", manifest, "<bos>prompt")

    assert captured["stop_token_ids"] == [1, 106]
    assert captured["stop"] == ["<turn|>"]
    assert captured["add_special_tokens"] is False

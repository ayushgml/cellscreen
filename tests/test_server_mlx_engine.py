"""MLXEngine must load and generate on one thread (MLX streams are thread-local)."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")


def test_mlx_engine_loads_and_generates_on_the_same_thread(monkeypatch) -> None:
    import mlx_lm

    from cellscreen.server import CompletionRequest, MLXCellGemmaEngine

    threads: dict[str, int] = {}

    class FakeTok:
        eos_token_id = 1

        def convert_tokens_to_ids(self, token: str) -> int:
            return 106

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [2, 105, 7]

    def fake_load(path: str):
        threads["load"] = threading.get_ident()
        return object(), FakeTok()

    def fake_stream_generate(model, tokenizer, prompt, max_tokens, sampler):
        threads["generate"] = threading.get_ident()
        yield SimpleNamespace(
            text="+MYC -TP53",
            token=5,
            finish_reason="stop",
            prompt_tokens=len(prompt),
            generation_tokens=4,
            prompt_tps=1.0,
            generation_tps=1.0,
            peak_memory=0.1,
        )

    monkeypatch.setattr(mlx_lm, "load", fake_load)
    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)

    engine = MLXCellGemmaEngine("fake-model")
    # The server calls generate from asyncio.to_thread worker threads.
    gen = asyncio.run(asyncio.to_thread(engine.generate, CompletionRequest(prompt="<bos>x")))

    assert gen.text == "+MYC -TP53"
    assert threads["generate"] == threads["load"]

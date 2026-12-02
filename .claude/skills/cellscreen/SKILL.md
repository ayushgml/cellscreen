---
name: cellscreen
description: >-
  Run, resume, inspect and report CellGemma E4B in silico perturbation screens (drugs, CRISPR
  knockdowns, cytokines, combinations) with CellScreen, on Apple MLX or a vLLM GPU server.
  Use when the user wants to start or resume a screen, quantize or serve the model, check run
  progress, rebuild report.html, or take over a run another agent started.
---

# CellScreen

All screen state lives in `runs/<run_id>/` (`manifest.json`, append-only `results.jsonl`,
`vectors/*.npz`, `report.html`). Any agent can pick up a run at any point.

## 1. Check disk and the server first

```bash
uv run cellscreen status runs/<run_id> --json
uv run cellscreen health --json        # CellScreen's MLX or mock server
curl -s localhost:8410/v1/models       # a vLLM server
```

## 2. Make sure a model server is running on port 8410

- **Apple Silicon:** quantize once, then serve.
  ```bash
  uv run cellscreen quantize --output models/cellgemma-e4b-q8 --recipe ple_q8   # 16 GB Macs
  uv run cellscreen serve --model models/cellgemma-e4b-q8 --port 8410
  ```
  Use `--recipe ple_bf16` on 24 GB or more. Never use `uniform` for real screens.
- **NVIDIA GPU:** run vLLM with the flags in `docs/guide.md`.
- **Dry run with no model:** `uv run cellscreen serve --mock --port 8410`.

## 3. Create or resume the run

```bash
uv run cellscreen init runs/<run_id> --from <spec.json>
uv run cellscreen run runs/<run_id> --timeout 1800            # resumes; finished items are skipped
uv run cellscreen run runs/<run_id> --limit 3 --timeout 1800  # quick pilot
uv run cellscreen run runs/<run_id> --retry-errors --timeout 1800
```

Each perturbation generates 8,192 tokens and takes minutes, so always pass `--timeout 1800`.
Pick the decoder (`dataset`) that matches the assay: `uv run cellscreen list-decoders`.

## 4. Report and hand off

```bash
uv run cellscreen report runs/<run_id>
uv run cellscreen handoff runs/<run_id> --write
```

## Rules

- Never edit `results.jsonl` by hand.
- Never change the CellGemma preamble or the Gemma 4 turn wrapper.
- Done means `status --json` shows `pending == 0` and `failed == 0`, or the remaining failures
  are reported to the user with their errors.
- Perturbation schemas and the decoder list: `.agents/skills/cellscreen/references/reference.md`.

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
uv run cellscreen health --json        # works for MLX, mock, and vLLM servers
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

## 3. Create, preflight, or resume the run

```bash
uv run cellscreen init runs/<run_id> --from <spec.json>
uv run cellscreen preflight runs/<run_id> --max-model-len 12992
uv run cellscreen run runs/<run_id>                  # resumes; finished items are skipped
uv run cellscreen run runs/<run_id> --limit 3        # quick pilot
uv run cellscreen run runs/<run_id> --retry-errors
```

Optional custom controls import: `uv run cellscreen controls import <file> --dataset <ds> --output controls_pack.json` and pass `--controls-file controls_pack.json` to `init`.

Each perturbation generates up to 8,192 tokens and takes minutes (`--timeout` defaults to `1800` s;
raise it if needed). Pick the decoder (`dataset`) that matches the assay:
`uv run cellscreen list-decoders`.

## 4. Downstream CPU analysis, report, and handoff

```bash
uv run cellscreen match --signature <sig.json> runs/<run_id>
uv run cellscreen eval runs/<tahoe> runs/<sciplex> --truth <truth.json> --train <train.json>
uv run cellscreen evidence compare runs/<run_id> --evidence reference.json
uv run cellscreen eval runs/<run_id> --measured-h5ad measured.h5ad --mapping mapping.json
uv run cellscreen export-h5ad runs/<run_id> --output runs/<run_id>/screen.h5ad
uv run cellscreen expand-panel runs/<base> --out runs/<panel> --cell-indices 0,1 --seeds 0,1,2,3,4 --temperature 0.7 --preflight
uv run cellscreen stability runs/<panel> --json
uv run cellscreen epistasis runs/<run_id> --json
uv run cellscreen triage runs/<short> --full-run runs/<full> --measured-json <meas.json>
uv run cellscreen plate runs/<run_id> --format 96-well --seed 42
uv run cellscreen report runs/<run_id>
uv run cellscreen handoff runs/<run_id> --write
```

## Rules

- Never edit `results.jsonl` by hand.
- Never change the CellGemma preamble or the Gemma 4 turn wrapper.
- Done means `status --json` shows `pending == 0` and `failed == 0`, or the remaining failures
  are reported to the user with their errors.
- Perturbation schemas and the decoder list: `.agents/skills/cellscreen/references/reference.md`.

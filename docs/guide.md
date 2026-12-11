# CellScreen guide

This guide covers installing CellScreen, choosing where to run the model, writing a screen,
reading the results, and fixing the problems you are most likely to hit.

[Run a demo](../README.md#run-a-demo) · [Choose a cancer research workflow](research-workflows.md) ·
[Get started with a coding agent](agent-quickstart.md)

## How it works

CellScreen runs the two-stage CellGemma pipeline from the
[model card](https://huggingface.co/google/cellgemma-e4b):

1. **Stage 1, the language model.** For each perturbation, CellScreen builds the exact prompt
   the model was trained on: the fixed preamble, the perturbation description, the top 1,000
   genes of a control cell (`Source:`), and the top 1,000 genes of the dataset-wide mean
   prediction (`Mean Global prediction:`). CellGemma answers with a ranked list of residual
   genes, `+GENE` for up and `-GENE` for down.
2. **Stage 2, the decoder.** A small dataset-specific `ExpressionDecoder` (plain NumPy, no
   PyTorch) turns that ranked list plus the control cell into a full predicted expression
   vector and log-fold changes (LFC) for every gene.

The model runs behind an OpenAI-compatible `/v1/completions` endpoint. That endpoint can be
CellScreen's own Apple MLX server or a vLLM server on an NVIDIA GPU; the rest of the pipeline
is the same either way.

## Install

Install the published package:

```bash
# uv (recommended)
uv tool install cellscreen

# pip
pip install cellscreen

# Homebrew (macOS)
brew install ayushgml/tap/cellscreen
```

Or install from a local git checkout for development:

```bash
git clone https://github.com/ayushgml/cellscreen.git
cd cellscreen
uv sync --extra dev
```

On Apple Silicon macOS (`arm64`) this installs MLX automatically. On Linux or Intel Macs, MLX
is skipped and you point CellScreen at a vLLM server instead for model predictions.

From a checkout, use `uv run cellscreen`. If you installed the published package, use
`cellscreen` directly. [Try the workflow with simulated results](../README.md#run-a-demo)

## Choose where to run the model

| | Apple Silicon Mac (MLX) | NVIDIA GPU (vLLM) |
| --- | --- | --- |
| Weights | Quantized on your Mac with `cellscreen quantize` | Original bf16 weights (15.5 GB) |
| Memory | `ple_q8`: 5.9 GB checkpoint, 7.2 GB peak | 24 GB GPU or more (an L4 works) |
| Measured speed | ~430 s per perturbation on an M4 | ~520 s per perturbation on an L4 |
| Best for | Small panels, private data, no cloud | Larger panels, many requests at once |

Every perturbation generates the full 8,192-token budget recommended by the model card, so
time per perturbation is roughly `8,192 / tokens per second`.

## Run on an Apple Silicon Mac

### 1. Quantize the model once

```bash
# 16 GB Macs
uv run cellscreen quantize --output models/cellgemma-e4b-q8 --recipe ple_q8

# 24 GB or more
uv run cellscreen quantize --output models/cellgemma-e4b-bf16ple --recipe ple_bf16
```

Gemma 4 E4B gives every layer its own large Per-Layer Embedding (PLE) table. Squeezing those
tables to 4 bits degrades the model, so both recipes quantize attention and MLP weights to
4-bit and keep the PLE and token embeddings at higher precision:

| Recipe | PLE and embeddings | Checkpoint size |
| --- | --- | --- |
| `ple_q8` | 8-bit | 5.9 GB |
| `ple_bf16` | bf16 (unquantized) | about 9.8 GB |
| `uniform` | 4-bit | about 4.3 GB, not recommended |

The first run downloads 15.6 GB of weights from Hugging Face. Conversion runs on the CPU on
purpose: GPU conversion can hit the macOS GPU watchdog when weights are read from an external
or network drive.

### 2. Start the server

```bash
uv run cellscreen serve --model models/cellgemma-e4b-q8 --port 8410
```

Use the checkpoint path you saved in step 1. Leave the server running in this terminal.
It handles one request at a time, so extra `--concurrency` only queues requests.

### 3. Run a screen

In a second terminal, check that the server is ready and start the bundled drug panel.

```bash
uv run cellscreen health
uv run cellscreen init runs/tahoe-pilot --example tahoe
uv run cellscreen run runs/tahoe-pilot
```

Open `runs/tahoe-pilot/report.html` in a browser.
`--timeout` is the per-request limit in seconds (default `1800`). Raise it if a perturbation
takes longer on your machine, or requests will time out and retry.

## Run on an NVIDIA GPU with vLLM

`cellscreen run` talks to any OpenAI-compatible server, so on a GPU you serve the original
weights with [vLLM](https://docs.vllm.ai) and run the same commands.

```bash
pip install vllm

vllm serve google/cellgemma-e4b \
  --served-model-name google/cellgemma-e4b \
  --max-model-len 12992 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --enforce-eager \
  --port 8410
```

Leave the server running and open a second terminal for the screen commands.

```bash
cellscreen health
cellscreen init runs/tahoe-pilot --example tahoe
cellscreen run runs/tahoe-pilot --concurrency 2
```

These flags were needed to fit a 24 GB L4. The bf16 weights take 14.6 GB, and vLLM's defaults
(hundreds of parallel sequences, a 16K context, compiled CUDA graphs) reserve the rest before
any cache is left for generation. With the flags above the L4 holds about 109,000 cached
tokens, enough for 8 requests at once. Tahoe prompts are about 4,150 tokens, so
`--max-model-len 12992` leaves room for the 8,192 generated tokens. On a 40 GB or larger GPU
you can drop `--enforce-eager` and raise `--max-model-len` and `--max-num-seqs`.

`cellscreen health` works against vLLM too (falling back to `/v1/models` when `/metrics` is
Prometheus text instead of JSON).

### Google Colab without a browser

The [Colab CLI](https://github.com/googlecolab/google-colab-cli) can rent a GPU from the
terminal:

```bash
uv tool install google-colab-cli
colab usage                                # first run signs you in once
colab new -s cellscreen --gpu L4
tar -czf cellscreen.tgz --exclude=.venv --exclude=runs --exclude=models .
colab upload -s cellscreen cellscreen.tgz /content/cellscreen.tgz
colab ssh -s cellscreen -- 'mkdir -p /content/cellscreen && tar -xzf /content/cellscreen.tgz -C /content/cellscreen'
colab ssh -s cellscreen -- 'pip install vllm && pip install -e /content/cellscreen'
# start `vllm serve ...` in the background on the VM, then run the screen there
colab download -s cellscreen /content/tahoe-pilot.tgz tahoe-pilot.tgz
colab stop -s cellscreen                   # stop paying for the VM
```

Colab has no port forwarding, so run the whole screen on the VM and download the run
directory when it finishes. A 4-perturbation pilot on an L4, including setup, used about
2.4 compute units.

## Write a screen

A screen is a JSON file. The bundled [`examples/`](../examples) cover drugs and CRISPR.

```json
{
  "run_id": "my-screen",
  "title": "My screen",
  "dataset": "tahoe",
  "cell_idx": 0,
  "perturbations": [
    {
      "label": "Vorinostat 1.0 uM",
      "modality": "small_molecule",
      "drug_name": "Vorinostat",
      "smiles": "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
      "concentration": "1.0 uM"
    },
    { "label": "MYC knockdown", "modality": "crispr", "gene": "MYC" }
  ]
}
```

- `dataset` picks the Stage-2 decoder, and with it the control cells. Pick the one that matches
  your assay; decoders do not transfer across assays with different normalization.
- `cell_idx` selects a control row within that dataset. For a different line, check the row's
  identity in the dataset's control metadata or pass a same-assay control pack to `init`
  with `--controls-file`. [Import controls](#translational-oncology--validation-workflows-cpu)
- CRISPR and cytokine perturbations need only the gene symbol. CellScreen fills in the gene's
  knowledge-graph sentence from the model's `kg_sentences.json`.
- `combinatorial` perturbations list `components`, each written the same way as a single
  perturbation.

| Modality | Decoders |
| --- | --- |
| Small molecules | `tahoe`, `l1000`, `emeraldbay`, `sciplex` |
| CRISPR | `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc`, `norman` |
| Cytokines | `parse`, `dong` |
| Clinical cohorts | `tisch` |

Run `uv run cellscreen list-decoders` for descriptions. Full schemas for every modality are in
[`.agents/skills/cellscreen/references/reference.md`](../.agents/skills/cellscreen/references/reference.md).

## Run, resume and retry

```bash
uv run cellscreen run runs/<id> --limit 3        # pilot the first 3 pending items
uv run cellscreen run runs/<id>                  # resume; finished items are skipped
uv run cellscreen run runs/<id> --retry-errors   # also retry items that failed
uv run cellscreen status runs/<id>               # progress and top genes, read from disk
```

A run directory holds its whole state, so you can stop at any point, restart the server, move
the folder to another machine, or hand it to another coding agent, and `run` carries on where
it stopped.

## Read the results

```text
runs/<id>/
├── manifest.json         # the screen spec, with condition item_id and execution policy
├── controls_pack.json    # optional portable same-assay controls pack + measured-feature mask
├── results.jsonl         # one line per finished perturbation, appended as they complete
├── vectors/*.npz         # immutable per-execution predicted expression, baseline, ctrl & LFC arrays
├── analysis.json         # linearly decomposable program scores, Szalai covariates & contrasts
├── telemetry.json        # boundary-separated server lock-wait, service & HTTP attempt timings
├── plate_plan.json       # optional CPU 96/24-well randomized validation plate plan
├── plate_map.csv         # paired RFC-4180 formula-safe well layout (shared layout_sha256)
├── shortlist.json        # optional Stage-1 triage shortlist / Endpoint 5 calibration output
├── report.html           # offline interactive report (full NPZ contrasts + Decision Dossier)
└── HANDOFF.md            # optional summary for another agent (cellscreen handoff --write)
```

Each line of `results.jsonl` records the raw model output, parsed up/down genes, execution
fingerprint, vector SHA-256, `finish_reason`, `at_token_cap`, token counts, and separated
queue/service timings.

`report.html` works offline. It includes `p - b` / `p - c` / `b - c` contrast toggles backed
directly by `vectors/*.npz`, bounded within-sign rank percentiles, linearly decomposable cancer
programs with Szalai death/proliferation scatter plots, an embedded Wet-Lab Decision Dossier
when `plate_plan.json` is present, a sortable table, and formula-safe CSV/JSON export.

## Translational oncology & validation workflows (CPU)

All downstream analysis commands run purely on CPU from saved run folders:

```bash
# 1. Check tokenizer context limits (e.g. 4,800 input limit on 24 GB L4) before running
uv run cellscreen preflight runs/<id> --max-model-len 12992

# 2. Import custom same-assay controls (.h5ad / CSV / JSON / Parquet) into a portable pack
uv run cellscreen controls import my_controls.h5ad --dataset sciplex --output controls_pack.json
uv run cellscreen init runs/<id> --from panel.json --controls-file controls_pack.json --allow-unvalidated-reference

# 3. Reverse an external disease/resistance signature across runs (zero LLM calls)
uv run cellscreen match --signature resistance.json runs/<id>

# 4. Evaluate held-out predictions against identity, mean-shift, and training-only Ridge
uv run cellscreen eval runs/<tahoe> runs/<sciplex> --truth truth.json --train train.json

# Compare a run against a pinned public evidence pack or matched lab AnnData.
uv run cellscreen evidence compare runs/<id> --evidence reference.json
uv run cellscreen eval runs/<id> --measured-h5ad measured.h5ad --mapping mapping.json

# 5. Export AnnData .h5ad for scanpy / pertpy / cell-eval2 (requires `uv sync --extra anndata`)
uv run cellscreen export-h5ad runs/<id> --output runs/<id>/screen.h5ad

# 6. Multi-context/seed panels, stability, signed epistasis, triage, and 24/96-well plates
uv run cellscreen expand-panel runs/<base> --out runs/<panel> --cell-indices 0,1 --seeds 0,1,2,3,4 --temperature 0.7 --preflight
uv run cellscreen stability runs/<panel> --json
uv run cellscreen epistasis runs/<combo_run> --output runs/<combo_run>/epistasis.json
uv run cellscreen triage runs/<short_2048> --full-run runs/<full_8192> --measured-json measured.json
uv run cellscreen plate runs/<id> --format 96-well --seed 42
```

## Use with coding agents

The [agent quickstart](agent-quickstart.md) shows how to load the bundled skill in Claude Code,
Codex, or Antigravity and gives copyable prompts for demos, research, and resuming a run.

## Troubleshooting

**`kIOGPUCommandBufferCallbackErrorTimeout` while quantizing.** macOS stopped a GPU job that
waited too long on disk or swapped memory. Current versions convert on the CPU, which avoids
it; update and run `quantize` again with `--force`.

**`Output directory already exists` from `quantize`.** Pass `--force` to replace it.

**Requests time out and retry.** Raise `--timeout` on `cellscreen run`. A full 8,192-token
answer takes several minutes on most hardware.

**vLLM fails with `No available memory for the cache blocks`.** Use the flags in the vLLM
section: lower `--max-num-seqs`, `--max-num-batched-tokens` and `--max-model-len`, and add
`--enforce-eager` on 24 GB cards.

**vLLM rejects a request as longer than the context.** The prompt plus 8,192 generated tokens
must fit in `--max-model-len`. Raise it on a larger GPU.

## Limits

CellGemma predictions are statistical hypotheses for research. Validate them experimentally;
they are not for clinical decisions.

For input formats and Scanpy and Bioconductor workflows, see the [measured evidence guide](measured-evidence.md).

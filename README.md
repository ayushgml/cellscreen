<p align="center">
  <img src="https://raw.githubusercontent.com/ayushgml/cellscreen/main/assets/logo.svg" width="112" alt="CellScreen logo">
</p>

<h1 align="center">CellScreen</h1>

<p align="center">
  Predict how drugs and gene changes affect cancer cells, and explore measurements from public studies.
</p>

<p align="center">
  <a href="https://pypi.org/project/cellscreen/"><img alt="PyPI" src="https://img.shields.io/pypi/v/cellscreen?color=2F5BD3"></a>
  <a href="https://github.com/ayushgml/cellscreen/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-2F5BD3"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-2F5BD3">
  <img alt="Backends: MLX and vLLM" src="https://img.shields.io/badge/backends-MLX%20%7C%20vLLM-7A8AA0">
</p>

CellScreen helps researchers decide what to test next. Start with a lab-grown cell line and
a drug or gene to study. You can predict which genes change activity with CellGemma E4B,
check what public studies measured, and open the results as an interactive report in your browser.

## Start here

### Tell your coding agent which cancer you want to study

Open this repo in Claude Code, Codex, or Antigravity and tell the agent which cancer you want
to study. With the CellScreen skill loaded, you can start with a single line:

> Lung cancer.

Replace lung cancer with the cancer you’re curious about. The agent can show you which cells
researchers have studied and help you choose a first question. Pick **Guided** for one choice
at a time, **Autopilot** to have the agent run a first study, or **Run it myself** to
do it yourself. You can start with “Lung cancer. Autopilot.” to let the agent make the choices.

The first study uses real measurements from lab-grown cancer cells. It runs locally with no
GPU, model weights, or files to download after setup. [See the cancer and cell-line choices](docs/agent-quickstart.md#name-a-cancer)

| I want to… | Start with |
| --- | --- |
| See what CellScreen does | [Run the lung cancer or leukemia demo](#run-a-demo) |
| Study a particular cancer, drug, or drug pair | [Choose a cell line and a research workflow](docs/research-workflows.md) |
| Have Codex, Claude Code, or Antigravity run it for me | [Set up the skill and copy a prompt](docs/agent-quickstart.md) |

## Run a demo

The `tahoe` demo shows four drug conditions in A549 lung cancer cells. The `k562` demo
shows three gene-knockdown conditions in K562 leukemia cells. Both use simulated results
to show how the reports work and run without downloading the CellGemma model weights.
The first run fetches the supporting decoder and reference files from Hugging Face.

With `uv` installed, run `uv tool install cellscreen`. If you cloned this repository instead,
open terminals in the checkout and replace `cellscreen` with `uv run cellscreen` in the commands below.

1. Start the demo server in one terminal and leave it running.

   ```bash
   cellscreen serve --mock --port 8410
   ```

2. Open a second terminal and run either demo or both.

   ```bash
   cellscreen init runs/lung-demo --example tahoe
   cellscreen run runs/lung-demo
   ```

   ```bash
   cellscreen init runs/leukemia-demo --example k562
   cellscreen run runs/leukemia-demo
   ```

3. Open `runs/lung-demo/report.html` or `runs/leukemia-demo/report.html` in a browser.
   Pick a condition from the dropdown, then look for **Top Upregulated** and **Top Downregulated**
   to see which genes are shown as increasing or decreasing. The lung demo should show four
   completed conditions and the leukemia demo should show three.
   Stop the demo server with Ctrl+C when you finish.

<p align="center">
  <img src="assets/report-preview.png" width="860" alt="CellScreen report for a four-drug pilot screen showing top genes and a heatmap across treatments">
</p>

Ready for a research run? [Compare public measurements on a CPU](docs/research-workflows.md#choose-what-you-want-to-learn) or
[set up CellGemma on Apple Silicon](docs/guide.md#run-on-an-apple-silicon-mac) or an [NVIDIA GPU](docs/guide.md#run-on-an-nvidia-gpu-with-vllm).

## Features

- **Runs where you are.** Use Apple MLX on an Apple Silicon Mac (16 GB is enough), or point
  it at a vLLM server on an NVIDIA GPU, including a Google Colab VM driven from the terminal.
- **Faithful to the model card.** Prompts use CellGemma's exact preamble, section order and
  Gemma 4 turn format, and the 13 pretrained Stage-2 decoders reconstruct full expression and
  LFC vectors in plain NumPy.
- **Quantization that keeps the model intact.** `cellscreen quantize` compresses attention and
  MLP weights to 4-bit but keeps Gemma 4's Per-Layer Embeddings at 8-bit or bf16.
- **Resumable by design.** All state lives in the run folder. Stop, restart, move machines or
  switch coding agents, and `cellscreen run` picks up where it stopped.
- **An offline report.** One self-contained HTML file with full-vector NPZ contrasts (`p - b`,
  `p - c`, `b - c`), bounded within-sign rank percentiles, linearly decomposable cancer programs
  and Szalai death/proliferation plots, an embedded Wet-Lab Decision Dossier, a sortable table,
  and formula-safe CSV/JSON export.
- **Translational oncology toolkit (CPU).** Run tokenizer preflight (`preflight`), import
  portable same-assay controls (`controls import`), match external resistance signatures
  (`match`), benchmark against identity/mean-shift/Ridge (`eval`), export `.h5ad` (`export-h5ad`),
  calibrate short-cap triage (`triage`), expand multi-context/multi-seed panels (`expand-panel`),
  evaluate sampling stability (`stability`) and signed prior-corrected epistasis (`epistasis`),
  and design randomized 24/96-well validation plates (`plate`).
- **Compare with measured RNA.** Match predictions to local Tahoe and sci-Plex
  references or import your own treated and vehicle-control AnnData. The offline
  report links both comparisons to their source and includes gene-direction and
  baseline scores. [Measured evidence guide](docs/measured-evidence.md)
- **Compare drugs across cell lines.** Plot observed PRISM and GDSC2 viability
  with DepMap mutation and dependency context. Search local LINCS references
  for similar RNA responses and see the genes behind each match.
  [Drug response and LINCS guide](docs/drug-response.md)
- **Check drug pairs and plate results.** Compare measured EmeraldBay and
  NCI ALMANAC pairs with their exact-dose single arms, then import your
  own plate-reader measurements into a saved screen.
  [Combination and plate reader guide](docs/combinations-and-plates.md)
- **Agent skills included.** Run `cellscreen install-skills` to install bundled skills for
  Claude Code, Codex and Antigravity without cloning the repo.

## Install

```bash
# uv (recommended)
uv tool install cellscreen

# pip
pip install cellscreen

# Optional extras for AnnData .h5ad export or Parquet/.h5ad controls ingestion
pip install "cellscreen[anndata]"
pip install "cellscreen[ingest]"

# Homebrew (macOS)
brew install ayushgml/tap/cellscreen
```

For a checkout, see [development setup](#development). For coding agents, see the
[agent quickstart](docs/agent-quickstart.md).

## Measured performance

Each perturbation generates up to the 8,192 tokens the model card recommends.

| Setup | Model | Time per perturbation | Memory |
| --- | --- | --- | --- |
| Apple M4, 16 GB, MLX | `ple_q8` checkpoint (5.9 GB) | 360–430 s (43 s when stopping early) | 7.2 GB peak |
| NVIDIA L4, 24 GB, vLLM | bf16 original | about 520 s; 4 in 17 min at concurrency 2 | 14.6 GB weights |

The 8-bit Mac checkpoint tracks the full-precision model closely across all four pilot drugs:
same-drug predicted log-fold changes correlate at `r = 0.74–0.92` (mean `0.85`) across 19,720
genes against the bf16 GPU run, compared to `0.21–0.51` between different drugs.

## Documentation

- [Guide](docs/guide.md) for installing, choosing hardware, writing screens, reading results, and troubleshooting
- [Perturbation schemas and decoders](https://github.com/ayushgml/cellscreen/blob/main/.agents/skills/cellscreen/references/reference.md)
- [Agent contract](https://github.com/ayushgml/cellscreen/blob/main/AGENTS.md): how coding agents should work with run folders
- [Changelog](https://github.com/ayushgml/cellscreen/blob/main/CHANGELOG.md)

## Commands

| Command | What it does |
| --- | --- |
| `cellscreen quantize` | Convert CellGemma to a PLE-safe MLX checkpoint |
| `cellscreen serve` | Start the local MLX server (`--mock` for a model-free dry run) |
| `cellscreen health` | Check a local MLX or vLLM server and its status |
| `cellscreen list-decoders` | List the 13 Stage-2 decoders |
| `cellscreen learn` | Pick a cancer and explore bundled measurements from published studies |
| `cellscreen examples` | List or inspect bundled example screen JSONs (`tahoe`, `k562`) |
| `cellscreen init` | Create a run folder from `--from <file>` or `--example <name>` (with optional `--controls-file`) |
| `cellscreen preflight` | Tokenizer-only context-limit, wire-compatibility, and PLE RAM check before inference |
| `cellscreen run` | Run or resume pending perturbations and refresh the report |
| `cellscreen status` | Show progress, integrity audit, and top genes from disk |
| `cellscreen report` | Rebuild `report.html` (including Decision Dossier if `plate_plan.json` exists) |
| `cellscreen controls import` | Import `.h5ad`/CSV/JSON/Parquet controls into a portable `controls_pack.json` |
| `cellscreen match` | Zero-LLM signature reversal (`sRGES`/linear) across runs with Szalai viability flags |
| `cellscreen evidence import` | Pin local Tahoe and sci-Plex measurements for comparison |
| `cellscreen evidence compare` | Match a saved run to public RNA measurements and refresh its report |
| `cellscreen response` | Compare measured dose–viability data across cell lines |
| `cellscreen lincs import` | Prepare local LINCS RNA signatures for `cellscreen match` |
| `cellscreen combinations` | Compare measured drug pairs with their single-drug arms |
| `cellscreen eval` | Evaluate measured AnnData or run the held-out JSON benchmark |
| `cellscreen export-h5ad` | Export validated vectors and layers to AnnData `.h5ad` (`[anndata]` extra) |
| `cellscreen triage` | Export Stage-1 `shortlist.json` or run stratified short-cap (`2048` vs `8192`) calibration |
| `cellscreen expand-panel` | Expand a manifest across control cell indices and/or sampling seeds |
| `cellscreen stability` | Evaluate K=5 sampling stability at T=0.7 per frozen backend/checkpoint/control |
| `cellscreen epistasis` | Compute signed prior-corrected epistasis `Delta - (c - b)` and Norman split eval |
| `cellscreen plate` | Build randomized 96-well or 24-well validation layouts (`plate_plan.json` + `plate_map.csv`) |
| `cellscreen plate-read` | Add a lab's plate-reader CSV to a saved run report |
| `cellscreen handoff` | Write a short summary for another agent |
| `cellscreen install-skills` | Install bundled skills for Claude Code, Codex, and Antigravity |

## Development

```bash
git clone https://github.com/ayushgml/cellscreen.git
cd cellscreen
uv sync --extra dev
uv run pytest
uv run ruff check src tests
```

Contributions are welcome. Open an issue to discuss larger changes first.

## License and attribution

CellScreen is licensed under the [Apache License 2.0](https://github.com/ayushgml/cellscreen/blob/main/LICENSE). It downloads CellGemma E4B and
its decoders from [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b), which
Google publishes under Apache 2.0; no model weights are included in this repository.
CellScreen is an independent project, not affiliated with or endorsed by Google or Google
DeepMind.

CellGemma predictions are statistical hypotheses for research use. Validate them
experimentally; they are not intended for clinical diagnosis or patient care.

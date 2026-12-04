<p align="center">
  <img src="https://raw.githubusercontent.com/ayushgml/cellscreen/main/assets/logo.svg" width="112" alt="CellScreen logo">
</p>

<h1 align="center">CellScreen</h1>

<p align="center">
  Run in silico perturbation screens with
  <a href="https://huggingface.co/google/cellgemma-e4b">CellGemma E4B</a>
  on your own Mac or on any NVIDIA GPU.
</p>

<p align="center">
  <a href="https://pypi.org/project/cellscreen/"><img alt="PyPI" src="https://img.shields.io/pypi/v/cellscreen?color=2F5BD3"></a>
  <a href="https://github.com/ayushgml/cellscreen/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-2F5BD3"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-2F5BD3">
  <img alt="Backends: MLX and vLLM" src="https://img.shields.io/badge/backends-MLX%20%7C%20vLLM-7A8AA0">
</p>

You describe a panel of perturbations in a JSON file: drugs, CRISPR knockdowns, cytokines or
combinations of them. CellScreen asks CellGemma how a cell's transcriptome responds to each
one, decodes the answer into predicted expression and log-fold changes for every gene, and
writes everything to a folder you can resume, share or open as an interactive report.

<p align="center">
  <img src="https://raw.githubusercontent.com/ayushgml/cellscreen/main/assets/report-preview.png" width="860" alt="CellScreen report for a four-drug pilot screen: summary figures, a rank-salience plot, top up- and down-regulated genes, and a cross-perturbation heatmap">
</p>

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

Or try it immediately with zero setup using the bundled mock backend and example panel:

```bash
cellscreen serve --mock --port 8410 &
cellscreen init runs/demo --example tahoe
cellscreen run runs/demo
open runs/demo/report.html
```

Install the bundled coding-agent skills (Claude Code, Codex, Antigravity) globally:

```bash
cellscreen install-skills
```

### On an Apple Silicon Mac

```bash
cellscreen quantize --output models/cellgemma-e4b-q8 --recipe ple_q8   # once, 15.6 GB download
cellscreen serve --model models/cellgemma-e4b-q8 --port 8410
cellscreen init runs/tahoe-pilot --example tahoe
cellscreen run runs/tahoe-pilot
open runs/tahoe-pilot/report.html
```

Use `--recipe ple_bf16` instead if your Mac has 24 GB or more.

### On an NVIDIA GPU

```bash
pip install vllm cellscreen
vllm serve google/cellgemma-e4b --served-model-name google/cellgemma-e4b \
  --max-model-len 12992 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 --enforce-eager --port 8410
cellscreen init runs/tahoe-pilot --example tahoe
cellscreen run runs/tahoe-pilot --concurrency 2
```

These flags fit a 24 GB L4. The [guide](https://github.com/ayushgml/cellscreen/blob/main/docs/guide.md#run-on-an-nvidia-gpu-with-vllm)
explains them and shows how to run on Google Colab without opening a browser.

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

- [Guide](https://github.com/ayushgml/cellscreen/blob/main/docs/guide.md): installing, choosing hardware, writing screens, reading results, troubleshooting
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
| `cellscreen eval` | Evaluate measured AnnData or run the held-out JSON benchmark |
| `cellscreen export-h5ad` | Export validated vectors and layers to AnnData `.h5ad` (`[anndata]` extra) |
| `cellscreen triage` | Export Stage-1 `shortlist.json` or run stratified short-cap (`2048` vs `8192`) calibration |
| `cellscreen expand-panel` | Expand a manifest across control cell indices and/or sampling seeds |
| `cellscreen stability` | Evaluate K=5 sampling stability at T=0.7 per frozen backend/checkpoint/control |
| `cellscreen epistasis` | Compute signed prior-corrected epistasis `Delta - (c - b)` and Norman split eval |
| `cellscreen plate` | Build randomized 96-well or 24-well validation layouts (`plate_plan.json` + `plate_map.csv`) |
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

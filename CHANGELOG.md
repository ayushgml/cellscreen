# Changelog

All notable changes to CellScreen are documented in this file.

## [0.6.0] — 2026-12-11

- Start with a cancer name in your coding agent. Choose Guided, Autopilot, or Run it myself.
- Explore 48 real RNA measurements across six cancers and eight cell lines offline with `cellscreen learn`. Follow-ups preserve the cell line, study, dose, and exposure.
- Identify simulated predictions in HTML reports. Evidence previews count the verified comparisons on display and flag missing or changed results.
- Improve handling of measured genes, LINCS compound identity, ambiguous GDSC plate controls, NCI ALMANAC fields, and plate-reader files.

[Student quickstart](docs/agent-quickstart.md) · [Data and methods](examples/first-study/README.md)

## [0.5.0] — 2026-12-05

- Compare measured drug combinations with both exact-dose single agents
  using local EmeraldBay and NCI ALMANAC data.
- Import long or grid plate-reader CSVs against verified saved layouts.
  Show control quality, technical replicate agreement and candidate
  readouts in the run report.
- Verify the combination and plate workflows across several cancer models.
  [Validation results](docs/validation-v0.5.0.md)

## [0.4.0] — 2026-12-04

- Compare observed PRISM and GDSC2 dose responses across cell lines with
  DepMap mutation and CRISPR dependency annotations. Export offline HTML,
  CSV dose points, and JSON with source checksums.
- Match a saved prediction to measured LINCS drug signatures. Display
  rank correlation and contributing landmark genes for each hit.
- Validate the new workflows across multiple drugs, cell lines, and cancers.
  [Validation results](docs/validation-v0.4.0.md)

## [0.3.0] — 2026-12-04

- Import pinned Tahoe and sci-Plex RNA-response references and compare them with
  saved predictions by drug, cell line, concentration, and exposure.
- Validate local measured AnnData against predictions, using paired vehicle
  controls and assay-specific pseudobulk normalization. Report gene direction,
  rank agreement, and baseline comparisons.
- Include measured evidence and lab measurements in offline HTML reports.
  Keep full per-gene results and source provenance in run-folder sidecars.
- Add Scanpy and Bioconductor examples for importing lab data and opening prediction exports.
- Publish measured comparisons for 36 CellGemma conditions across six drugs,
  eight cell lines, and six cancer types. [Validation results](docs/validation-v0.3.0.md)

## [0.2.0] — 2026-12-04

Major translational oncology, integrity, and offline analysis upgrade over `0.1.0`.

### Added
- **Upstream Parity, Replay Integrity & Linear Cancer Programs:**
  - Unified NPZ vector validation across `status`, `run`, `analyze`, `report`, and downstream tools (`p - c == (p - b) + (b - c)` within `1e-6`).
  - Upstream-matching prompt sorting (`upstream_parity` vs `legacy_v1`), repeat-preserving parsing (`upstream_repeats` vs `legacy_dedup_v1`), explicit collision policies (`first_occurrence`, `drop_ambiguous`, `legacy_last_write`), and dataset-aware CRISPR direction (`Gene activation:` for `norman` CRISPRa).
  - Fixed-universe linearly decomposable cancer programs (`HALLMARK_INTERFERON_ALPHA_RESPONSE`, `HALLMARK_APOPTOSIS`, `HALLMARK_G2M_CHECKPOINT`) with Szalai death/proliferation scatter plots and overlap-excluded ($T \setminus D$) sensitivity checks.
  - Full-vector Python-side `report.html` with `p - b` / `p - c` / `b - c` contrast toggles, bounded within-sign rank percentiles, explicit cell missingness states, and multi-context `(cell_idx, cell_line, seed)` row labels.
- **Execution Identity, Immutable Storage, Preflight & Telemetry:**
  - Condition `item_id` separated from `execution_fingerprint` so hybrid Mac (MLX) ↔ GPU (vLLM) resume preserves item identity without overwriting prior NPZ publications.
  - Per-item `seed` and `generation` overrides wired end-to-end into `/v1/completions` and `results.jsonl`.
  - Tokenizer-only `cellscreen preflight` checking context limits (e.g., 4,800-token L4 boundary), wire compatibility (`--no-top-k`, `--served-model-name`), and local PLE RAM guidance.
  - Boundary-separated `telemetry.json` separating native server `gpu_lock` wait, engine service time, and per-HTTP-attempt timings, plus deterministic full-weight `checkpoint_sha256` hashing on MLX checkpoints.
- **Signature Reversal, `.h5ad` Export, Eval, Priors & Portable Controls:**
  - Two-pass bounded-memory `cellscreen match` implementing Chen et al. (2017) `sRGES` + linear reversal with Szalai viability flags.
  - `cellscreen export-h5ad` (`[anndata]` extra) exporting validated `X`, 6 expression/contrast/mask layers, and control/perturbation metadata for `scanpy`, `pertpy`, and `cell-eval2`.
  - `cellscreen eval` held-out benchmark mode comparing predictions against identity ($p=c$), mean-shift ($p=b$), and a disjoint training-only Ridge baseline.
  - Auditable Phase A prior loaders (`HGNCResolver`, GMT parser, `DepMap24Q4Store` with `CVCL`–`ACH` crosswalk).
  - `cellscreen controls import` (`[ingest]` extra for `.h5ad`/Parquet) importing same-assay controls into portable `controls_pack.json` packs with measured-feature masks, plus offline dose-response grouping and matched-context contrast.
- **Triage Calibration, Multi-Context Panels/Stability, Signed Epistasis & CPU Plates:**
  - `cellscreen triage` writing atomic `shortlist.json` sidecars and calibrating `2048` vs `8192` short-cap triage stratified by `early_stop` vs `at_cap`.
  - `cellscreen expand-panel` expanding manifests across cell indices and seeds while distinguishing technical cell profiles from independent biological units, plus `cellscreen stability` evaluating $K=5$ sampling stability at $T=0.7$ per frozen configuration.
  - `cellscreen epistasis` computing signed prior-corrected combination contrast $\Delta - (c - b) = r_{AB} - r_A - r_B$, pre-average per-arm zero-floor flags, per-arm `at_token_cap` / `finish_reason` flags, 3-arm replicate SE, and Norman `seen1`/`seen2` split evaluation.
  - `cellscreen plate` designing randomized 96-well (36 perimeter PBS + controls + 25×2 reps) and 24-well (9×2 reps) validation layouts (`plate_plan.json`, Unicode-NFKC formula-safe `plate_map.csv` with shared `layout_sha256`, and embedded `report.html` Wet-Lab Decision Dossier), plus reproducible pilot benchmark runner `scripts/benchmark_plate_pilot.py`.

### Fixed
- Eliminated 52/96 false-zero heatmap cells and negative salience values in `report.html`.
- Fixed dual-sign `+G`/`-G` silent last-write overwrite in `ExpressionDecoder.reconstruct`.
- Fixed `norman` CRISPRa prompts emitting `Gene knockdown:` instead of `Gene activation:`.
- Fixed concurrent `init --overwrite` locking and protected active controls packs from outer/nested run clobbering.

## [0.1.0] — 2026-12-02

Initial open-source release of CellScreen.

### Added
- **PLE-safe Apple MLX quantizer (`cellscreen quantize`)** with `ple_q8` (for 16 GB Macs) and
  `ple_bf16` (for 24 GB+ Macs) recipes, executing conversion on CPU to avoid macOS Metal GPU
  watchdogs on external/swapped volumes.
- **Stateless local MLX inference server (`cellscreen serve`)** exposing OpenAI-compatible
  `/v1/completions`, `/v1/models`, `/health`, and `/metrics`, running model load and generation
  on a dedicated MLX thread, plus a `--mock` backend for zero-download dry runs.
- **Exact CellGemma E4B two-stage pipeline:** verbatim model-card prompt formatting for small
  molecules, CRISPR knockdowns, cytokines, clinical treatments, and combinatorial perturbations
  (with `stop_token_ids` for vLLM compatibility) plus pure-NumPy Stage-2 `ExpressionDecoder`
  reconstruction for all 13 pretrained decoders.
- **Stateless run store & async fanner (`cellscreen init`, `run`, `status`, `handoff`)** using
  `manifest.json` + fsync-flushed append-only `results.jsonl` + `vectors/*.npz` + OS advisory
  locking for seamless pause/resume across machines and coding agents.
- **Offline interactive HTML report (`cellscreen report`)** with rank-salience volcano plot,
  cross-perturbation LFC heatmap, sortable/filterable candidate table, dark-mode toggle,
  escaped DOM rendering, and CSV/JSON export.
- **vLLM & OpenAI-compatible server health fallback** in `cellscreen health` and 1,800 s
  default per-request timeout.
- **Bundled package ergonomics:** `cellscreen examples`, `cellscreen init --example tahoe|k562`,
  and `cellscreen install-skills` for Claude Code, Codex, and Antigravity.

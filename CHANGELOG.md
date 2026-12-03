# Changelog

All notable changes to CellScreen are documented in this file.

## [Unreleased]

### Added
- **Gate 1 — Replay Integrity, Upstream Parity & Linear Cancer Programs:** Unified NPZ vector
  validation (`p - c == (p - b) + (b - c)` within `1e-6`), upstream prompt sort & repeat-parse
  parity modes, collision policy (`first_occurrence` / `drop_ambiguous` / `legacy_last_write`),
  dataset-aware CRISPR direction (`Gene activation:` for `norman`), fixed-universe linearly
  decomposable cancer programs (`HALLMARK_INTERFERON_ALPHA_RESPONSE`, `HALLMARK_APOPTOSIS`,
  `HALLMARK_G2M_CHECKPOINT`) with Szalai death/proliferation scatter plots, and full-vector
  Python-side `report.html` with `p - b` / `p - c` / `b - c` contrast toggles and bounded
  within-sign rank percentiles.
- **Gate 2 — Execution Identity, Immutable Storage, Preflight & Telemetry:** Condition `item_id`
  separated from `execution_fingerprint` for hybrid MLX/vLLM resume, immutable per-publication
  vector paths, end-to-end per-item seed/generation overrides, tokenizer-only `cellscreen preflight`,
  conditional `--no-top-k` / `--served-model-name`, and boundary-separated server `gpu_lock` wait
  vs service vs HTTP attempt telemetry (`telemetry.json`).
- **Gate 3 — Signature Reversal, `.h5ad` Export, Eval, Phase A Priors & Portable Controls:**
  Two-pass streaming `cellscreen match` (Chen et al. 2017 `sRGES` + linear reversal + Szalai
  viability flags), AnnData `.h5ad` export (`cellscreen export-h5ad`), Section 4A Endpoint 2
  held-out evaluator (`cellscreen eval`), auditable Phase A priors (`HGNCResolver`, GMT parser,
  `DepMap24Q4Store`), portable `controls_pack.json` ingestion (`cellscreen controls import`) with
  measured-feature masks and Endpoint 1 `sciplex` qualification, plus offline dose-response and
  matched-context transcriptional contrast.
- **Gate 4 — Short-Cap Triage Gate, Multi-Context Panels/Stability, Signed Epistasis & CPU Plates:**
  Stratified Endpoint 5 triage calibration (`cellscreen triage`, `shortlist.json`), panel/seed
  expansion (`cellscreen expand-panel`) distinguishing technical cell indices from biological units,
  Endpoint 3 sampling stability (`cellscreen stability`) with full checkpoint SHA-256 hashing,
  signed prior-corrected epistasis `Delta - (c - b)` + 3-arm uncertainty + Endpoint 4 Norman split
  evaluator (`cellscreen epistasis`), CPU 24/96-well plate layout selector (`cellscreen plate`,
  `plate_plan.json`, Unicode-NFKC formula-safe `plate_map.csv`, embedded `report.html` Decision
  Dossier), and reproducible Endpoint 6 pilot benchmark (`scripts/benchmark_plate_pilot.py`).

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

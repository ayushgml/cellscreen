# Changelog

All notable changes to CellScreen are documented in this file.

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

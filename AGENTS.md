# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Antigravity and others) working in this
repository or driving CellScreen screens.

## Ground rules

1. **The run folder is the only state.** Each screen lives in `runs/<run_id>/`
   (`manifest.json`, append-only `results.jsonl`, `vectors/*.npz`, `report.html`). Never infer
   progress from the conversation. Check disk and the server first:
   ```bash
   uv run cellscreen status runs/<run_id> --json
   uv run cellscreen health --json
   ```
2. **Resume, don't restart.** `uv run cellscreen run runs/<run_id>` skips finished items and
   holds an OS file lock while it runs. Never edit `results.jsonl` by hand.
3. **Keep the prompt exact.** Do not change `CELLGEMMA_PREAMBLE` or the Gemma 4 turn wrapper
   (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`, tokenized with `add_special_tokens=False`).
4. **Quantize PLE-safely.** Use `--recipe ple_q8` on 16 GB Macs and `ple_bf16` on 24 GB or
   more. Never use `uniform` for real screens.
5. **Allow for long requests.** Every perturbation generates up to 8,192 tokens, which takes
   minutes. `cellscreen run` defaults to `--timeout 1800`; raise it further on slower hardware.
6. **Verify changes.** Run `uv run pytest` and `uv run ruff check src tests` after code edits.

## Backends

- **Apple Silicon:** `uv run cellscreen serve --model <checkpoint> --port 8410`, one request at
  a time.
- **NVIDIA GPU:** a vLLM server on port 8410; see `docs/guide.md` for flags that fit a 24 GB
  card. `cellscreen health` works against both CellScreen's server and vLLM (falling back to
  `/v1/models`).
- **Dry run:** `uv run cellscreen serve --mock --port 8410`.

## Skills

- Claude Code: `.claude/skills/cellscreen/SKILL.md`
- Codex and Antigravity: `.agents/skills/cellscreen/SKILL.md`
- Install them globally with `./scripts/install_skills.sh`.

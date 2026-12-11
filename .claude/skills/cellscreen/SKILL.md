---
name: cellscreen
description: >-
  Use when a user names a cancer they want to study, wants a first research project with public
  cancer cell data, or asks to start, resume, inspect, validate, or report a CellScreen drug,
  CRISPR, cytokine, or combination screen. Also use for CellGemma quantization and serving.
---

# CellScreen

## When someone gives a cancer name

Start here if they want to explore a cancer or are new to cell-line research. The bundled
`learn` command reads real published measurements. It needs a CPU and the base CellScreen
install. It needs neither a model server nor a data download. From the checkout, prefix the
commands below with `uv run`. Outside it, use the `cellscreen` executable. If the executable
is missing or lacks `learn`, open the current CellScreen checkout from
<https://github.com/ayushgml/cellscreen> in the workspace. If Python setup is unavailable,
read `examples/first-study/measurements.csv` and its source notes in that checkout.

1. **Get the cancer and mode.** If they have already named a cancer, start from it. Otherwise,
   run `cellscreen learn` and offer the available cancers. At the first unresolved decision,
   offer **Guided**, **Autopilot**, or **Run it myself**. Use the agent’s multiple-choice
   picker where available or a short numbered list. Skip choices the user has already made.
   - **Guided** asks one question at a time for major research decisions. Wait for each answer
     and run the selected steps. Ask about the cell line first, then the research question.
     Put the recommended choice first and explain each briefly.
   - **Autopilot (YOLO)** accepts “just do it”, “autopilot”, or “YOLO”. Choose a supported
     starting point and execute it using available permissions. Report what you picked and why.
     Keep the investigation on the student's chosen cancer or subtype. Use the permissions
     already available and free research tools.
   - **Run it myself** gives one copyable command at a time, explains what it will show,
     and waits for the student’s result before suggesting the next step.
2. **Match the cancer to a cell line.** A cell line is a set of cells from a tumor that scientists
   can grow in a lab. Use `cellscreen learn` to list the bundled lines and show a short menu for
   the named cancer. Offer a comparison when the lines share a study and conditions. Explain
   when options come from separate studies, as with BT-474 and MCF7 for breast cancer. For an
   unsupported cancer or subtype, look up exact cell lines and measured coverage in the public
   data source before suggesting options. Explain missing coverage and leave other cancer
   types as a clearly labeled practice choice.
3. **Pick a question with data behind it.** Start with “Did RNA from DUSP6 go up or down after
   trametinib?” To choose a different question, offer one verified alternative, such as changing
   the drug within the same study or looking for measured cell survival with `cellscreen response`.
   Explain which option needs source files. Avoid asking a beginner to pick a dose or gene from
   scratch. For autopilot, use the bundled question and compare the same-study cell lines when
   available. For breast cancer without a line preference, start with BT-474. Run the command
   for the user's selected cancer and line, for example:

   ```bash
   cellscreen learn --cancer lung
   cellscreen learn --cancer breast --cell-line MCF7
   ```

4. **Explain the evidence.** Say which cells, drug, comparison, and study produced the numbers.
   Describe one result in plain English and give a source link. Distinguish measured RNA, cell
   survival, and model predictions. Keep different study conditions separate. Explain what
   would need repeating or measuring next, and give one follow-up with available data. For example,
   if the first leukemia result shows no change in DUSP6, try `--gene EGR1` in the same cells.
   Cell-line studies can suggest what to test next. A treatment claim for people requires
   clinical evidence.

For follow-up work, base the choices on the student’s question and the source coverage.
Use `response` for measured viability by dose, `combinations` for measured drug pairs, and
`evidence compare` to check an existing prediction against measured RNA. The repo’s
`docs/research-workflows.md` links to source files and runnable commands. For a school project,
save the exact question, command, source, result, and one limitation in a short research note.

## When someone already has a screen or wants model predictions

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
- Perturbation schemas and the decoder list: `references/reference.md` in the installed skill folder, or `.agents/skills/cellscreen/references/reference.md` in the checkout.

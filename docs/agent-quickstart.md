# Run CellScreen with a coding agent

## Name a cancer

Open Codex, Claude Code, or Antigravity in a folder where you want to work. Start with this prompt
and name your cancer:

> Use CellScreen from https://github.com/ayushgml/cellscreen. I want to study lung cancer.

If the repo is already open, “Use the CellScreen skill” is enough to point the agent to it.
If you have a specific subtype, name it so the agent can check whether a cell line is a match.

| What you choose | What the agent does |
| --- | --- |
| **Guided** | Offers choices one at a time for the cell line and first question, then runs what you pick. |
| **Autopilot (YOLO)** | Picks a starting point, runs it, and tells you what it found and why it picked that route. |
| **Run it myself** | Shows one command at a time and helps you read each result. |

For example, “I want to study breast cancer. Autopilot.” is enough to start. Add “Show me the
commands and wait between steps” if you want to do the work yourself.

## See what you can study today

A **cell line** is a group of cells scientists can grow in the lab. These are the ones with
measurements bundled in the first lesson.

| Cancer | Example cell lines | Source |
| --- | --- | --- |
| Lung | A549, NCI-H460 | Tahoe-100M |
| Breast | BT-474, MCF7 | Tahoe-100M for BT-474, sci-Plex 3 for MCF7 |
| Colorectal | HT-29 | Tahoe-100M |
| Pancreatic | PANC-1 | Tahoe-100M |
| Melanoma | SK-MEL-2 | Tahoe-100M |
| Leukemia | K562 | sci-Plex 3 |

The first question is simple. **After giving these cells a drug, did they make more or less
RNA from one gene?** For lung cancer, you can compare A549 and NCI-H460 after the same treatment.
Changing just the drug or just the gene gives you a follow-up you can run right away.
[Where the measurements came from](../examples/first-study/README.md)

From the checkout, you or the agent can run the lesson on a CPU. Omit `--cancer` to see choices.

```bash
uv run cellscreen learn
uv run cellscreen learn --cancer lung
uv run cellscreen learn --cancer lung --drug paclitaxel
```

The data describe lab-grown cells. They help generate questions to test next. Finding out if a
treatment helps people takes clinical evidence. [Choose a different research workflow](research-workflows.md)

## Set up the skill outside the repo

If the agent needs help loading the repo skill, point it to the [Codex and Antigravity skill](../.agents/skills/cellscreen/SKILL.md)
or the [Claude Code skill](../.claude/skills/cellscreen/SKILL.md).

If you are working outside the checkout, install CellScreen and the skill for your agent.
Run the first line and whichever of the next lines you need.

```bash
uv tool install cellscreen
cellscreen install-skills --agent codex
cellscreen install-skills --agent claude
cellscreen install-skills --agent antigravity
```

To upgrade a global uv installation, run `uv tool upgrade cellscreen`. Preview skill destinations
with `cellscreen install-skills --dry-run`. To replace the installed copy for one agent, run
`cellscreen install-skills --agent codex --force` (or choose `claude` or `antigravity`).
This overwrites that agent’s installed skill directory, including any local customizations.

Open a new agent chat and say **“Use the CellScreen skill.”** If you installed the package
outside a checkout, tell the agent to call `cellscreen` directly. From the checkout it can use
`uv run cellscreen`.

## Try a demo

> Use the CellScreen skill. Run the bundled A549 lung cancer drug demo and the K562 leukemia
> gene-knockdown demo with the mock server. Keep each in a new run folder, give me both HTML
> report paths, and show me where to read which genes went up or down. Use simulated results
> so I can learn the workflow without downloading model weights.

## Start from a cancer and drug

> Use the CellScreen skill. I’m studying trametinib in colorectal cancer cells. Start with
> HT-29 and check for public measured RNA at 0.05 µM after 24 hours. Tell me what matched,
> what source it came from, and whether viability data exists for this drug and line. Use CPU
> workflows first and keep the RNA and viability results separate.

## Work with my own data

> Use the CellScreen skill. My AnnData file is at `data/my-experiment.h5ad` and my saved
> screen is in `runs/my-screen`. Check which columns describe the cell line, drug, dose,
> exposure time, preparation, and vehicle controls. Compare the matched conditions, update
> the HTML report, and list any conditions that could not be compared.

## Resume an existing screen

> Use the CellScreen skill. Resume `runs/my-screen`. Check progress and server health first,
> keep results that are already complete, and give me the report path and final counts for
> completed, pending, and failed conditions.

Replace the example paths and conditions with your own. For a new research screen, include your
cell line, drug or gene, dose and exposure if known, available data, and the output you want.
[Choose a research workflow](research-workflows.md)

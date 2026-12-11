# CellScreen v0.6.0 release validation

## First study

The installed wheel reproduced all 48 bundled measurements across six cancers, eight cell lines, three drugs, and three genes. Each check selected the cell line, drug, and gene, then compared the displayed direction, signed value, dose, and exposure with the bundled CSV. The source archive installation also reproduced the K562 zero-change example. [Sources and calculation methods](../examples/first-study/README.md)

## Agent walkthroughs on macOS

| Client | Live check | Outcome |
| --- | --- | --- |
| Codex CLI 0.174.0 | Breast cancer, Autopilot | Ran the measured BT-474 trametinib lesson and followed up with EGR1 in the same experiment. |
| Claude Code 2.1.341 | Lung cancer, Guided | Read the checkout skill and data with read-only tools, offered A549, NCI-H460, or a matched comparison, then waited for a choice. |
| Claude Code 2.1.341 | Leukemia, Run it myself | Read the refreshed installed skill, gave the learner `cellscreen learn --cancer leukemia`, and waited for output. |
| Antigravity CLI 1.5.25 | Leukemia, Run it myself | The account reached its individual quota before returning an answer. Live behavior is unverified. |

## Packages and report compatibility

- The full local suite passed 99 tests. In a clean clone, 97 passed and two checks requiring local historical runs or model assets skipped. Ruff passed.
- Upgraded a disposable public v0.5.0 installation to the candidate wheel, replaced the Claude skill in a temporary configuration directory, and regenerated an existing plate report from a copy of its saved run.
- The simulated A549 drug demo completed four conditions. The simulated K562 gene-knockdown demo completed three. Both HTML reports displayed the simulated prediction notice.
- The evidence regression fixture has 404 scored comparisons. The report preview showed 300, then 297 after a displayed condition disappeared.
- An acute myeloid leukemia request returned a missing-subtype message with the available starter cancers.

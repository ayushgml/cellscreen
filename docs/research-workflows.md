# Start a cancer research workflow

Start with **a cell line, a drug or gene, and something you want to measure**. For example,
“Which genes change in HT-29 colorectal cancer cells after 24 hours of 0.05 µM trametinib?”
The cancer type helps you choose a cell line. Each result applies to the cell line and conditions studied.

If you are starting with a cancer name, the agent can walk you through those choices using
bundled measurements. [Start a first study](agent-quickstart.md#name-a-cancer)

## Pick a cell line

These are examples from the CellScreen demos and published-data checks. The linked validation
table gives the drug, dose, and dataset for each RNA comparison.

| If you study… | Example cell lines | Starting point |
| --- | --- | --- |
| Lung cancer | A549, NCI-H460 | Try the A549 demo. Tahoe RNA comparisons cover both lines. |
| Breast cancer | BT-474, MCF7 | Check BT-474 in Tahoe or MCF7 in sci-Plex. |
| Colorectal cancer | HT-29 | Check HT-29 in Tahoe. |
| Pancreatic cancer | PANC-1 | Check PANC-1 in Tahoe. |
| Melanoma | SK-MEL-2 | Check SK-MEL-2 in Tahoe. |
| Leukemia | K562 | Try the gene-knockdown demo or check drug RNA responses in sci-Plex. |

[Run a demo](../README.md#run-a-demo) · [See tested RNA conditions](validation-v0.3.0.md#condition-results)

## Choose what you want to learn

| Question | What you get | Where to start |
| --- | --- | --- |
| What might a drug or gene knockdown change? | Predicted RNA changes for each gene, with a report you can compare with measurements. | [Build your own screen](#build-your-own-screen) |
| How did cells actually respond to a drug? | Measured viability at each tested dose from PRISM or GDSC2, with optional DepMap mutation and gene dependency data. | [Plot observed dose responses](drug-response.md#compare-viability-across-cell-lines) |
| Does the predicted RNA response agree with a measured one? | A comparison with matched Tahoe, sci-Plex, or lab RNA data, including agreement on which genes went up or down. | [Attach measured RNA](measured-evidence.md) |
| Which published treatments produce a similar RNA response? | A list of similar LINCS signatures and the genes contributing to each match. | [Search LINCS signatures](drug-response.md#find-similar-rna-responses-in-lincs) |
| How did two drugs perform together? | Measured growth for the pair and each drug alone at the same doses, where available in EmeraldBay or NCI ALMANAC. | [Compare a drug pair](combinations-and-plates.md#compare-measured-drug-pairs) |
| How do I add my lab's plate readings? | Raw well readings and a summary by condition in your existing report. | [Import a plate-reader CSV](combinations-and-plates.md#add-results-to-a-saved-plate) |

The public-data commands work locally on a CPU using the source files linked in the guides.
Coverage varies by study. Check the cell line, treatment, dose, and exposure time before comparing
results. RNA tells you which genes change activity. Viability and growth are separate measurements.

## Build your own screen

1. Start with a bundled screen file that matches the kind of experiment you want.

   ```bash
   cellscreen examples --show tahoe > my-drug-screen.json
   cellscreen examples --show k562 > my-gene-screen.json
   ```

2. Edit your copy. For a drug, set the name, chemical structure (`smiles`), and concentration.
   For a gene knockdown, set the gene symbol. If you plan to match measured RNA, record the
   known exposure time as `metadata.exposure_hours` for each condition. Use the control cell
   for your intended line and assay. To change lines, verify the selected `cell_idx` in the
   matching assay or import controls for your line. [Screen fields and controls](guide.md#write-a-screen)

3. Start a CellGemma server on [Apple Silicon](guide.md#run-on-an-apple-silicon-mac) or
   [NVIDIA](guide.md#run-on-an-nvidia-gpu-with-vllm). Then initialize a new run folder from your
   file. Try one condition first so you can check the result before running the rest.

   ```bash
   cellscreen init runs/my-drug-screen --from my-drug-screen.json
   cellscreen run runs/my-drug-screen --limit 1
   cellscreen status runs/my-drug-screen
   ```

4. Open `runs/my-drug-screen/report.html`. Check the cell line and treatment, then look at which
   genes went up or down. If you have matching measured RNA, attach it and check the comparison
   before choosing which predictions to follow up. Run `cellscreen run runs/my-drug-screen`
   to finish the remaining conditions. [How to read the report](guide.md#read-the-results)

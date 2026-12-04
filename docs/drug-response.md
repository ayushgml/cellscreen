# Compare measured drug responses

CellScreen can plot measured viability by dose across cancer cell lines, then
show DepMap mutation calls and CRISPR gene effects beside the curves. It can
also compare the predicted RNA response from a saved screen with public LINCS
signatures. Both commands run locally on the CPU.

## Compare viability across cell lines

Download the PRISM 20Q2 secondary-screen replicate-collapsed log-fold-change
matrix and companion treatment-info CSV. Download the GDSC2 8.4 raw-well CSV
and the screened-compounds CSV. Get `Model.csv`, `OmicsSomaticMutations.csv`
and `CRISPRGeneEffect.csv` from the same DepMap release. Use the original
source terms and citations for each download.
[PRISM 20Q2](https://doi.org/10.6084/m9.figshare.20564034.v1) ·
[GDSC 8.4](https://ftp.sanger.ac.uk/pub/project/cancerrxgene/releases/release-8.4/) ·
[DepMap 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1)

```bash
cellscreen response --drug trametinib --drug paclitaxel \
  --cell-line A549 --cell-line MCF7 --cell-line HT-29 \
  --prism-matrix prism-repurposing-20q2-secondary-screen-replicate-collapsed-logfold-change.csv \
  --prism-treatments prism-repurposing-20q2-secondary-screen-replicate-collapsed-treatment-info.csv \
  --prism-release 20Q2 \
  --gdsc-wells GDSC2_public_raw_data_24Jul22.csv \
  --gdsc-compounds screened_compounds_rel_8.4.csv --gdsc-release 8.4 \
  --models Model.csv --depmap-release 24Q4 \
  --mutations OmicsSomaticMutations.csv --gene-effects CRISPRGeneEffect.csv \
  --gene BRAF --gene KRAS --gene MAP2K1 --gene TP53 \
  --html response.html --csv response.csv --output response.json
```

Either viability dataset can be used on its own. Open the offline HTML in a
browser. Import the observed dose-point CSV into R with `read.csv()` or Python
with `pandas.read_csv()`. The JSON includes source-file checksums, condition
metadata and the DepMap annotations. Mutation and gene-effect inputs are
optional. Provide gene symbols when loading either. Blank gene-effect entries
mean a value was unavailable. A blank variant list means the supplied file
contained no matching calls.

- **PRISM.** Convert each available log2 fold change to relative viability
  using `2 ** log2_fold_change`. Keep compound IDs and screen IDs, and omit
  model rows marked as failing STR authentication. The input does not carry
  a per-point replicate count or exposure duration, so these are unknown.
- **GDSC2.** Use single-agent library wells, normalized by the median blank
  and DMSO control on the same plate. Take the median within each plate and
  weight plates equally at each dose. Preserve the raw assay duration and
  compound IDs. Sanger reports 72 hours of drug exposure in its GDSC2 protocol.
  The raw duration field is described separately in the validation note.
  Exclude plates with missing or invalid controls and keep the count in
  JSON. The report plots observed points. The assay documentation describes
  Sanger's fitted IC50 and AUC as a separate analysis.
  [Sanger drug sensitivity documentation](https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/)
- **DepMap.** Join PRISM by ACH model ID and GDSC by Sanger model or COSMIC ID.
  Keep ambiguous joins unannotated. Gene effects are Chronos CRISPR scores
  in the specified cell line. They provide context alongside the drug response.

The inputs retain their own usage terms. Keep downloaded data and derived
local results outside the package. Follow Sanger's noncommercial data usage
policy when working with its data.
[Sanger data usage policy](https://depmap.sanger.ac.uk/documentation/data-usage-policy/)

## Find similar RNA responses in LINCS

Download a SigCom LINCS chemical signature metadata result and the matching
Level 5 characteristic-direction TSV files. Save the metadata as the JSON
array returned by SigCom. Keep the original filenames from each entry's
`meta.filename`. Use the GEO gene annotation table to select directly
measured landmark genes.
[SigCom LINCS data retrieval example](https://maayanlab.github.io/dex-benchmark/L1000_data/Retrieving_L1000_Data.html) ·
[GEO landmark annotations](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92742)

```bash
cellscreen lincs import metadata.json --profiles signatures \
  --landmarks GSE92742_Broad_LINCS_gene_info.txt.gz \
  --release 'SigCom LINCS Chemical Perturbations 2021' --output lincs.json

run_dir=runs/tahoe-pilot
item_id='paste-item-id-here'
cellscreen match "$run_dir" --lincs lincs.json --item-id "$item_id" \
  --same-cell-line --output lincs-matches.json
```

Find the saved treatment's item ID in `manifest.json`. The LINCS mode scores
the predicted-minus-control vector against measured signatures with Spearman
rank correlation. All candidates use one shared landmark gene set. The table
shows a signature's cell line, dose, exposure and strongest contributing
genes. The JSON adds each gene's predicted change, measured LINCS coefficient,
and signed contribution to the correlation. Positive correlations indicate
similar rank order, and negative values indicate opposite rank order.

Use `--same-cell-line` for a focused comparison. By default the results
can include other cell lines and identify whether each hit shares the query
line. The query compound is excluded. Results rank signatures within the
imported reference. The import records the SHA-256 of each downloaded TSV
and flags whether it agrees with the checksum in the source metadata.

The preexisting `cellscreen match --signature` workflow continues to rank
directional reversal across saved runs.

The release notes show actual coverage and scores from the public-data demos.
[v0.4.0 validation results](validation-v0.4.0.md)

# Compare combinations and import plate results

The combination command compares public measured responses. The plate reader
command adds a lab's own measurements to a saved screen. Both work locally.

## Compare measured drug pairs

Download EmeraldBay's `summary_statistics.parquet`. Add
`cell_line_metadata.parquet` to show and filter by source cell-line names.
The Parquet importer uses the optional `cellscreen[ingest]` package extra.
[EmeraldBay dataset](https://huggingface.co/datasets/tahoebio/EmeraldBay)

```bash
cellscreen combinations summary_statistics.parquet --source emerald-bay \
  --release 752eb8f0d68765fe554194b6c003dfb782ad661d \
  --drug-a Gemcitabine --drug-b Paclitaxel --cell-metadata cell_line_metadata.parquet \
  --cell-line A549 --cell-line HT-29 --cell-line PANC-1 \
  --html emerald.html --csv emerald.csv --output emerald.json
```

For NCI ALMANAC, download the original `ComboDrugGrowth_Nov2017.zip` or use
its CSV. Specify NSC numbers, or give names and download the official names
table with `--compound-names`. Use the dataset's original cell-line names.
[NCI ALMANAC downloads](https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/338237347/NCI-ALMANAC)

```bash
cellscreen combinations ComboDrugGrowth_Nov2017.zip --source nci-almanac \
  --release Nov2017 --drug-a NSC:125973 --drug-b NSC:681239 \
  --cell-line A549/ATCC --cell-line MCF7 --cell-line HT29 \
  --html almanac.html --csv almanac.csv --output almanac.json
```

The report shows the observed pair and each exact-dose single arm. Empty
single-arm cells indicate missing measurements at that dose and context.
CellScreen matches the same cell line in EmeraldBay. For NCI ALMANAC it also
matches the screener, study, date, plate, and compound sample. Molar doses
are converted to µM. NCI mass doses stay in µg/mL.

EmeraldBay reports its five-day growth-rate readout. NCI ALMANAC reports percent growth
with time-zero correction, plus published expected growth and ComboScore
when available. The difference from the best measured single arm is a
descriptive difference on the source scale. Negative values denote lower
growth. Row counts give the number of observations aggregated from the
file. CSV opens in a spreadsheet, R or Python. JSON preserves the source
checksums and context.

## Add results to a saved plate

Generate a layout with `cellscreen plate` and keep the paired
`plate_plan.json` and `plate_map.csv` in the run folder. Export a single
channel from your plate reader as a long two-column CSV or as a pure CSV
matrix with row letters and numbered columns. Keep well labels and signal
values. Blank and `NA` readings count as missing. For a long CSV, the
default columns are `well` and `signal`.

```bash
cellscreen plate-read runs/tahoe-pilot reader.csv --well-column Well --signal-column RLU
cellscreen plate-read runs/tahoe-pilot reader-grid.csv --format matrix
```

The grid format starts with a row-label column, then columns `1,2,3,...`.
One example is a header of `,1,2,3` followed by `A,98.1,105.3,12.2`.
Duplicate or out-of-layout well labels are rejected.

Open `report.html` for raw and relative candidate means, standard deviation
across technical wells, missing wells, and Z-prime for control separation.
Z-prime is available when each control group has at least two readings and
their means differ. Relative signal divides each candidate reading by the
mean signal of its measured vehicle controls in the same plate block.
Missing or nonpositive vehicle means leave related relative values blank.

The complete `plate_results.json` records every well, control summaries
by block, and the hashes of the reader CSV and layout. The run report
shows the import when its layout and manifest still match. A new import
replaces the previous measurement summary for that layout. Keep original
reader files for your records.

[v0.5.0 validation results](validation-v0.5.0.md)

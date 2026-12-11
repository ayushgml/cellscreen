# Compare predictions with measured RNA

CellScreen can attach published RNA-response measurements and a lab's own measurements to an existing run. The comparison commands run locally on CPU. Install `cellscreen[ingest]` for Parquet and AnnData input, or use the base package with prepared JSON contrasts.

## Import public measurements

Download the data to a local folder. Pin the source revision or accession in the command and keep the original download for reproducibility.

```bash
cellscreen evidence import CVCL_0023.parquet --source tahoe --release <source-revision> \
  --cell-line A549 --compound Panobinostat --compound Bortezomib --compound Trametinib \
  --exposure-hours 24 --output tahoe-a549.json
cellscreen evidence import sciplex-3.h5ad --source sciplex --release GSM4150378 \
  --mapping sciplex-mapping.json --output sciplex.json
cellscreen evidence compare runs/<run> --evidence tahoe-a549.json --evidence sciplex.json
```

- Tahoe accepts the [Arc PIE Tahoe per-line DE Parquet files](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/tree/main/de), which supply a log2 fold-change relative to Tahoe vehicle controls. The [Tahoe study](https://doi.org/10.1016/j.cell.2026.08.035) describes a 24-hour exposure. These DE tables pool cells across conditions with the same source label, so CellScreen leaves the biological replicate count unknown.
- Sci-Plex accepts a local AnnData subset from [GEO GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378). Attach treatment, cell line, dose, exposure, and replicate identifiers to `obs`. [pertpy provides a Sci-Plex 3 AnnData loader](https://pertpy.scverse.org/en/stable/api/data/pertpy.data.srivatsan_2020_sciplex3.html). Check the replicate metadata against GEO when making the subset.
- Both sources accept JSON with `profiles` and an optional `expression_scale`. Each profile contains `id`, `compound`, optional `compound_id`, `cell_line`, optional `cell_line_id`, `dose`, `dose_unit`, `exposure_hours`, `replicates`, `genes`, and `delta`. Use JSON `null` for an unknown exposure or replicate count and for an unmeasured gene. Keep one row per distinct condition or reference profile.

Evidence is matched on the cell-line ID or a supported name, drug name or a demo synonym, molar concentration, and reported exposure time. Curated demo aliases include SAHA for vorinostat. Label unknown time explicitly. A source that differs from the run assay is identified as a cross-assay comparison. A 24-hour annotation on the run records experimental context for the comparison.

The report shows exact matches and other measurements in context. `measured_evidence.json` contains all matched profiles, the input checksum, baseline metrics, and measured and predicted values for each shared gene. An exact dose with unknown exposure can support descriptive rank or direction comparisons. RMSE requires a compatible expression scale, the same assay, and a match on concentration and exposure. Direction agreement is the fraction of genes with nonzero measured change whose predicted sign agrees. Reviews should use the number of shared genes and replicates alongside the scores.

Model training overlap defaults to unknown. A JSON profile can preserve a declared `seen` or `held_out` status with a `training_reference`. The report applies that status only to a real CellGemma E4B prediction with the same recorded `training_checkpoint_sha256`. Use the separate `eval --truth` benchmark path for a held-out evaluation with promotion criteria.

## Compare a lab's own AnnData

Provide one `.h5ad` with treated cells and vehicle controls, or pass the controls separately with `--control-h5ad`. Mark biological preparation IDs in the replicate column so that matched vehicle controls share the line, exposure, and preparation of the treated cells, and record `0` in the dose column for vehicle control rows.

```json
{
  "dataset": "sciplex",
  "matrix": "counts",
  "input_scale": "raw_counts",
  "columns": {
    "treatment": "drug",
    "cell_line": "cell_line",
    "dose": "dose_nm",
    "exposure_hours": "hours",
    "replicate": "preparation_id"
  },
  "dose_unit": "nM",
  "vehicle": "DMSO"
}
```

```bash
cellscreen eval runs/<run> --measured-h5ad measured.h5ad --mapping mapping.json
```

Use `"matrix": "X"` when counts are in `X`. A named layer is also accepted. Pretransformed data must declare the run assay's expression scale explicitly. For raw counts, cells are grouped by biological preparation before applying the assay's fixed pseudobulk normalization. CellScreen pairs each treated preparation with its own vehicle, then averages the preparation-level differences with equal weight. A single preparation is labeled descriptive. For a non-default gene column, set `gene_column`. Use `"gene_namespace": "hgnc"` and `--hgnc hgnc.tsv` for HGNC alias and Ensembl resolution.

The result appears in `lab_validation.json` and in the **Lab measurements** section of the report. For Ridge, supply `--train` using the existing training JSON schema plus a top-level `expression_scale`. Include the complete run gene axis and disjoint compounds. Comparing lab measurements is descriptive and completes independently of the model's score.

## Open the results in Python or R

```bash
cellscreen export-h5ad runs/<run> --output predictions.h5ad
```

- [Scanpy workflow](../examples/workflows/scanpy_audit.py) imports lab measurements, validates the exported contrast, and can verify a matched-control distance with `--pertpy` and [pertpy](https://pertpy.scverse.org/en/stable/quickstart.html).
- [Bioconductor workflow](../examples/workflows/bioconductor_audit.R) round-trips the measured input through [anndataR](https://anndatar.scverse.org/), then reads and checks predictions in SingleCellExperiment and a Seurat object. The R example needs the free Bioconductor `anndataR`, `rhdf5`, and `SingleCellExperiment` packages and the CRAN `SeuratObject` package. Predictions are available as normalized expression and named contrast layers.

The upstream datasets retain their own terms. Keep large source data and private lab measurements in local storage. Cite the originating dataset when sharing analysis results.


## Multi-cancer demo panels

The [v0.3.0 panel specification](../examples/workflows/v030-panels.json) lists 24
Tahoe conditions across six lines and 12 replicated sci-Plex conditions across
three lines. For Tahoe, take vehicle measurements from the same plate and line
as the listed treatment sample. For sci-Plex, use the human gene features and
retain the original preparation labels when matching vehicle controls.

The release panel used the real PLE-Q8 CellGemma checkpoint on Apple Silicon.
The results list prediction and baseline scores for all 36 conditions.
[Validation results](validation-v0.3.0.md)

From the repository, audit the completed run folders with
`uv run python scripts/audit_evidence_panel.py --require-complete`. It verifies the
planned treatments, cell lines, measured comparisons, and real-weight provenance,
then prints the condition-level metrics and checksums as JSON.

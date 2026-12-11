# CellScreen Reference Guide

## 13 Pretrained CellGemma Stage-2 ExpressionDecoders

| Dataset | Modality | Assay / Context |
| --- | --- | --- |
| `tahoe` | `small_molecule` | Tahoe-100M single-cell cancer line chemical screen |
| `l1000` | `small_molecule` | LINCS L1000 bulk chemical screen |
| `emeraldbay` | `small_molecule` | Single-cell cancer pharmacology (targeted & combo drugs) |
| `sciplex` | `small_molecule` | SciPlex 3 single-cell screen (A549, K562, MCF7) |
| `hepg2` | `crispr` | Nadig/Replogle HepG2 CRISPRi knockdowns |
| `jurkat` | `crispr` | Nadig/Replogle Jurkat CRISPRi knockdowns |
| `k562` | `crispr` | Nadig/Replogle K562 CRISPRi knockdowns |
| `rpe1` | `crispr` | Nadig/Replogle RPE1 CRISPRi knockdowns |
| `vcc` | `crispr` | Virtual Cell Challenge hESC CRISPR knockdowns |
| `norman` | `crispr` | Norman single & combinatorial CRISPRa in K562 |
| `parse` | `cytokine` | Parse 10M PBMC combinatorial cytokine screen |
| `dong` | `cytokine` | Dong PBMC single/combinatorial cytokine screen |
| `tisch` | `clinical` | TISCH2 clinical tumor microenvironment cohorts |

> **Important:** Pick the decoder whose assay/normalization matches your perturbation modality.
> Sampling follows the model card: `temperature=0.7`, `max_new_tokens=8192`, stopping on `<eos>` or `<turn|>`.

## Perturbation Spec JSON Schemas

### Small Molecule
```json
{
  "label": "Panobinostat 0.5 uM",
  "modality": "small_molecule",
  "drug_name": "Panobinostat",
  "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
  "concentration": "0.5 uM"
}
```

### Single CRISPR Knockdown / Activation (auto-hydrates from `kg_sentences.json`)
```json
{
  "label": "MYC knockdown",
  "modality": "crispr",
  "gene": "MYC",
  "direction": "knockdown"
}
```
> `direction` defaults automatically by dataset (`activation` for `norman` CRISPRa; `knockdown` for CRISPRi datasets).

### Optional Per-Item Fields & Metadata
Any perturbation spec may also set:
- `cell_idx`: per-item control cell index (overrides manifest `cell_idx`)
- `seed`: per-item integer sampling seed (included in condition `item_id`)
- `generation`: partial per-item overrides (`temperature`, `max_new_tokens`, `top_p`, `top_k`)
- `metadata`: typed context fields such as `compound_id`, `exposure_hours`, `vehicle`, `bio_prep_id`, `target_genes`

### Optional Extras
- `cellscreen[anndata]`: enables `cellscreen export-h5ad` (`anndata`, `h5py`, `pandas`)
- `cellscreen[ingest]`: enables `.h5ad` and `.parquet` inputs in `cellscreen controls import` (`pyarrow` + `[anndata]`)

### Cytokine (auto-hydrates from `kg_sentences.json`)
```json
{
  "label": "IFN-gamma stimulation",
  "modality": "cytokine",
  "gene": "IFNG"
}
```

### Clinical Treatment
```json
{
  "label": "Pembrolizumab",
  "modality": "clinical",
  "treatment": "Pembrolizumab"
}
```

### Combinatorial Perturbation
```json
{
  "label": "MYC + TP53 dual knockdown",
  "modality": "combinatorial",
  "components": [
    { "modality": "crispr", "gene": "MYC" },
    { "modality": "crispr", "gene": "TP53" }
  ]
}
```

## Stateless Run Directory Layout

```text
runs/<run_id>/
├── manifest.json         # Immutable run spec + condition-hashed item_ids (schema v1.1)
├── controls_pack.json    # Optional portable same-assay controls pack + measured-feature mask
├── results.jsonl         # Append-only fsync'd records (source of truth for resume)
├── vectors/*.npz         # Immutable per-execution float32 ctrl/baseline/predicted/LFC arrays
├── analysis.json         # Linearly decomposable cancer programs & Szalai covariates
├── telemetry.json        # Boundary-separated server lock-wait, service & HTTP attempt timings
├── plate_plan.json       # Optional CPU 96/24-well randomized validation plate plan
├── plate_map.csv         # Paired RFC-4180 formula-safe well map (shared layout_sha256)
├── plate_results.json    # Optional imported plate-reader measurements (`cellscreen plate-read`)
├── measured_evidence.json# Optional public RNA comparison sidecar (`cellscreen evidence compare`)
├── lab_validation.json   # Optional lab AnnData comparison sidecar (`cellscreen eval --measured-h5ad`)
├── shortlist.json        # Optional Stage-1 triage shortlist / calibration output
├── report.html           # Offline interactive report (full NPZ contrasts + Decision Dossier)
├── HANDOFF.md            # Optional cross-agent summary (`cellscreen handoff --write`)
└── .run.lock             # OS advisory flock (auto-released on crash/exit)
```

## Measured evidence

`cellscreen evidence import` pins a local public RNA reference. Compare one or
more packs with `cellscreen evidence compare <run> --evidence <pack>`. The
comparison and its source checksum are stored in `measured_evidence.json`.

Use `cellscreen eval <run> --measured-h5ad <path> --mapping <path>` for paired lab
measurements. Results go into `lab_validation.json`. The benchmark mode with
`--truth` remains available for held-out evaluations. Cell lines, doses, and
exposure times need to be checked when comparing assays. Use the
[measured evidence guide](https://github.com/ayushgml/cellscreen/blob/main/docs/measured-evidence.md)
for file formats and Python and R examples.

## Drug response, LINCS, combinations, plates & onboarding (CPU)

- `cellscreen learn [--cancer <name>] [--cell-line <name>] [--drug <name>] [--gene <symbol>]`:
  offline first-study explorer over bundled Tahoe-100M and sci-Plex 3 measurements.
- `cellscreen response`: compare observed PRISM 20Q2 and GDSC2 dose–viability curves with local
  DepMap mutation and CRISPR gene-effect context (`--html`, `--csv`, `--output`). See the
  [drug response guide](https://github.com/ayushgml/cellscreen/blob/main/docs/drug-response.md).
- `cellscreen lincs import` & `cellscreen match <run> --lincs <pack> --item-id <id>`:
  import local SigCom LINCS Level 5 landmark signatures and rank predicted-minus-control responses
  by Spearman rank correlation with per-gene contributions.
- `cellscreen combinations`: compare measured EmeraldBay or NCI ALMANAC drug pairs against exact-dose
  single-agent controls (`--html`, `--csv`, `--output`). See the
  [combinations and plates guide](https://github.com/ayushgml/cellscreen/blob/main/docs/combinations-and-plates.md).
- `cellscreen plate-read <run> <reader.csv> [--format long|matrix]`: join single-channel plate-reader
  CSVs to a verified `plate_plan.json` + `plate_map.csv`, compute block-normalized relative signals
  and control Z-prime, write `plate_results.json`, and refresh `report.html`.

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

### Single CRISPR Knockdown (auto-hydrates from `kg_sentences.json`)
```json
{
  "label": "MYC knockdown",
  "modality": "crispr",
  "gene": "MYC"
}
```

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
├── manifest.json         # Immutable run spec + content-hashed item_ids
├── results.jsonl         # Append-only fsync'd records (source of truth for resume)
├── vectors/<item_id>.npz # Full float32 predicted_expr & predicted_lfc arrays
├── report.html           # Offline interactive scientific-editorial HTML report
├── HANDOFF.md            # Optional cross-agent summary (`cellscreen handoff --write`)
└── .run.lock             # OS advisory flock (auto-released on crash/exit)
```

# Measurements for your first cancer study

This lesson compares how much RNA cells made after a drug with how much they made after the
same liquid without the drug. The CSV contains a small teaching subset of CellScreen's previous
public-data analysis. Positive values mean more normalized RNA in the treated sample and negative
values mean less. [Analysis methods and results](../../docs/validation-v0.3.0.md)

| Source | What the lesson includes | How the values were calculated |
| --- | --- | --- |
| Tahoe-100M, Arc release `2025-02-25` | Six cell lines, 0.05 µM trametinib (`smp_1529`) or paclitaxel (`smp_1527`), 24 hours, plate 1 | one treated sample per condition compared with matched `DMSO_TF` cells using `ln_cp1543` |
| sci-Plex 3, GEO `GSM4150378` | MCF7 and K562, 0.1 µM trametinib (`S2673`) or dasatinib (`S1021`), 24 hours | mean of two preparation-level differences from the matching `S0000` vehicle using `ln_cp1063` |

Both scales use logged normalized RNA counts. Keep the two studies separate when interpreting
the numbers. The three included genes are DUSP6, EGR1, and MKI67. These summaries describe the
selected cells and preparations. Follow-up work could check another preparation or a measurement
of cell survival.

The Tahoe-100M source is available under CC0 1.0. The sci-Plex summaries come from publicly
deposited measurements. Cite the original studies and datasets when reusing these values.
[Tahoe-100M study](https://doi.org/10.1016/j.cell.2026.08.035) ·
[Tahoe-100M data and license](https://huggingface.co/datasets/tahoebio/Tahoe-100M) ·
[sci-Plex study](https://doi.org/10.1126/science.aax6234) ·
[sci-Plex data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378)

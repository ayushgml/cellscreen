# CellScreen v0.4.0 validation

## Measured viability and DepMap context

The public-data demo queried five drugs across eight cell lines spanning
six cancer types. It used PRISM 20Q2, GDSC2 8.4 and DepMap Public 24Q4.
The report kept the two viability assays separate. There were 28 drug and
model pairs with measurements in both sources.
[Input formats, sources and commands](drug-response.md)

| Source | Curves | Dose points |
| --- | ---: | ---: |
| PRISM 20Q2 | 74 | 572 |
| GDSC2 8.4 | 28 | 269 |
| Total | 102 | 841 |

The models were A549 and NCI-H460 (lung), BT-474 and MCF7 (breast), HT-29
(colorectal), K-562 (leukemia), PANC-1 (pancreatic), and SK-MEL-2 (melanoma).
The queried drugs were bortezomib, paclitaxel, panobinostat, trametinib, and
vorinostat. The joined DepMap context contained 11 mutation calls and 28
available gene effects for BRAF, KRAS, MAP2K1 and TP53. Both R and pandas
read all 841 points from the CSV.

The tested GDSC2 file records a four-day raw duration. Its timestamp interval
starts near seeding, while Sanger's GDSC2 protocol describes dosing after
24 hours and measuring after 72 hours of exposure. The report preserves
the raw duration and leaves per-curve drug exposure unknown. PRISM exposure
is also unknown in the imported tables.
[GDSC2 assay protocol](https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/)

## LINCS matching

The reference used 54 measured 24-hour SigCom chemical signatures across
A549, MCF7, and HT29. The local import kept 959 shared genes marked as
landmarks in the GEO annotations. The three saved screens each had 946
genes available for comparison. The top same-line hits in this small
collection had weak correlations.

| Saved prediction | Cell line | Ranked signatures | Highest-ranked compound | Spearman |
| --- | --- | ---: | --- | ---: |
| Trametinib | A549 | 15 | Panobinostat | 0.075 |
| Panobinostat | MCF7 | 15 | Paclitaxel | 0.069 |
| Bortezomib | HT-29 | 15 | Vorinostat | 0.088 |

The downloaded coefficient files matched their S3 object checksums. Their
SHA-256 hashes differed from the hashes in the SigCom metadata for this
subset. The import retains the downloaded file hash and marks the mismatch.
[SigCom LINCS source](https://maayanlab.cloud/sigcom-lincs/)

## Backward compatibility

All nine saved v0.3.0 runs and one v0.2.0 run resumed and regenerated their
reports without a model server. The 40 existing results and their vector
files retained the same SHA-256 digests.

# CellScreen v0.5.0 validation

## Public measured combinations

The demos ran the release CLI on EmeraldBay and NCI ALMANAC with four drug
pairs. Every complete comparison had both single drugs at the same dose and
source context.
[Source files and example commands](combinations-and-plates.md)

| Source | Drug pair | Observed comparisons | Both singles | Cell lines | Tissue groups |
| --- | --- | ---: | ---: | ---: | ---: |
| EmeraldBay | Gemcitabine and paclitaxel | 104 | 104 | 52 | 13 |
| EmeraldBay | Adagrasib and cetuximab | 156 | 104 | 52 | 13 |
| NCI ALMANAC | Paclitaxel and bortezomib | 54 | 54 | 6 | 6 |
| NCI ALMANAC | Cisplatin and vorinostat | 63 | 63 | 7 | 7 |
| Total | Four pairs | 377 | 325 | | |

The report retained the 52 EmeraldBay dose comparisons missing at least
one single arm and left their relative difference empty. The source scales
and NCI experimental contexts stayed separate. R and pandas each read all
377 comparisons from the exported CSVs.

The EmeraldBay demos used the pinned revision in the guide with no cell-line
filter. The NCI demos used the official November 2017 archive, with NSC pairs
125973 and 681239, and 119875 and 701852. Both NCI queries filtered to
`A549/ATCC`, `MCF7`, `HT29`, `SK-MEL-2`, `PANC-1`, `786-0`, `K-562`, and
`OVCAR-3`. A source row appears only where the requested pair was recorded.

## Plate reader workflows

Four plate layouts were generated from existing real-weight CellGemma runs.
The import tests used simulated instrument signals with a known ratio,
and each calculated a relative signal of 0.6 for all four candidates.
The 64 individual well readings exercised both formats at both plate sizes.

| Saved screen | Cancer type | Plate layout | Reader CSV |
| --- | --- | --- | --- |
| A549 | Lung | 24 wells | Long |
| MCF7 | Breast | 96 wells | Grid |
| HT-29 | Colorectal | 96 wells | Long |
| PANC-1 | Pancreatic | 24 wells | Grid |

The compatibility replay also resumed all 36 saved v0.3.0 predictions and
four v0.2.0 results without inference. Their manifests, logs and vector
files kept identical checksums.

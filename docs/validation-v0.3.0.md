# CellScreen v0.3.0 real-weight validation

Completed and matched **36 conditions across six drugs, eight cell lines, and six cancer types** using the PLE-Q8 CellGemma E4B checkpoint on Apple Silicon.

CellGemma had lower RNA contrast RMSE than both baselines in **7 of 36** conditions. **22** completions reached the 8,192-token cap. The training-overlap status remains unknown.

## Methods

All comparisons used 24-hour treatments, with matched vehicle controls. The panel specification records the source versions, cell lines, doses, and treatment identifiers. [Panel specification](../examples/workflows/v030-panels.json)

Tahoe selected up to 40 eligible cells per arm in the shortest contiguous source window, with one measured treatment sample per condition. Sci-Plex sampled up to 80 cells per arm and preparation with seed 42. It used human gene features and averaged the two preparation-level treatment-minus-vehicle contrasts with equal weight.

Each Tahoe pseudobulk pooled 20 raw-count cells and used the log1p counts-per-1,543 scale. Each sci-Plex pseudobulk pooled 10 cells and used the log1p counts-per-1,063 scale. Predictions used one vehicle pseudobulk on the matching plate for Tahoe and from the first preparation for sci-Plex. The measured contrast used the average of the complete pseudobulks within each preparation and arm. The results describe these subsets and controls. [Measured evidence guide](measured-evidence.md)

Checkpoint SHA-256 `41a339063f19a50bbf15f3e9500c3374569bdbf5f3c591b759cad9ac475c51ee`.

## Condition results

Lower RMSE indicates closer agreement with the measured treatment-minus-vehicle RNA contrast within each dataset. The identity baseline predicts zero change. The mean-shift baseline uses CellScreen's built-in dataset baseline. Direction agreement is the fraction of measured nonzero changes whose sign matches the prediction. Baseline comparisons use unrounded values. The table includes completions that reached the token cap.

| Dataset | Cell line | Compound | Dose (µM) | Preparations | Shared genes | Direction agreement | CellGemma RMSE | Identity RMSE | Mean-shift RMSE | Finish |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| tahoe | A549 | Paclitaxel | 0.05 | 1 | 19,720 | 48.8% | 0.043615 | 0.044139 | 0.043700 | stop |
| tahoe | A549 | Trametinib | 0.05 | 1 | 19,720 | 50.8% | 0.043230 | 0.044475 | 0.043326 | stop |
| tahoe | A549 | Bortezomib | 0.05 | 1 | 19,720 | 51.0% | 0.074954 | 0.069938 | 0.067605 | length |
| tahoe | A549 | Panobinostat | 0.05 | 1 | 19,720 | 51.9% | 0.062499 | 0.060974 | 0.059256 | length |
| tahoe | NCI-H460 | Paclitaxel | 0.05 | 1 | 19,720 | 48.7% | 0.059516 | 0.045940 | 0.045961 | length |
| tahoe | NCI-H460 | Trametinib | 0.05 | 1 | 19,720 | 50.1% | 0.058341 | 0.049130 | 0.048403 | length |
| tahoe | NCI-H460 | Bortezomib | 0.05 | 1 | 19,720 | 50.3% | 0.072541 | 0.063931 | 0.062379 | length |
| tahoe | NCI-H460 | Panobinostat | 0.05 | 1 | 19,720 | 52.9% | 0.056846 | 0.053572 | 0.052107 | length |
| tahoe | BT-474 | Paclitaxel | 0.05 | 1 | 19,720 | 50.2% | 0.048739 | 0.035848 | 0.035465 | length |
| tahoe | BT-474 | Trametinib | 0.05 | 1 | 19,720 | 52.5% | 0.037969 | 0.039155 | 0.038017 | stop |
| tahoe | BT-474 | Bortezomib | 0.05 | 1 | 19,720 | 53.2% | 0.054762 | 0.057493 | 0.055398 | stop |
| tahoe | BT-474 | Panobinostat | 0.05 | 1 | 19,720 | 50.2% | 0.050889 | 0.044650 | 0.043521 | length |
| tahoe | HT-29 | Paclitaxel | 0.05 | 1 | 19,720 | 49.4% | 0.041322 | 0.041873 | 0.041510 | stop |
| tahoe | HT-29 | Trametinib | 0.05 | 1 | 19,720 | 50.0% | 0.047027 | 0.045288 | 0.044871 | length |
| tahoe | HT-29 | Bortezomib | 0.05 | 1 | 19,720 | 50.7% | 0.070442 | 0.072197 | 0.070441 | stop |
| tahoe | HT-29 | Panobinostat | 0.05 | 1 | 19,720 | 50.5% | 0.053619 | 0.055037 | 0.053880 | stop |
| tahoe | SK-MEL-2 | Paclitaxel | 0.05 | 1 | 19,720 | 47.8% | 0.040308 | 0.040584 | 0.040264 | stop |
| tahoe | SK-MEL-2 | Trametinib | 0.05 | 1 | 19,720 | 48.4% | 0.048414 | 0.042434 | 0.041753 | length |
| tahoe | SK-MEL-2 | Bortezomib | 0.05 | 1 | 19,720 | 49.1% | 0.058004 | 0.059647 | 0.058077 | stop |
| tahoe | SK-MEL-2 | Panobinostat | 0.05 | 1 | 19,720 | 50.9% | 0.059372 | 0.057307 | 0.055823 | length |
| tahoe | PANC-1 | Paclitaxel | 0.05 | 1 | 19,720 | 48.4% | 0.051269 | 0.038357 | 0.037825 | length |
| tahoe | PANC-1 | Trametinib | 0.05 | 1 | 19,720 | 50.5% | 0.066125 | 0.041099 | 0.040250 | length |
| tahoe | PANC-1 | Bortezomib | 0.05 | 1 | 19,720 | 52.6% | 0.063003 | 0.056941 | 0.054628 | length |
| tahoe | PANC-1 | Panobinostat | 0.05 | 1 | 19,720 | 52.1% | 0.054967 | 0.046799 | 0.045452 | length |
| sciplex | A549 | Bosutinib | 0.1 | 2 | 18,890 | 35.3% | 0.035630 | 0.017048 | 0.017241 | length |
| sciplex | A549 | Dasatinib | 0.1 | 2 | 18,890 | 33.4% | 0.023540 | 0.020965 | 0.021141 | stop |
| sciplex | A549 | Panobinostat | 0.1 | 2 | 18,890 | 37.6% | 0.059226 | 0.053091 | 0.053065 | length |
| sciplex | A549 | Trametinib | 0.1 | 2 | 18,890 | 32.9% | 0.042872 | 0.034330 | 0.034436 | length |
| sciplex | MCF7 | Bosutinib | 0.1 | 2 | 18,890 | 38.1% | 0.035875 | 0.013330 | 0.013644 | length |
| sciplex | MCF7 | Dasatinib | 0.1 | 2 | 18,890 | 36.5% | 0.021341 | 0.015796 | 0.016061 | stop |
| sciplex | MCF7 | Panobinostat | 0.1 | 2 | 18,890 | 39.3% | 0.062169 | 0.053241 | 0.053254 | length |
| sciplex | MCF7 | Trametinib | 0.1 | 2 | 18,890 | 38.5% | 0.035111 | 0.018701 | 0.018903 | length |
| sciplex | K562 | Bosutinib | 0.1 | 2 | 18,890 | 36.1% | 0.031603 | 0.030308 | 0.030391 | stop |
| sciplex | K562 | Dasatinib | 0.1 | 2 | 18,890 | 36.1% | 0.043337 | 0.031549 | 0.031630 | length |
| sciplex | K562 | Panobinostat | 0.1 | 2 | 18,890 | 36.7% | 0.043371 | 0.042506 | 0.042538 | stop |
| sciplex | K562 | Trametinib | 0.1 | 2 | 18,890 | 36.1% | 0.029853 | 0.028679 | 0.028764 | stop |

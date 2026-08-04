# Extended NTAB Reliability Analyses

This protocol covers the analyses implemented in scripts 149--160. Every stage operates on the immutable row-aligned NTAB cohort produced by the core workflow; it does not modify the parent or primary predictor after the initial prediction lock.

## Common cohort

The common-cohort preparation stage creates one training pool of 256,000 records and one validation cohort of 22,302 records. The validation cohort is keyed by target, assay, ligand, endpoint, and split provenance. ECFP--XGBoost, sequence-CNN, and ligand-GNN profiles must use this exact validation key set before their assay-level metrics are compared.

## Reliability analyses

- Script 149 adds continuous chemical-shift descriptors, target-grouped explanatory modelling, seed-effect agreement, 2,000-draw joint material-harm bootstraps, and screening-budget readouts. These analyses are post-prediction and do not train or select a predictor.
- Scripts 150, 152, 154, 156, 157, and 158 build the fixed common-cohort multi-model comparison. Structure-based scores are outside this matrix because the NTAB cohort does not supply matched experimental complexes for every row.
- Scripts 151, 153, 155, 159, and 160 construct and evaluate the strict target-disjoint stress cohort. Target selection is completed before its held-out outcomes are used for metric calculation.

## Output and reporting rules

All outputs are written beneath ignored `artifacts/` and `experiments/` paths. The public `results/manifests/` directory contains only compact aggregate summaries from completed runs. Do not publish row-level predictions, cached input arrays, downloaded records, model checkpoints, or execution logs without checking the terms governing the corresponding upstream data or software.

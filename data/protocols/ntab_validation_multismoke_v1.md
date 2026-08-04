# H50 NTAB validation-only assay-centered multismoke v1

Frozen on 2026-07-18 after H49 capacity passed and before any NTAB pChEMBL value was read.

## Outcome firewall

Use only the official NTAB `train` and 2022 `val_*` outcomes. The `test_*` pChEMBL values and all released test predictions are forbidden during H50. Before outcome access, audit Parquet row-group split statistics. Outcome projection is authorized only if every physical row group containing `test_*` rows can be excluded before its pChEMBL column chunk is read. If not, stop and rebuild train/validation from an independent source or isolated official artifact.

Features must be computed from canonical SMILES, target sequence, endpoint, and training labels only. No externally pretrained model or external affinity data is allowed. Target IDs and assay IDs may be used for audit/grouping and training-derived scalar backoff, but not as high-dimensional memorization features. OOV targets use deterministic sequence features.

## Mechanical stages

1. `S0`: label-free row-group/firewall and feature mechanics audit.
2. `S1`: deterministic at-most-256,000-row train smoke and all eligible validation assays. Compare otherwise identical absolute-pChEMBL and train-assay-centered residual objectives.
3. `S2`: at most 768,000 train rows only if S1 centered improves unweighted macro per-assay Pearson by at least 0.02, is non-worse on the lowest validation novelty bin by no more than 0.01, and has finite predictions. Full 1.425M training is not authorized by this protocol.

Sampling is a stable hash of public activity keys and must not inspect outcomes. Models use from-scratch ECFP4 count fingerprints, fixed molecular descriptors, deterministic protein composition/hashed-dipeptide features, endpoint indicators, and the same capacity/hyperparameters within a stage. The centered model subtracts each training composite-assay mean; at inference it adds only a train-derived target-by-endpoint mean with endpoint/global backoff. It never uses validation assay outcomes.

The S1 pool is restricted to Parquet row group 0, whose metadata statistics prove that all 1,048,576 physical rows are `train`. Preserve complete composite assays: hash `(assay_chembl_id, standard_type)` with SHA-256 and take groups in hash order without exceeding 256,000 rows. This group-preserving clarification is frozen before opening row-group-0 outcomes. Validation labels must be independently reconstructed from the exact ChEMBL 36 SQLite release and matched by public target/assay/ligand/endpoint keys; the live ChEMBL 37 API is not eligible.

The fixed neural PCM has a 2,048-count ECFP4 plus 12-descriptor ligand encoder, 149-dimensional sequence-composition/hashed-dipeptide target encoder, endpoint one-hot input, and multiplicative ligand-target interaction. Use seed `20260718`, AdamW, batch 4,096, learning rate `0.002`, weight decay `1e-5`, and ten epochs with no validation-based stopping. Targets are standardized using training data separately for each objective. S2, if authorized, uses the same model and training schedule.

If a public target/assay/ligand/endpoint key maps to multiple ChEMBL 36 activities, calibrate the official pipeline's first-row retention rule only on 20,000 stable-hash keys from physical train row group 0. Choosing the smallest `activity_id` is authorized for validation only if at least 100 calibration keys are ambiguous and the selected pChEMBL plus inverted relation agrees with the already-authorized official training row at least 99.5% of the time overall and among ambiguous keys. Report every validation ambiguity; never compare the selection with the official validation/test pChEMBL column.

## Metrics and gates

The primary metric is the official unweighted mean Pearson correlation across composite `(assay_chembl_id, standard_type)` validation groups with at least ten rows. Also report micro MAE, micro Pearson, endpoint metrics, novelty-bin macro Pearson, number of eligible assays, runtime, and peak scope. No plots.

H50 passes only if the centered model beats the absolute model by at least `+0.03` primary macro Pearson at the largest authorized stage, is not worse by more than `0.01` in the lowest powered validation novelty bin, and the gain's assay-bootstrap 95% lower bound is positive. Otherwise H50 is refuted and no NTAB test prediction is allowed from this branch. Diagnostics cannot replace these rules.

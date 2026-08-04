# Frozen primary-comparison configuration

## Scope

This record defines the parent ensemble, the three full-data runs, their
unweighted ensemble, the single-run blend, and PL-RADAR primary. It applies to
the opened NTAB development analyses and to the ChEMBL37 outcome-free
prediction lock. It does not introduce a model-selection step after the
ChEMBL37 outcome join.

## Parent ensemble

Each parent member is a target-embedding protein--compound model. Its ligand
input is a 2,048-count ECFP4 vector plus 12 molecular-property descriptors. A
512-unit GELU ligand encoder is concatenated with a learned 256-dimensional
target embedding and passed through two 512-unit GELU layers; target and
three-endpoint biases are added to the output. When a target is absent from a
member's training set, frozen sequence-composition and hashed-dipeptide
features map it to the nearest training target.

For each of seeds 20260718, 20260719, and 20260720, two train-only complete-
assay NTAB models are trained: a 256,000-row expert and a 768,000-row expert.
They use standardized pChEMBL, MSE, AdamW (learning rate 0.002; weight decay
1e-5), batches of 4,096, and ten fixed epochs. The 256,000-row expert is used
only below the frozen ligand-similarity tier 0.35; the 768,000-row expert is
used otherwise. The parent prediction is the arithmetic mean of the three
routed outputs.

## Full-data runs and primary blend

Each full-data run uses the official NTAB fingerprint--descriptor affinity
model: a 2,048-count ECFP4 input, 12 molecular properties, a learned
256-dimensional target embedding, target and endpoint biases, and a
2,048-wide two-layer head. The model is trained on 879,951 duplicate-averaged,
equality-filtered NTAB `train` records with seeds 42, 43, and 44, batch size
256, five epochs, and the fixed Noam-like schedule 1e-4 -> 1e-3 -> 1e-4 with
two warm-up epochs. For each run, the retained checkpoint is the one with the
largest opened-NTAB-validation Pearson correlation among the five fixed epochs.

The full-data ensemble is the arithmetic mean of the three full-data
predictions. The single-run blend is the equal-weight mean of the parent and
the seed-42 full-data prediction. PL-RADAR primary is the prespecified
equal-weight mean of the parent and full-data ensembles. These rules are fixed
before the ChEMBL37 prediction lock.

## ChEMBL37 separation

ChEMBL37 outcome fields are absent from the prediction-lock metadata. They do
not enter fitting, routing, checkpoint selection, model selection, or the
primary blending rule. The lock verifies row, feature, target-annotation,
checkpoint, bundle, and prediction hashes before the later one-to-one outcome
join.

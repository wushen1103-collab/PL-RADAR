# H145 BIB NTAB P0 robustness suite v1

Freeze date: 2026-07-29.

This protocol strengthens the opened H81 NTAB validation evidence without training,
retuning, threshold search, or ChEMBL37 outcome access. In short, it runs
without training, retuning, threshold search. It is a
robustness and reviewer-audit suite for the H64 primary versus H56 contrast.

The suite reports:

- Complete material-harm threshold sensitivity over Pearson thresholds 0,
  -0.01, -0.02, and -0.05 and MAE relative-worsening thresholds 0, 1, 2, 5,
  and 10 percent.
- Pearson-only, MAE-only, OR, AND, and negative-transfer rates.
- Continuous assay-level Pearson delta and MAE relative-change summaries by
  overall, endpoint, novelty, and target family strata.
- Assay-level paired bootstrap confidence intervals and probabilities for
  delta Pearson below 0 and below -0.02.
- Within-assay null permutation preserving paired predictions.
- Assay-size sensitivity at n>=10, n>=15, n>=20, and n>=30.
- Data-quality subset sensitivity using exact relations, duplicate/validity
  filters, ChEMBL assay confidence, binding assay type, and single-protein
  targets.
- Leave-one-target-out and leave-one-assay-out stability.
- Simple stratified linear meta-regression for association, not biological
  causation.
- Decision-oriented metrics: pairwise ranking accuracy, top-10-percent recall,
  enrichment, predicted-best true rank, selection regret, and harmful decision
  flips.
- Power analysis by resampling the existing H81 assay-effect distribution.

The suite may support claims about robustness, noise sensitivity, and decision
impact. It must not be described as a new model, a tuned safeguard, or a
mechanistic proof that a target family causes negative transfer.

No plots are generated. ChEMBL37 outcomes are not read.

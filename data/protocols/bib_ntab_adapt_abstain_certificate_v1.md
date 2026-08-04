# H82 — Target-disjoint adapt-or-abstain certificate

## Reviewer question

Can outcome-free metadata and prediction disagreement identify when a fixed NTAB enhancement is safe, and otherwise abstain to a more conservative parent model?

## Frozen actions and features

The conservative action is H56. The two enhancement actions are the full-fpdesc three-seed mean and the fixed H64 primary blend. Abstention means emitting H56, not dropping the biological query. Candidate features are available before assay outcomes: novelty tier, endpoint, log assay size, mean/minimum/standard deviation of ligand similarity, H56 prediction spread, full-seed prediction spread, pairwise seed correlation, full-mean/H56 disagreement, primary/H56 disagreement, and within-assay prediction dispersion. Target identifiers are used only to form disjoint folds and are never model features.

An assay is a material negative-transfer event for an enhancement when its Pearson delta versus H56 is below -0.02 or its MAE is more than 2% worse. A material benefit requires Pearson delta above +0.02 and MAE noninferiority within 2%; all remaining assays are neutral. Actions are selected once per composite assay. Thresholds are learned separately for the two enhancements; if both are eligible, choose the action with lower predicted harm probability, breaking an exact tie in favor of H64 primary.

## Development and test protocol

H81 validation assays are split into five deterministic target-disjoint outer folds. Within each outer-training partition, a standardized class-balanced logistic harm model with fixed `C=1` is fit for each enhancement. The action is eligible only when its calibrated harm probability is below a threshold selected from `{0.10, 0.20, 0.30, 0.40, 0.50}` by inner target-disjoint folds. Inner selection first requires at least 20% enhancement coverage and a relative material-harm reduction of at least 20% versus always using that enhancement, then maximizes macro assay Pearson with MAE as the tie-breaker. If no threshold qualifies, the fold emits H56 for every assay.

The cross-fitted validation predictions, feature rows, thresholds, and action choices are materialized before scoring. After this smoke, one all-validation certificate with two action-specific thresholds is frozen and applied unchanged to the already-open NTAB test predictions. Test outcomes are joined only after routed predictions and their SHA-256 hash are written; because the test was opened by H57/H65, this remains development evidence rather than a new sealed confirmation.

## Gates and stop rule

The H82 test gate requires at least 20% enhancement coverage, at least 25% relative reduction in material-harm rate versus always using H64 primary, routed macro assay Pearson at least H56 plus 0.005, routed row-level MAE no more than 1% above H56, and hardest-tier macro assay Pearson no worse than H56 minus 0.005. A 10,000-replicate target-cluster bootstrap interval is reported but is not a smoke gate.

All gates must pass before a ChEMBL37 prediction lock is authorized. A failed gate stops this exact certificate without threshold, feature, or action post-hoc tuning. No plots are generated and ChEMBL37 outcomes remain unread.

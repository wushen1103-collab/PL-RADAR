# H85 — SCoRE-MDR target-disjoint abstention smoke

## Reviewer question

Can a conformal risk-adjusted decision abstain from unreliable H64-primary affinity predictions at useful coverage, after output- and geometry-based model routing both fail?

## Frozen target split and risk

Use only the 22,302-row H81 validation ledger. Assign every `target_chembl_id` to one role with `int(sha256(target)[:8],16) % 10`: buckets 0–3 train the risk score, buckets 4–6 calibrate SCoRE, and buckets 7–9 form a target-disjoint pseudo-test. Before any outcome access, each role must contain at least 60 targets, 4,000 rows, all five novelty tiers, and at least two endpoints.

The deployed predictor is the fixed H64 primary. The bounded risk is `L=min(abs(primary-outcome)/3,1)` and the nominal marginal deployment risk is `alpha=gamma=0.10`. The risk score is a fixed ExtraTrees regressor with 400 trees, `max_depth=12`, `min_samples_leaf=20`, `max_features=0.8`, and seed 20260719. Its outcome-free row features are novelty-tier and endpoint indicators, similarity, log target support, the three seed predictions, seed mean and standard deviation, H56 and primary predictions, absolute full-mean/H56 disagreement, and absolute primary/H56 disagreement. Target IDs are split keys only and are not features.

## Exact SCoRE arms

The unweighted arm uses Proposition 4.4 of Bai and Jin (arXiv:2603.24704): a pseudo-test row with score `s` is deployed exactly when `(1 + sum_i L_i 1{s_i<=s})/(n_cal+1) <= alpha`.

The plug-in covariate-shift arm fits one fixed standardized logistic classifier to distinguish calibration from pseudo-test features, converts class odds to density-ratio weights, clips weights to `[0.1,10]`, and applies the Section-6 analogue `(w_test + sum_i w_i L_i 1{s_i<=s})/(w_test + sum_i w_i) <= alpha`. Because the density ratio is estimated on finite data, this arm is empirical/asymptotic evidence and must not be described as an exact finite-sample guarantee. A naive lowest-score selection at matched coverage is reported only as a utility control.

All risk scores, weights, and deployment decisions are materialized and hashed before pseudo-test outcomes are read. No threshold, alpha, risk cap, model, feature, split, or weight clip is selected from pseudo-test outcomes.

## Validation-only gates

The weighted arm must deploy at least 20% of pseudo-test rows, have realized marginal risk `mean(L*deploy) <= 0.10`, lower selected-row MAE by at least 20% versus H64 primary on all pseudo-test rows, and retain all five novelty tiers plus at least two endpoints. The risk score's pseudo-test Spearman with absolute error is diagnostic, not a gate.

All gates must pass before an unchanged temporal opened-test transport is separately preregistered. Failure closes this exact SCoRE score/weight recipe without pseudo-test tuning. H85 reads no opened-test or ChEMBL37 outcomes and generates no plots.

# H144 ChEMBL37 temporal negative-transfer benchmark v1

Freeze date: 2026-07-29, after H143 prediction materialization and hashing.

H144 is the single locked ChEMBL37 release-delta outcome read. Before reading
outcomes, it must verify that the H143 prediction SHA256 still matches the prediction
lock manifest and that H143 status is PASS. If either check fails, outcome
access is forbidden.

The benchmark evaluates the frozen methods:

- H56.
- H64 seed42, seed43, seed44.
- H64 full-seed mean.
- H63-style fixed mean.
- H64 primary.

The primary manuscript contrast is H64 primary versus H56. The report must
include macro assay Pearson, Spearman, MAE, RMSE, material-harm rate,
negative-transfer rate, target-cluster bootstrap confidence interval, endpoint
strata, novelty strata, target-family/class strata when available, and
decision-oriented top-10-percent/selection-regret metrics for assays with at
least 20 rows.

The material-harm definition remains frozen as:

- assay Pearson delta below -0.02, or
- MAE relative worsening above 2 percent.

The benchmark is confirmatory with respect to evaluation rules, not with
respect to desired direction. A negative or null aggregate result must be
reported rather than used to revise thresholds, routing, models, or inclusion
rules.

The three pre-lock mechanics-probe activity IDs are excluded from every H144
table. No plots are generated.

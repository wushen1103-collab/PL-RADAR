# H81 — BIB NTAB negative-transfer benchmark

## Reviewer question

Do common model enhancements improve protein–ligand affinity prediction consistently, or do aggregate gains hide assay-, endpoint-, and novelty-specific negative transfer?

## Frozen data and methods

The audit uses the 22,302 row ChEMBL36 NTAB validation reconstruction and only predictions already materialized before this protocol. The five-key identity is `target_chembl_id`, `assay_chembl_id`, `ligand_chembl_id`, `standard_type`, and `split`. Every cache must match the same keys one-to-one before outcomes are scored.

The frozen method ledger contains: H50 absolute and assay-centered predictors; H52 target-embedding predictor; H63 full-fpdesc seed 42, capacity router H56, and their fixed mean; H64 full-fpdesc seeds 42/43/44, their seed mean, and the fixed H64 primary blend. Exact duplicate prediction columns are checksum-audited and reported once in ranking tables while retaining their provenance links.

The preregistered parent-to-enhancement contrasts are centered versus absolute, target embedding versus centered, fixed H63 mean versus each parent, full-seed mean versus seed 42, and H64 primary versus each of H56 and full-seed mean. No method or assay may be removed because of its outcome.

## Metrics and biological strata

Eligible assays have at least 10 rows. The primary metric is macro assay Pearson; secondary metrics are macro assay Spearman, row-level MAE and RMSE. Results are reported overall and by ligand-novelty tier, endpoint (`IC50`, `Ki`, `Kd` when available), target, assay-size quartile, and target-support quartile. For every frozen contrast, report the paired assay delta, negative-transfer rate, material-harm rate (Pearson delta below -0.02 or MAE increase above 2%), win/tie/loss counts, and a 10,000-replicate target-cluster bootstrap interval. Seed instability is the per-assay spread and action-rank reversal across full-fpdesc seeds 42/43/44.

H81 passes as a benchmark artifact only if all prediction caches align, all values are finite, all five novelty tiers and at least two endpoints are represented, at least 500 assays are eligible, every frozen contrast is scored, and machine-readable raw and summary tables are written. Performance gates are deliberately absent: a negative result is valid benchmark evidence.

## Integrity and outputs

Validation outcomes are already-open development labels. This audit is retrospective and cannot support a sealed or universal SOTA claim. It writes a row-aligned ledger, assay-level table, contrast table, JSON summary, Markdown key findings, and suggested next experiments. No plots are generated. ChEMBL37 outcomes remain unread.

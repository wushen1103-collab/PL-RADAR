# H83 — Hidden-geometry safety-certificate smoke

## Reviewer question

Does source-model hidden geometry add outcome-free, target-transferable information for predicting when an NTAB ensemble enhancement will harm an assay?

## Frozen representation export

Use the exact H64 full-fpdesc checkpoints for seeds 42, 43, and 44 and the exact 22,302-row H81 validation ledger. For each checkpoint, export the second GELU hidden state of the official `AffinityModel` head. Project 2,048 dimensions to 64 with one fixed Gaussian matrix (`seed=20260719`, scale `1/sqrt(64)`) before assay aggregation. Checkpoint predictions must replay their H81 columns within `1e-5`; otherwise stop.

For each composite assay and seed, compute only outcome-free quantities: hidden norm mean/standard deviation, centroid norm, covariance trace, effective rank, top-eigenvalue share, alignment with the fixed output-head direction, and regression analogues of neural-collapse geometry. The latter split the model's own predictions into three deterministic rank tertiles, then compute within/between scatter ratio and deviation of centered pseudo-class centroid cosines from the three-class simplex value `-1/2`. Add across-seed mean, standard deviation, and range for every scalar. No outcome is read during geometry export.

## Frozen ablation and folds

The harm labels, conservative H56 action, full-seed-mean and H64-primary enhancement actions, thresholds, logistic model, and five target-disjoint outer folds are exactly H82. Evaluate three arms with identical folds: H82 metadata/output features, hidden geometry only, and their concatenation. Thresholds remain `{0.10,0.20,0.30,0.40,0.50}` and are chosen inside each outer-training partition under the H82 20% coverage and 20% conditional-harm-reduction constraints.

## Validation-only gates

The combined cross-fitted arm must achieve at least 20% enhancement coverage, at least 20% relative conditional-harm reduction versus always-primary, macro assay Pearson at least H56 plus 0.015, mean assay MAE no worse than H56, and hardest-tier macro Pearson no worse than H56 minus 0.005. It must also reduce conditional harm by at least 10 percentage points or increase routed Pearson by at least 0.005 versus the exact metadata/output arm at no lower coverage.

All gates must pass before any opened-test H84 protocol is allowed. Failure stops this geometry certificate without changing projection, tertiles, classifier, thresholds, or features. H83 reads opened validation outcomes only after geometry and action probabilities are materialized. It does not read opened test or ChEMBL37 outcomes and generates no plots.

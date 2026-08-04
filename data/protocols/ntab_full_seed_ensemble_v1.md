# H64 full-data seed ensemble smoke v1

Frozen on 2026-07-18 after H63 passed and before starting seeds 43/44 or reading
their metrics.  Seed 42 is the H59 five-epoch checkpoint.  Train seeds 43 and
44 from scratch with the identical official full-data count-ECFP4 plus 12
descriptor architecture, five-epoch schedule, batch size 256, and optimization
parameters; only seed and output directory change.  Launch both from one GPU
snapshot on distinct policy-free devices.  Each run gets eight loader workers,
so the CPU reserve remains well above 30 cores.

On all 22,302 official validation rows, form the unweighted mean of full-data
seeds 42/43/44.  The primary H64 prediction is then the unweighted arithmetic
mean of that full-data seed mean and the unchanged H56 routed three-seed mean
used by H63.  Do not search weights, choose checkpoints by test, add endpoint
rules, or use H62 predictions.

Every training curve must contain five finite validation epochs and reach at
least 0.28.  The full-data seed mean must improve seed 42 overall macro assay
Pearson by at least 0.01.  The primary H64 prediction must improve H63's fixed
mean by at least 0.005 overall, preserve its hardest-tier score within 0.005,
and cover identical rows/assays with finite predictions.  Passing authorizes
the identical fixed rule on the already-open NTAB test as a development
diagnostic, followed by outcome-free ChEMBL37 prediction preparation.  Failure
retires same-architecture seed scaling and activates the activity-cliff/bilevel
objective pivot.  No plot and no ChEMBL37 outcome access.

# H51 NTAB assay-balanced confident-ranking smoke v1

Frozen on 2026-07-18 after H50 failed and before H51 training or metric access. Reuse exactly H50's physical-train-row-group-0 pool, stable complete-assay 256,000-row selection, independently reconstructed 22,302-row ChEMBL 36 validation labels, cached features, neural PCM, seed, optimizer, batch size, and ten-epoch budget. Official NTAB test outcomes and released test predictions remain forbidden.

Restrict supervision to equality-relation training rows. Retain composite `(assay_chembl_id, standard_type)` groups with at least five retained rows and within-group pChEMBL standard deviation at least 0.5. Report capacity before training; if fewer than 2,000 assays or 30,000 rows survive, stop without a model.

Two predeclared branches are allowed:

1. `assay_z`: transform each retained group's pChEMBL to its within-group z-score and use squared error with each row weighted by inverse group size, so every assay contributes equal total loss.
2. `pair10`: form only within-assay ordered pairs separated by at least 1.0 pChEMBL (ten-fold affinity), at most 32 pairs per assay. For groups of at most 100 rows enumerate pairs; for larger groups use stable seed `20260718 + SHA256(group)`. Sort eligible pairs by SHA256 of public ligand keys and retain the first 32. Optimize logistic pairwise loss. Require at least 20,000 pairs across 1,000 assays.

The H50 ordinary absolute model is the fixed comparator. Evaluate unweighted macro per-assay Pearson on all 523 validation assays, paired-assay bootstrap with 10,000 draws, micro metrics, endpoints, and novelty tiers. A branch qualifies only with at least `+0.03` macro Pearson, bootstrap 95% lower bound above zero, and lowest-novelty macro delta no worse than `-0.01`. If both qualify, select the higher macro Pearson (ties within 0.002 prefer `pair10`). A qualifying branch authorizes a separately frozen larger smoke; it does not authorize test-label access. No plots.

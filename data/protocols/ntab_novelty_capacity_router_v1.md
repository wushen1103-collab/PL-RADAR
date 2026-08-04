# H54 NTAB ligand-novelty capacity router v1

Frozen on 2026-07-18 after H53 failed its hardest-tier gate and before computing any routed validation metric. Reuse only the already frozen H52 256k and H53 768k prediction vectors. For each row, use H52 if the official train-relative `max_sim_pre_2022` is strictly below `0.35`; otherwise use H53. The threshold is the benchmark's published hardest-tier boundary. No interpolation, threshold search, endpoint rule, confidence rule, sign flip, or refitting is allowed.

Compare the routed prediction with H52 on all 523 validation assays. H54 passes if unweighted macro per-assay Pearson improves by at least `+0.02`, the 10,000-draw paired-assay bootstrap 95% lower bound is positive, and the lowest-novelty macro delta is no worse than `-0.001` (numerical tolerance for an identical branch). Report tier, endpoint, micro, and routing counts without plots.

A pass authorizes locking both expert-training recipes and the router for prospective NTAB test prediction. It does not authorize test-outcome access; model checkpoints/predictions and a reliability score must first be generated, hashed, and committed. A failure retains H52 as the only eligible branch.

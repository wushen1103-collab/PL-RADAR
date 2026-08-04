# H53 NTAB target-embedding 3x scale smoke v1

Frozen on 2026-07-18 after H52 passed and before H53 feature generation, training, or metric access. Reuse H52 without architectural or optimization changes: complete composite-assay SHA-256 sampling, 2,048-count ECFP4, 12 descriptors, 512-dimensional fingerprint encoder, 256-dimensional learned target embedding, target/endpoint biases, sequence-nearest OOV mapping, global label standardization, seed `20260718`, batch 4,096, AdamW `0.002`, ten epochs, and no validation stopping.

Increase the cap from 256,000 to 768,000 rows, still entirely inside physical Parquet row group 0 whose split statistics and values are all `train`. Generate a separate feature cache and report selected assays, targets, unique ligands, exact/OOV validation target coverage, runtime, losses, endpoints, novelty tiers, and paired-assay bootstrap. The fixed comparator is H52's committed 256k prediction.

H53 passes only if macro per-assay Pearson improves by at least `+0.02`, the paired-assay bootstrap 95% lower bound is positive, and lowest-novelty macro delta is no worse than `-0.01`. A pass authorizes independent reconstruction of the remaining official train rows and a frozen full-scale model; a failure stops scaling at H52. Test outcomes and released test predictions remain forbidden. No plots.

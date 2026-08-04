# H56 NTAB three-seed uncertainty confirmation v1

Frozen on 2026-07-18 after H55 failed and before training additional seeds. Train the already frozen H52 256k and H53 768k recipes at seeds `20260718`, `20260719`, and `20260720`. Data, features, target/OOV maps, architecture, optimizer, batch size, and ten epochs are identical. For each seed apply H54 unchanged: the 256k prediction below similarity 0.35 and the 768k prediction otherwise.

The primary point prediction is the arithmetic mean of the three routed predictions. It must be no worse than H54 by more than 0.005 macro per-assay Pearson and no worse by more than 0.005 on the hardest tier. The primary risk is the raw population standard deviation of those three routed predictions. Do not mix it with H55, rank-normalize it, flip its sign, or add endpoint/tier rules.

Risk passes with error Spearman at least `0.20`, random-order-normalized AURC gain at least `5%`, low-risk-half MAE gain at least `10%`, and 2,000-draw composite-assay bootstrap AURC-gain lower bound above zero. A full pass promotes the routed ensemble mean and raw standard deviation for test locking. Point non-inferiority with risk failure locks the mean but marks uncertainty exploratory. Test outcomes and released test predictions remain forbidden; no plots.

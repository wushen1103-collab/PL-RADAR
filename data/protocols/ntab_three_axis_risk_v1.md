# H55 NTAB three-axis selective-risk validation v1

Frozen on 2026-07-18 after H54 passed and before computing any H55 risk metric. The point predictor is unchanged H54. Define three label-free axes per validation row:

1. ligand novelty deficit: `1 - max_sim_pre_2022`;
2. capacity disagreement: absolute H52-minus-H53 prediction difference;
3. target support deficit under the selected expert: zero for an exact training target, otherwise `1 - cosine` for that expert's already frozen deterministic sequence-nearest mapping.

Convert each axis independently to an average-tie percentile rank over the evaluation cohort and take their equal mean. Do not flip signs, reweight axes, add endpoint/tier rules, or try a component subset. The identical transforms and directions will be used on test metadata/predictions.

Primary validation gates are Spearman correlation with H54 absolute error at least `0.20`, random-order-normalized AURC gain at least `5%`, lowest-risk-half MAE improvement at least `10%`, and a 2,000-draw composite-assay bootstrap 95% lower bound above zero for AURC gain. Report individual-axis diagnostics, coverage values from 10% through 100%, endpoint/tier summaries, and integrity without plots. A pass promotes the risk score for the prospective test lock. A failure locks H54 point predictions but labels H55 risk exploratory.

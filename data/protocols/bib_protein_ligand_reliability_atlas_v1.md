# H86 — BIB protein–ligand reliability atlas

## Reviewer question

Are the negative-transfer pockets in H81 biologically structured, and do the same aggregate-versus-frontier reversals recur across independent protein–ligand evaluation environments?

## Frozen NTAB biological audit

Join the exact 22,302-row H81 ledger to `targets.parquet` (`target_class`, `target_family`, `organism`, `gene_name`) and validation-only activity metadata (`mw_freebase`). Require a one-to-one activity join and a many-to-one target join before scoring. Preserve the ten H81 methods and seven parent-to-enhancement contrasts unchanged.

For every method, report eligible-assay macro Pearson, macro Spearman, and mean assay MAE by novelty tier, endpoint, target class, target family, organism, molecular-weight quartile, assay-size quartile, and proper-train target-support quartile. A biological stratum is reportable with at least five eligible assays and three distinct targets. For every H81 contrast, report paired mean Pearson delta, material-harm rate, benefit rate, and target-cluster bootstrap interval within every reportable stratum. Also materialize a case table for the ten most harmful and ten most beneficial primary-versus-H56 target families without post-hoc refitting.

## Frozen cross-environment synthesis

Mechanically summarize existing, already classified evidence without pooling incompatible rows:

- NTAB validation H81 and opened test H65;
- exploratory post-training OpenBind GEMS evaluation;
- one-shot sealed BindingDB H48 evaluation.

For each environment record role/classification, rows or compounds, primary method/comparator, MAE and rank effects, uncertainty/selective effect when available, the strongest positive result, the preregistered failure pocket, and whether a SOTA/safety gate passed. Development, exploratory, and sealed evidence must remain visibly distinct; no meta-analytic effect is allowed.

## Artifact gates

H86 passes as a benchmark artifact only if all 22,302 NTAB rows map to molecular weight and target annotation, at least five target families and five target classes are reportable, all five novelty tiers and three endpoints remain present, all seven H81 contrasts are scored, all three external environments are represented with their original classifications, raw and summary tables plus key findings and suggested next experiments are written, and no plots or ChEMBL37 outcomes are produced.

H86 is an analysis/benchmark contribution, not a new model or universal SOTA claim. Negative and mixed strata are primary evidence and cannot be removed because of outcome.

# PL-RADAR

This repository contains the reproducibility code for **PL-RADAR** (Protein--Ligand Reliability Attribution under Distribution and Assay Risk), an assay-level audit for protein--ligand affinity-prediction comparisons. The analysis reports aggregate accuracy together with paired assay-level effects, descriptive-harm rates, uncertainty, and decision-level changes.

## What is included

- executable scripts for the NTAB, locked ChEMBL37, robustness, common-cohort multi-model, and strict target-disjoint analyses;
- frozen analysis configurations and human-readable protocols;
- compact JSON result manifests for the reported runs; and
- regression tests for the temporal lock and NTAB robustness suite.

The repository deliberately excludes raw bioactivity records, sealed outcomes, trained weights, cached features, row-level predictions, logs, virtual environments, and third-party repositories. Those assets are large, may be governed by their upstream terms, and are not required to inspect the implementation. Result manifests retain only compact aggregate metadata and summaries.

## Versioned submission artifact and reproducibility boundary

The manuscript-submission source is tagged `v1.0.1-submission`. It contains the executable workflow, frozen configurations, analysis protocols, compact aggregate manifests, and tests used to audit implementation and analysis scope. The code is released under the [MIT License](LICENSE).

The repository is intentionally not an archival release of raw bioactivity data, trained weights, cached features, sealed outcomes, or row-level predictions. ChEMBL and NTAB retain their own data terms, while outcome-free prediction locking requires that the locked artifacts are not redistributed as an editable benchmark. The documented workflow permits procedural regeneration from the external inputs listed below; exact byte-level recreation of the locked prediction files additionally requires the original prediction bundles or retraining under the recorded environment and seeds.

## Environment

Python 3.11 is required. Install the core dependencies with:

```bash
python -m pip install -r requirements/base.txt
```

The NTAB neural-model and ChEMBL37 prediction-lock workflows additionally require a compatible PyTorch installation. A CUDA-oriented pin file is provided in `requirements/torch-cu124.txt`; install the appropriate PyTorch build for the local platform before running GPU workflows.

## External inputs

All scripts resolve their project root relative to the script location. Obtain external datasets and software under their original licenses, then place them below the ignored paths shown in `.gitignore`:

- NTAB software: [`bamattsson/ntab`](https://github.com/bamattsson/ntab), pinned in the original study to commit `ca9019a9b9f1ffaf7727834f716bfa347247802f`;
- NTAB activity and target files: follow the upstream NTAB release instructions and materialize the required tables under `external/ntab_data/` and `external/ntab_cache/`;
- ChEMBL37 metadata and activity records: retrieve from the public ChEMBL release/API subject to its terms; and
- OpenBind and BindingDB auxiliary evidence: retrieve from their original sources and keep them outside version control.

The protocol files identify the required input tables, split rules, prediction locks, and output contracts. No outcome labels should be used before the relevant prediction-lock stage.

## Reproduction order

The main NTAB and ChEMBL37 workflows are staged. Run each stage only after its listed inputs have been materialized.

```bash
# NTAB preparation and frozen predictor workflow
python scripts/96_audit_ntab_capacity.py
python scripts/98_reconstruct_ntab_validation_labels.py
python scripts/99_run_ntab_validation_multismoke.py
python scripts/110_preprocess_ntab_full_fpdesc.py
python scripts/119_evaluate_ntab_full_seed_ensemble.py

# Paired assay audit, robustness, and released ChEMBL37 comparison
python scripts/137_build_bib_ntab_negative_transfer_benchmark.py
python scripts/143_lock_chembl37_temporal_predictions.py
python scripts/144_evaluate_chembl37_temporal_benchmark.py
python scripts/145_build_bib_ntab_p0_robustness_suite.py

# Extended reliability analyses
python scripts/149_expand_ntab_reliability_audit.py
python scripts/150_prepare_ntab_unified_multimodel_benchmark.py
python scripts/152_run_ntab_ecfp_xgboost.py
python scripts/156_run_ntab_sequence_cnn_baseline.py
python scripts/154_prepare_chemprop_descriptors.py
python scripts/157_evaluate_ntab_chemprop.py
python scripts/158_build_ntab_unified_multimodel_reliability.py
python scripts/162_summarize_common_cohort_contrasts.py
python scripts/163_export_manuscript_statistics.py --manifest results/manifests/h161_chembl37_joint_harm_bootstrap.json --output chembl37_primary_statistics.tex
```

For the locked ChEMBL37 release-held-out ledger, run `scripts/161_build_chembl37_joint_harm_bootstrap.py` only after the prediction lock and its archived outcome join are available. Both scripts are post-prediction analyses: they train no models and retain no raw activity data in this repository.

The strict target-disjoint stress test is executed by scripts 151, 153, 155, 159, and 160 after the common NTAB resources are available. The full dependency order and analysis contracts are in `data/protocols/`.

## Reported-result manifests

`results/manifests/` contains compact, non-sensitive JSON summaries of completed analyses. They provide a quick integrity check of run scope, row/assay counts, locks, and aggregate outputs without releasing row-level predictions or source records.

## Reuse and attribution

Please cite the associated PL-RADAR manuscript when using this implementation. External datasets and third-party software remain subject to their original licenses and terms.

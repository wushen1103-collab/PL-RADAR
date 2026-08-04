#!/usr/bin/env python3
"""H151: metadata-only capacity audit for strict NTAB target-disjoint cohorts.

For every eligible H50 validation target, the script excludes that target ID
from the H50 S1 training reference, estimates its nearest protein neighbour
with a global-alignment shortlist, then reports the exact global identity of
the best shortlisted sequence.  No pChEMBL outcome is read.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from Bio import Align


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
OUT = ROOT / "artifacts/tables/h151_ntab_target_disjoint_capacity.csv"
RESULT = ROOT / "experiments/h151_ntab_target_disjoint_capacity.json"
REFERENCE_SEQUENCES: dict[str, str] = {}
SHORTLIST = 32


def load_h50():
    path = ROOT / "scripts/99_run_ntab_validation_multismoke.py"
    spec = importlib.util.spec_from_file_location("h50_for_h151", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import H50 selection function")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.1
    return aligner


def alignment_identity(left: str, right: str, aligner: Align.PairwiseAligner) -> float:
    alignment = aligner.align(left, right)[0]
    positions = alignment.indices
    both = (positions[0] >= 0) & (positions[1] >= 0)
    matches = sum(left[i] == right[j] for i, j in zip(positions[0, both], positions[1, both]))
    return float(matches / positions.shape[1]) if positions.shape[1] else 0.0


def init_worker(reference: dict[str, str]) -> None:
    global REFERENCE_SEQUENCES
    REFERENCE_SEQUENCES = reference


def nearest_reference(item: tuple[str, str]) -> dict[str, object]:
    target, sequence = item
    aligner = make_aligner()
    # Scoring all reference sequences is inexpensive C-level dynamic
    # programming. Exact identities are then calculated for the fixed best-32
    # shortlist rather than treating a k-mer proxy as a sequence threshold.
    scored = heapq.nlargest(
        SHORTLIST,
        ((aligner.score(sequence, ref_sequence), ref_target, ref_sequence) for ref_target, ref_sequence in REFERENCE_SEQUENCES.items()),
        key=lambda row: (row[0], row[1]),
    )
    exact = [(alignment_identity(sequence, ref_sequence, aligner), ref_target, score) for score, ref_target, ref_sequence in scored]
    identity, nearest_target, alignment_score = max(exact, key=lambda row: (row[0], row[1]))
    return {
        "target_chembl_id": target,
        "nearest_train_target_chembl_id": nearest_target,
        "max_global_sequence_identity": identity,
        "best_alignment_score": float(alignment_score),
        "shortlist_size": int(len(scored)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise ValueError("H151 permits 1--8 workers to preserve shared capacity")
    if OUT.exists() or RESULT.exists():
        raise RuntimeError("H151 outputs already exist; refusing to overwrite")
    h50 = load_h50()
    parquet = pq.ParquetFile(ACTIVITIES)
    train_meta = parquet.read_row_group(
        0,
        columns=["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"],
    ).to_pandas()
    if set(train_meta.split.astype(str)) != {"train"}:
        raise RuntimeError("H151 H50 training row group is not train-only")
    h50_train = h50.select_complete_assays(train_meta, 256000)
    val = pq.read_table(
        ACTIVITIES,
        columns=["target_chembl_id", "assay_chembl_id", "standard_type", "split", "max_sim_pre_2022"],
    ).to_pandas()
    val = val.loc[val.split.astype(str).str.startswith("val_")].copy()
    val["composite_assay"] = val.assay_chembl_id.astype(str) + "|" + val.standard_type.astype(str)
    eligible = val.groupby("composite_assay", sort=True).filter(lambda group: len(group) >= 10)
    targets = pq.read_table(
        TARGETS,
        columns=["target_chembl_id", "target_family", "target_class", "sequence"],
    ).to_pandas()
    targets = targets.dropna(subset=["sequence"]).sort_values(["target_chembl_id", "sequence"], kind="mergesort").drop_duplicates("target_chembl_id")
    target_meta = targets.set_index("target_chembl_id")
    candidate_targets = sorted(set(eligible.target_chembl_id.astype(str)))
    missing = sorted(set(candidate_targets) - set(target_meta.index.astype(str)))
    if missing:
        raise RuntimeError(f"missing sequences for {len(missing)} eligible validation targets")
    candidate_set = set(candidate_targets)
    train = h50_train.loc[~h50_train.target_chembl_id.astype(str).isin(candidate_set)].copy()
    train_targets = sorted(set(train.target_chembl_id.astype(str)))
    reference = {
        target: str(target_meta.loc[target, "sequence"])
        for target in train_targets
        if target in target_meta.index and str(target_meta.loc[target, "sequence"])
    }
    if len(reference) < 1000:
        raise RuntimeError(f"insufficient target-disjoint training references: {len(reference)}")
    tasks = [(target, str(target_meta.loc[target, "sequence"])) for target in candidate_targets]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(reference,)) as pool:
        sequence_rows = list(pool.map(nearest_reference, tasks, chunksize=1))
    sequence_audit = pd.DataFrame.from_records(sequence_rows)
    assay = (
        eligible.groupby(["target_chembl_id", "composite_assay", "standard_type"], sort=True)
        .agg(rows=("split", "size"), mean_nearest_train_tanimoto=("max_sim_pre_2022", "mean"), min_nearest_train_tanimoto=("max_sim_pre_2022", "min"))
        .reset_index()
        .rename(columns={"standard_type": "endpoint"})
    )
    assay = assay.merge(sequence_audit, on="target_chembl_id", how="inner", validate="many_to_one")
    assay = assay.merge(
        targets[["target_chembl_id", "target_family", "target_class"]], on="target_chembl_id", how="left", validate="many_to_one"
    )
    train_families = set(target_meta.loc[[target for target in train_targets if target in target_meta.index], "target_family"].dropna().astype(str))
    assay["family_relation"] = np.where(assay.target_family.astype(str).isin(train_families), "family-near", "family-far")
    assay["ligand_shift_tier"] = pd.cut(
        assay.mean_nearest_train_tanimoto,
        bins=[-np.inf, 0.35, 0.50, 0.70, 1.0],
        labels=["0.00-0.35", "0.35-0.50", "0.50-0.70", "0.70-1.00"],
        include_lowest=True,
    ).astype(str)
    for threshold in (0.90, 0.50, 0.30):
        assay[f"eligible_identity_lt_{int(threshold * 100)}"] = assay.max_global_sequence_identity < threshold
    OUT.parent.mkdir(parents=True, exist_ok=True)
    assay.to_csv(OUT, index=False)
    capacity = {}
    for threshold in (0.90, 0.50, 0.30):
        subset = assay.loc[assay[f"eligible_identity_lt_{int(threshold * 100)}"]]
        capacity[str(threshold)] = {
            "eligible_assays": int(len(subset)),
            "eligible_targets": int(subset.target_chembl_id.nunique()),
            "eligible_rows": int(subset.rows.sum()),
            "family_near_assays": int((subset.family_relation == "family-near").sum()),
            "family_far_assays": int((subset.family_relation == "family-far").sum()),
            "ligand_shift_tiers": {str(k): int(v) for k, v in subset.ligand_shift_tier.value_counts().sort_index().items()},
            "satisfies_50_to_100_assay_target": bool(50 <= len(subset) <= 100),
        }
    state = {
        "protocol": "data/protocols/h151_ntab_target_disjoint_capacity_v1.md",
        "classification": "metadata_only_target_disjoint_capacity_audit",
        "outcome_columns_read": [],
        "h50_s1_train_rows_before_target_holdout": int(len(h50_train)),
        "training_rows_after_holding_all_candidates": int(len(train)),
        "training_targets_after_holding_all_candidates": int(len(reference)),
        "validation_eligible_assays": int(len(assay)),
        "validation_eligible_targets": int(assay.target_chembl_id.nunique()),
        "global_alignment": {
            "mode": "global",
            "match": 1.0,
            "mismatch": 0.0,
            "gap_open": -1.0,
            "gap_extend": -0.1,
            "identity_denominator": "aligned columns including gaps",
            "shortlist_size": SHORTLIST,
        },
        "capacity_by_identity_threshold": capacity,
        "output": str(OUT.relative_to(ROOT)),
        "output_sha256": sha256(OUT),
        "gates": {
            "exact_h50_s1_train_cap_before_target_holdout": len(h50_train) == 256000,
            "nonoverlapping_target_ids": not bool(set(train.target_chembl_id.astype(str)) & candidate_set),
            "all_eligible_targets_have_sequences": not missing,
            "no_outcome_columns_read": True,
        },
        "plots_generated": 0,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

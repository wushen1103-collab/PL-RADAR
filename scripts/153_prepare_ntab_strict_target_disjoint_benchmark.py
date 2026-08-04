#!/usr/bin/env python3
"""H153: lock a 100-assay, <30% identity target-disjoint NTAB cohort."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
VAL_LABELS = ROOT / "external/ntab_cache/h50_validation_labels_ch36.parquet"
CAPACITY = ROOT / "artifacts/tables/h151_ntab_target_disjoint_capacity.csv"
OUT = ROOT / "artifacts/h153_ntab_target_disjoint_inputs"
RESULT = ROOT / "experiments/h153_ntab_strict_target_disjoint_preparation.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def load_module(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_rank(assay: str) -> str:
    return hashlib.sha256(f"h153-strict-target-disjoint-v1|{assay}".encode()).hexdigest()


def export(frame: pd.DataFrame, output: Path) -> None:
    row = frame.copy().reset_index(drop=True)
    row.insert(0, "row_id", np.arange(len(row), dtype=np.int64))
    row = row.rename(columns={"canonical_smiles": "smiles", "pchembl_value": "pchembl"})
    row.to_csv(output, index=False, columns=["row_id", *KEYS, "composite_assay", "smiles", "pchembl"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assays", type=int, default=100)
    args = parser.parse_args()
    if args.assays != 100:
        raise ValueError("H153 fixes exactly 100 assays before reading labels")
    if OUT.exists() or RESULT.exists():
        raise RuntimeError("H153 outputs already exist; refusing to overwrite")
    if not CAPACITY.is_file():
        raise RuntimeError("H153 requires completed H151 capacity audit")
    capacity = pd.read_csv(CAPACITY)
    candidates = capacity.loc[capacity.eligible_identity_lt_30].copy()
    if len(candidates) < args.assays:
        raise RuntimeError(f"H153 strict <30% capacity is {len(candidates)}, below {args.assays}")
    candidates["selection_hash"] = candidates.composite_assay.astype(str).map(stable_rank)
    selected = candidates.sort_values(["selection_hash", "composite_assay"], kind="mergesort").head(args.assays).copy()
    selected_assays = set(selected.composite_assay.astype(str))
    selected_targets = set(selected.target_chembl_id.astype(str))
    h50 = load_module("h50_for_h153", "99_run_ntab_validation_multismoke.py")
    h150 = load_module("h150_for_h153", "150_prepare_ntab_unified_multimodel_benchmark.py")
    parquet = pq.ParquetFile(ACTIVITIES)
    train_meta = parquet.read_row_group(
        0,
        columns=["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split", "canonical_smiles", "pchembl_value_filled"],
    ).to_pandas()
    if set(train_meta.split.astype(str)) != {"train"}:
        raise RuntimeError("H153 source training row group is not train-only")
    h50_train = h50.select_complete_assays(train_meta.rename(columns={"pchembl_value_filled": "pchembl_value"}), 256000)
    train = h50_train.loc[~h50_train.target_chembl_id.astype(str).isin(selected_targets)].copy()
    val_meta = pq.read_table(ACTIVITIES, columns=[*KEYS, "canonical_smiles"]).to_pandas()
    validation = val_meta.loc[val_meta.split.astype(str).str.startswith("val_")].copy()
    validation["composite_assay"] = validation.assay_chembl_id.astype(str) + "|" + validation.standard_type.astype(str)
    test = validation.loc[validation.composite_assay.astype(str).isin(selected_assays)].copy()
    labels = pd.read_parquet(VAL_LABELS)
    test = test.merge(labels[[*KEYS, "pchembl_value"]], on=KEYS, how="inner", validate="one_to_one")
    if len(test.composite_assay.unique()) != args.assays or test.groupby("composite_assay").size().min() < 10:
        raise RuntimeError("H153 selected assays are not intact after label reconstruction")
    if set(train.target_chembl_id.astype(str)) & selected_targets:
        raise RuntimeError("H153 target ID overlap between training and test")
    targets = pq.read_table(TARGETS, columns=["target_chembl_id", "sequence"]).to_pandas()
    targets = targets.dropna(subset=["sequence"]).sort_values(["target_chembl_id", "sequence"], kind="mergesort").drop_duplicates("target_chembl_id")
    sequences = dict(zip(targets.target_chembl_id.astype(str), targets.sequence.astype(str)))
    train_context = h150.context_matrix(train, sequences, h50)
    test_context = h150.context_matrix(test, sequences, h50)
    OUT.mkdir(parents=True)
    export(train, OUT / "train.csv")
    export(test, OUT / "test.csv")
    np.save(OUT / "train_context.npy", train_context)
    np.save(OUT / "test_context.npy", test_context)
    selected.to_csv(OUT / "test_assay_strata.csv", index=False)
    state = {
        "protocol": "data/protocols/h153_ntab_strict_target_disjoint_benchmark_v1.md",
        "classification": "strict_target_disjoint_heldout_evaluation_preparation",
        "identity_threshold": "max global sequence identity < 0.30",
        "selection": "first 100 assays under a fixed SHA256 rank; no outcome used in selection",
        "source_h151_sha256": sha256(CAPACITY),
        "train_rows_before_target_holdout": int(len(h50_train)),
        "train_rows_after_target_holdout": int(len(train)),
        "test_rows": int(len(test)),
        "test_assays": int(test.composite_assay.nunique()),
        "test_targets": int(test.target_chembl_id.nunique()),
        "test_identity_max": float(selected.max_global_sequence_identity.max()),
        "test_identity_median": float(selected.max_global_sequence_identity.median()),
        "family_relation": {str(k): int(v) for k, v in selected.family_relation.value_counts().items()},
        "ligand_shift_tier": {str(k): int(v) for k, v in selected.ligand_shift_tier.value_counts().items()},
        "outputs": {path.name: {"sha256": sha256(path), "bytes": int(path.stat().st_size)} for path in sorted(OUT.iterdir())},
        "gates": {
            "exactly_100_assays": int(test.composite_assay.nunique()) == 100,
            "all_assays_n_at_least_10": bool(test.groupby("composite_assay").size().min() >= 10),
            "target_ids_disjoint": not bool(set(train.target_chembl_id.astype(str)) & selected_targets),
            "all_sequence_identities_below_0p30": bool((selected.max_global_sequence_identity < 0.30).all()),
            "all_three_endpoints_present": set(test.standard_type.astype(str)) == {"IC50", "Kd", "Ki"},
        },
        "plots_generated": 0,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

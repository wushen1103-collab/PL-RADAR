#!/usr/bin/env python3
"""Audit the official NTAB benchmark without reading outcomes or predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
MANIFEST = ROOT / "data/manifests/ntab_202606_capacity_v1.json"
ACTIVITIES_MD5 = "da3a765460346d002a85bf127cc8cad6"
TARGETS_MD5 = "f33b4ec85b98743d02d52b38b8280c47"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(frame: pd.DataFrame) -> dict[str, int | dict[str, int]]:
    return {
        "rows": int(len(frame)),
        "assays": int(frame["assay_chembl_id"].nunique()),
        "targets": int(frame["target_chembl_id"].nunique()),
        "ligands": int(frame["ligand_chembl_id"].nunique()),
        "endpoints": {str(k): int(v) for k, v in frame["standard_type"].value_counts().items()},
    }


def main() -> None:
    if md5(ACTIVITIES) != ACTIVITIES_MD5 or md5(TARGETS) != TARGETS_MD5:
        raise RuntimeError("official NTAB file hash mismatch")
    activity_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id",
        "standard_type", "split", "doc_year", "max_sim_pre_2023", "canonical_smiles",
    ]
    target_columns = [
        "target_chembl_id", "uniprot_id", "gene_name", "target_class",
        "target_family", "organism", "target_name", "sequence",
    ]
    forbidden = {"pchembl_value_filled", "pchembl_value", "standard_value", "pred_pchembl"}
    if forbidden.intersection(activity_columns + target_columns):
        raise RuntimeError("outcome entered NTAB capacity projection")
    activities = pq.read_table(ACTIVITIES, columns=activity_columns).to_pandas()
    targets = pq.read_table(TARGETS, columns=target_columns).to_pandas()
    duplicate_rows = int(targets["target_chembl_id"].duplicated(keep=False).sum())
    duplicate_ids = int(targets.loc[targets["target_chembl_id"].duplicated(keep=False), "target_chembl_id"].nunique())
    profile = targets.groupby("target_chembl_id", dropna=False).agg(
        sequence_variants=("sequence", lambda values: values.fillna("").astype(str).nunique()),
        uniprot_variants=("uniprot_id", lambda values: values.fillna("").astype(str).nunique()),
    )
    conflicts = profile[(profile["sequence_variants"] > 1) | (profile["uniprot_variants"] > 1)]
    test_target_ids = set(
        activities.loc[activities["split"].fillna("").astype(str).str.startswith("test_"), "target_chembl_id"]
    )
    test_conflicts = conflicts.loc[conflicts.index.intersection(test_target_ids)]
    if len(test_conflicts):
        raise RuntimeError(f"{len(test_conflicts)} NTAB test target IDs map to conflicting sequence/UniProt records")
    targets = targets.sort_values(["target_chembl_id", "uniprot_id", "sequence"], kind="mergesort")
    targets = targets.drop_duplicates("target_chembl_id", keep="first")
    activities["split"] = activities["split"].fillna("").astype(str)
    train = activities[activities["split"] == "train"]
    val = activities[activities["split"].str.startswith("val_")]
    test = activities[activities["split"].str.startswith("test_")].copy()
    test = test.merge(targets[["target_chembl_id", "sequence"]], on="target_chembl_id", how="left", validate="many_to_one")
    hard = test[test["split"] == "test_sim_0.00_0.35"]
    tiers = {str(name): summary(group) for name, group in test.groupby("split", sort=True)}
    test_summary, hard_summary = summary(test), summary(hard)
    endpoints = set(test_summary["endpoints"])
    gates = {
        "test_rows_at_least_1000": test_summary["rows"] >= 1000,
        "test_assays_at_least_30": test_summary["assays"] >= 30,
        "test_targets_at_least_20": test_summary["targets"] >= 20,
        "test_ligands_at_least_500": test_summary["ligands"] >= 500,
        "all_three_endpoints": {"Ki", "Kd", "IC50"}.issubset(endpoints),
        "hard_rows_at_least_200": hard_summary["rows"] >= 200,
        "hard_assays_at_least_10": hard_summary["assays"] >= 10,
        "hard_targets_at_least_10": hard_summary["targets"] >= 10,
        "test_smiles_complete": bool(test["canonical_smiles"].fillna("").str.strip().ne("").all()),
        "test_target_sequence_complete": bool(test["sequence"].fillna("").str.strip().ne("").all()),
    }
    state = {
        "protocol": "data/protocols/ntab_capacity_v1.md",
        "classification": "label_free_external_benchmark_capacity",
        "outcome_columns_read": [],
        "baseline_prediction_files_read": [],
        "source": {"zenodo_record": "19665374", "activities_md5": ACTIVITIES_MD5, "targets_md5": TARGETS_MD5},
        "target_key_audit": {
            "duplicate_rows": duplicate_rows,
            "duplicate_ids": duplicate_ids,
            "conflicting_sequence_or_uniprot_ids": int(len(conflicts)),
            "conflicting_test_ids": int(len(test_conflicts)),
            "deterministic_test_key_collapse": True,
        },
        "train": summary(train),
        "validation": summary(val),
        "test": test_summary,
        "hardest_test_tier": hard_summary,
        "test_tiers": tiers,
        "gates": gates,
        "status": "PASS" if all(gates.values()) else "FAIL",
        "plots_generated": 0,
    }
    MANIFEST.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))
    if state["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

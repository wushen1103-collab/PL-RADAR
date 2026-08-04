#!/usr/bin/env python3
"""H61 outcome-blind capacity audit for target-aware dual-scale adaptation."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


ENDPOINT_INDEX = {"IC50": 0, "Ki": 1, "Kd": 2}
ALLOWED_VALIDATION_COLUMNS = {
    "target_chembl_id",
    "assay_chembl_id",
    "ligand_chembl_id",
    "standard_type",
    "split",
    "max_sim_pre_2022",
    "canonical_smiles",
}


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-parquet", type=Path, required=True)
    parser.add_argument("--targets-parquet", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers > 64 or (mp.cpu_count() - args.workers) < 30:
        raise RuntimeError("CPU policy violation")
    started = time.perf_counter()

    schema_names = set(pq.read_schema(args.validation_parquet).names)
    missing = ALLOWED_VALIDATION_COLUMNS - schema_names
    if missing:
        raise RuntimeError(f"validation metadata missing {sorted(missing)}")
    validation = pq.read_table(
        args.validation_parquet, columns=sorted(ALLOWED_VALIDATION_COLUMNS)
    ).to_pandas()
    hard = validation.loc[validation.split == "val_sim_0.00_0.35"].copy()
    hard["composite_assay"] = hard.assay_chembl_id + "|" + hard.standard_type
    assay_sizes = hard.composite_assay.value_counts()
    hard = hard.loc[hard.composite_assay.isin(assay_sizes[assay_sizes >= 10].index)].copy()

    target_columns = ["target_chembl_id", "uniprot_id"]
    targets = pq.read_table(args.targets_parquet, columns=target_columns).to_pandas()
    targets = targets.sort_values(target_columns, kind="mergesort").drop_duplicates(
        "target_chembl_id", keep="first"
    )
    hard = hard.merge(targets, on="target_chembl_id", how="left", validate="many_to_one")
    target_index = json.loads((args.data_dir / "target_index.json").read_text())
    oov_path = args.data_dir / "oov_target_mapping.json"
    oov = json.loads(oov_path.read_text()) if oov_path.exists() else {}

    def resolve(accession: str) -> int:
        mapped = oov.get(accession, accession)
        if isinstance(mapped, dict):
            mapped = mapped.get("mapped_target", mapped.get("target", accession))
        if mapped not in target_index:
            raise RuntimeError(f"unresolved target accession {accession}")
        return int(target_index[mapped])

    if hard.uniprot_id.isna().any():
        raise RuntimeError("hard validation target lacks UniProt mapping")
    hard["target_idx"] = hard.uniprot_id.map(resolve)
    hard["endpoint_idx"] = hard.standard_type.map(ENDPOINT_INDEX)

    train = np.load(args.data_dir / "train.npz", allow_pickle=True)
    forbidden_accessed = False
    train_target = train["target_indices"]
    train_endpoint = train["standard_type_indices"]
    train_ligand = train["ligand_ids"]
    train_smiles = train["smiles"]
    train_fp_index = train["fp_indices"]
    needed_pairs = sorted(
        set(zip(hard.target_idx.astype(int), hard.endpoint_idx.astype(int)))
    )
    candidate_mask = np.zeros(len(train_target), dtype=bool)
    for target_idx, endpoint_idx in needed_pairs:
        candidate_mask |= (train_target == target_idx) & (train_endpoint == endpoint_idx)
    candidate = pd.DataFrame(
        {
            "target_idx": train_target[candidate_mask].astype(int),
            "endpoint_idx": train_endpoint[candidate_mask].astype(int),
            "ligand_id": train_ligand[candidate_mask].astype(str),
            "smiles": train_smiles[candidate_mask].astype(str),
            "fp_index": train_fp_index[candidate_mask].astype(int),
        }
    ).drop_duplicates(["target_idx", "endpoint_idx", "ligand_id"])
    unique_smiles = candidate[["ligand_id", "smiles"]].drop_duplicates("ligand_id")
    with mp.Pool(args.workers) as pool:
        scaffolds = pool.map(scaffold, unique_smiles.smiles.tolist(), chunksize=256)
    unique_smiles["scaffold"] = scaffolds
    candidate = candidate.merge(
        unique_smiles[["ligand_id", "scaffold"]], on="ligand_id", how="left", validate="many_to_one"
    )
    candidate = candidate.loc[candidate.scaffold != ""].copy()

    group_rows = []
    for (target_idx, endpoint_idx), group in candidate.groupby(
        ["target_idx", "endpoint_idx"], sort=True
    ):
        scaffold_sizes = group.groupby("scaffold").ligand_id.nunique()
        row = {
            "target_idx": int(target_idx),
            "endpoint_idx": int(endpoint_idx),
            "source_rows": int(len(group)),
            "source_molecules": int(group.ligand_id.nunique()),
            "source_scaffolds": int(group.scaffold.nunique()),
            "proxy_eligible_scaffolds": int((scaffold_sizes >= 5).sum()),
        }
        row["capacity_pass"] = (
            row["source_rows"] >= 256
            and row["source_molecules"] >= 128
            and row["source_scaffolds"] >= 16
            and row["proxy_eligible_scaffolds"] >= 4
        )
        group_rows.append(row)
    group_capacity = pd.DataFrame(group_rows)
    hard = hard.merge(
        group_capacity,
        on=["target_idx", "endpoint_idx"],
        how="left",
        validate="many_to_one",
    )
    feasible = hard.loc[hard.capacity_pass.fillna(False)].copy()
    feasible_assays = feasible.groupby("composite_assay").filter(lambda frame: len(frame) >= 10)
    counts = {
        "raw_hard_rows": int(len(validation.loc[validation.split == "val_sim_0.00_0.35"])),
        "raw_hard_assays_at_least_10": int(hard.composite_assay.nunique()),
        "audited_target_endpoint_groups": int(len(group_capacity)),
        "capacity_target_endpoint_groups": int(group_capacity.capacity_pass.sum()),
        "eligible_rows": int(len(feasible_assays)),
        "eligible_assays": int(feasible_assays.composite_assay.nunique()),
        "eligible_targets": int(feasible_assays.target_chembl_id.nunique()),
    }
    endpoints = sorted(feasible_assays.standard_type.unique().tolist())
    gates = {
        "eligible_assays_at_least_15": counts["eligible_assays"] >= 15,
        "eligible_targets_at_least_15": counts["eligible_targets"] >= 15,
        "eligible_rows_at_least_800": counts["eligible_rows"] >= 800,
        "all_three_endpoints": endpoints == ["IC50", "Kd", "Ki"],
        "validation_outcome_columns_not_read": True,
        "training_labels_array_not_read": not forbidden_accessed,
        "chembl37_outcomes_not_read": True,
    }
    result = {
        "protocol": "data/protocols/ntab_poma_capacity_v1.md",
        "classification": "outcome_blind_adaptation_capacity",
        "counts": counts,
        "eligible_endpoints": endpoints,
        "group_capacity": group_capacity.to_dict(orient="records"),
        "gates": gates,
        "h61_status": "PASS" if all(gates.values()) else "FAIL",
        "projected_validation_columns": sorted(ALLOWED_VALIDATION_COLUMNS),
        "accessed_train_arrays": [
            "target_indices",
            "standard_type_indices",
            "ligand_ids",
            "smiles",
            "fp_indices",
        ],
        "validation_outcome_read_count": 0,
        "training_label_read_count": 0,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h61_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

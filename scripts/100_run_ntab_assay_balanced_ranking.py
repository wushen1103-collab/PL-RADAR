#!/usr/bin/env python3
"""Run H51 equal-assay z-score and confident-pair validation smokes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts/99_run_ntab_validation_multismoke.py"
SPEC = importlib.util.spec_from_file_location("h50_base", BASE_SCRIPT)
BASE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BASE)
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
H50_PREDICTIONS = ROOT / "external/ntab_cache/h50_validation_predictions.parquet"
PREDICTIONS = ROOT / "external/ntab_cache/h51_validation_predictions.parquet"
RESULTS = ROOT / "experiments/h51_ntab_assay_balanced_ranking.json"


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def make_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    high_rows, low_rows, assay_counts = [], [], {}
    for group_name, group in frame.groupby("composite_assay", sort=True):
        row_ids = group.index.to_numpy(np.int64)
        values = group["pchembl_value"].to_numpy(float)
        ligands = group["ligand_chembl_id"].astype(str).to_numpy()
        candidates: set[tuple[int, int]] = set()
        if len(group) <= 100:
            for left in range(len(group)):
                for right in range(left + 1, len(group)):
                    difference = values[left] - values[right]
                    if abs(difference) >= 1.0:
                        high, low = (left, right) if difference > 0 else (right, left)
                        candidates.add((high, low))
        else:
            seed = 20260718 + int(stable_hash(str(group_name))[:8], 16)
            rng = np.random.default_rng(seed)
            for _ in range(4096):
                left, right = rng.integers(0, len(group), size=2)
                if left == right:
                    continue
                difference = values[left] - values[right]
                if abs(difference) >= 1.0:
                    high, low = (left, right) if difference > 0 else (right, left)
                    candidates.add((int(high), int(low)))
                if len(candidates) >= 256:
                    break
        ordered = sorted(
            candidates,
            key=lambda pair: stable_hash(f"{ligands[pair[0]]}|{ligands[pair[1]]}"),
        )[:32]
        if ordered:
            assay_counts[str(group_name)] = len(ordered)
            high_rows.extend(int(row_ids[high]) for high, _ in ordered)
            low_rows.extend(int(row_ids[low]) for _, low in ordered)
    state = {
        "pairs": len(high_rows),
        "assays": len(assay_counts),
        "minimum_difference_pchembl": 1.0,
        "maximum_pairs_per_assay": 32,
    }
    return np.asarray(high_rows, dtype=np.int64), np.asarray(low_rows, dtype=np.int64), state


def train_model(
    objective: str,
    train: pd.DataFrame,
    z_target: np.ndarray,
    row_weight: np.ndarray,
    high_rows: np.ndarray,
    low_rows: np.ndarray,
    arrays: tuple,
    fingerprints: np.ndarray,
    descriptors: np.ndarray,
    protein_matrix: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    train_lig, train_prot, train_ep, val_lig, val_prot, val_ep = arrays
    desc_mean = descriptors[train_lig].mean(axis=0).astype(np.float32)
    desc_scale = descriptors[train_lig].std(axis=0).astype(np.float32)
    desc_scale[desc_scale < 1e-6] = 1.0
    seed, batch_size = 20260718, 4096
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BASE.PCM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)

    def make_batch(lig_idx, prot_idx, ep_idx):
        fp = np.log1p(np.asarray(fingerprints[lig_idx], dtype=np.float32))
        desc = (np.asarray(descriptors[lig_idx], dtype=np.float32) - desc_mean) / desc_scale
        ligand = torch.from_numpy(np.concatenate([fp, desc], axis=1)).to(device, non_blocking=True)
        protein = torch.from_numpy(np.asarray(protein_matrix[prot_idx], dtype=np.float32)).to(device, non_blocking=True)
        endpoint = torch.nn.functional.one_hot(torch.from_numpy(ep_idx), num_classes=3).float().to(device, non_blocking=True)
        return ligand, protein, endpoint

    losses = []
    model.train()
    item_count = len(train) if objective == "assay_z" else len(high_rows)
    for epoch in range(10):
        order = np.random.default_rng(seed + epoch).permutation(item_count)
        total = 0.0
        for start in range(0, item_count, batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            if objective == "assay_z":
                ligand, protein, endpoint = make_batch(train_lig[batch], train_prot[batch], train_ep[batch])
                prediction = model(ligand, protein, endpoint)
                target = torch.from_numpy(z_target[batch]).to(device, non_blocking=True)
                weight = torch.from_numpy(row_weight[batch]).to(device, non_blocking=True)
                loss = (weight * (prediction - target).square()).sum() / weight.sum()
            else:
                high, low = high_rows[batch], low_rows[batch]
                row_ids = np.concatenate([high, low])
                ligand, protein, endpoint = make_batch(train_lig[row_ids], train_prot[row_ids], train_ep[row_ids])
                score = model(ligand, protein, endpoint)
                high_score, low_score = score[:len(batch)], score[len(batch):]
                loss = torch.nn.functional.softplus(-(high_score - low_score)).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / item_count)

    def predict(ligands, proteins, endpoints):
        output = []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(ligands), batch_size):
                stop = min(start + batch_size, len(ligands))
                ligand, protein, endpoint = make_batch(ligands[start:stop], proteins[start:stop], endpoints[start:stop])
                output.append(model(ligand, protein, endpoint).cpu().numpy())
        return np.concatenate(output)

    return predict(train_lig, train_prot, train_ep), predict(val_lig, val_prot, val_ep), losses


def evaluate_delta(
    validation: pd.DataFrame,
    candidate: str,
    baseline: str = "pred_absolute",
    minimum_delta: float = 0.03,
) -> dict:
    baseline_metrics = BASE.metrics(validation, baseline)
    candidate_metrics = BASE.metrics(validation, candidate)
    baseline_corr = BASE.assay_correlations(validation, baseline)
    candidate_corr = BASE.assay_correlations(validation, candidate)
    paired = pd.concat([baseline_corr.rename("baseline"), candidate_corr.rename("candidate")], axis=1).dropna()
    differences = (paired["candidate"] - paired["baseline"]).to_numpy()
    rng = np.random.default_rng(20260718)
    draws = rng.integers(0, len(differences), size=(10000, len(differences)))
    bootstrap = differences[draws].mean(axis=1)
    by_novelty = {}
    for split, group in validation.groupby("split", sort=True):
        by_novelty[str(split)] = {
            "baseline": BASE.metrics(group, baseline),
            "candidate": BASE.metrics(group, candidate),
        }
    lowest = sorted(by_novelty)[0]
    macro_delta = candidate_metrics["macro_assay_pearson"] - baseline_metrics["macro_assay_pearson"]
    hard_delta = (
        by_novelty[lowest]["candidate"]["macro_assay_pearson"]
        - by_novelty[lowest]["baseline"]["macro_assay_pearson"]
    )
    interval = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    return {
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "macro_delta": float(macro_delta),
        "paired_assay_bootstrap_delta_ci95": interval,
        "lowest_novelty_split": lowest,
        "lowest_novelty_delta": float(hard_delta),
        "by_novelty": by_novelty,
        "minimum_macro_delta": minimum_delta,
        "qualifies": bool(macro_delta >= minimum_delta and interval[0] > 0 and hard_delta >= -0.01),
    }


def main() -> None:
    if (os.cpu_count() or 1) < 31:
        raise RuntimeError("cannot preserve 30 CPU cores")
    started = time.time()
    parquet = pq.ParquetFile(ACTIVITIES)
    columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "pchembl_relation", "pchembl_value_filled", "split", "canonical_smiles",
    ]
    train_pool = parquet.read_row_group(0, columns=columns).to_pandas()
    if set(train_pool["split"]) != {"train"}:
        raise RuntimeError("H51 train pool is not physical train-only")
    train_pool = train_pool.rename(columns={"pchembl_value_filled": "pchembl_value"})
    selected_all = BASE.select_complete_assays(train_pool, 256000)
    selected = selected_all[selected_all["pchembl_relation"] == "="].copy()
    stats = selected.groupby("composite_assay")["pchembl_value"].agg(["size", "std"])
    eligible = stats[(stats["size"] >= 5) & (stats["std"] >= 0.5)].copy()
    train = selected[selected["composite_assay"].isin(eligible.index)].copy().reset_index(drop=True)
    if len(eligible) < 2000 or len(train) < 30000:
        raise RuntimeError("H51 clean within-assay capacity gate failed")
    means = train.groupby("composite_assay")["pchembl_value"].transform("mean").to_numpy(float)
    scales = train.groupby("composite_assay")["pchembl_value"].transform("std").to_numpy(float)
    z_target = ((train["pchembl_value"].to_numpy(float) - means) / scales).astype(np.float32)
    group_sizes = train.groupby("composite_assay")["pchembl_value"].transform("size").to_numpy(float)
    row_weight = (1.0 / group_sizes).astype(np.float32)
    high_rows, low_rows, pair_capacity = make_pairs(train)
    if pair_capacity["pairs"] < 20000 or pair_capacity["assays"] < 1000:
        raise RuntimeError("H51 pair capacity gate failed")

    validation = pd.read_parquet(H50_PREDICTIONS)
    targets = pq.read_table(TARGETS).to_pandas()
    fingerprints, descriptors, ligand_index, protein_matrix, target_index = BASE.build_features(
        selected_all, validation, targets, 64, "h50_s1_256000"
    )
    train_lig, train_prot, train_ep = BASE.indices(train, ligand_index, target_index)
    val_lig, val_prot, val_ep = BASE.indices(validation, ligand_index, target_index)
    arrays = (train_lig, train_prot, train_ep, val_lig, val_prot, val_ep)
    z_train_score, z_val_score, z_losses = train_model(
        "assay_z", train, z_target, row_weight, high_rows, low_rows, arrays,
        fingerprints, descriptors, protein_matrix, "cuda:0",
    )
    pair_train_score, pair_val_score, pair_losses = train_model(
        "pair10", train, z_target, row_weight, high_rows, low_rows, arrays,
        fingerprints, descriptors, protein_matrix, "cuda:0",
    )
    pair_slope = float(np.cov(pair_train_score, z_target, ddof=0)[0, 1] / np.var(pair_train_score))
    pair_intercept = float(z_target.mean() - pair_slope * pair_train_score.mean())
    if pair_slope <= 0:
        raise RuntimeError("pairwise training produced a non-positive train calibration slope")
    group_scale = float(np.median(eligible["std"]))
    target_endpoint = train.groupby(["target_chembl_id", "standard_type"])["pchembl_value"].mean()
    endpoint_mean = train.groupby("standard_type")["pchembl_value"].mean()
    global_mean = float(train["pchembl_value"].mean())
    offsets = np.asarray([
        float(target_endpoint.get((target, endpoint), endpoint_mean.get(endpoint, global_mean)))
        for target, endpoint in validation[["target_chembl_id", "standard_type"]].itertuples(index=False, name=None)
    ])
    validation = validation.copy()
    validation["pred_assay_z"] = offsets + group_scale * z_val_score
    validation["pred_pair10"] = offsets + group_scale * (pair_slope * pair_val_score + pair_intercept)
    validation.to_parquet(PREDICTIONS, index=False)

    assay_z = evaluate_delta(validation, "pred_assay_z")
    pair10 = evaluate_delta(validation, "pred_pair10")
    qualified = [name for name, result in [("assay_z", assay_z), ("pair10", pair10)] if result["qualifies"]]
    selected_branch = None
    if qualified:
        selected_branch = max(qualified, key=lambda name: (assay_z if name == "assay_z" else pair10)["candidate"]["macro_assay_pearson"])
        if len(qualified) == 2 and abs(assay_z["candidate"]["macro_assay_pearson"] - pair10["candidate"]["macro_assay_pearson"]) <= 0.002:
            selected_branch = "pair10"
    state = {
        "protocol": "data/protocols/ntab_assay_balanced_ranking_v1.md",
        "outcome_firewall": {"ntab_test_outcomes_read": [], "validation_source": "exact_ChEMBL_36_reconstruction"},
        "capacity": {
            "selected_rows_before_relation_filter": int(len(selected_all)),
            "equality_rows_before_group_filter": int(len(selected)),
            "clean_train_rows": int(len(train)),
            "clean_train_assays": int(len(eligible)),
            "clean_train_targets": int(train["target_chembl_id"].nunique()),
            "pair10": pair_capacity,
        },
        "assay_z": assay_z,
        "pair10": pair10,
        "training_loss": {"assay_z": z_losses, "pair10": pair_losses},
        "pair_train_calibration": {"slope": pair_slope, "intercept": pair_intercept},
        "selected_branch": selected_branch,
        "h51_status": "PASS" if selected_branch else "FAIL",
        "larger_smoke_authorized": selected_branch is not None,
        "wall_time_min": (time.time() - started) / 60.0,
        "plots_generated": 0,
    }
    RESULTS.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

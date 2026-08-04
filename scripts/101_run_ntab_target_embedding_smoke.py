#!/usr/bin/env python3
"""Run H52 official-style learned target-embedding smoke."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BASE = load_module("h50_base_h52", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
H51 = load_module("h51_eval_h52", ROOT / "scripts/100_run_ntab_assay_balanced_ranking.py")
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
H50_PREDICTIONS = ROOT / "external/ntab_cache/h50_validation_predictions.parquet"
H52_PREDICTIONS = ROOT / "external/ntab_cache/h52_validation_predictions.parquet"


class TargetEmbeddingPCM(nn.Module):
    def __init__(self, n_targets: int) -> None:
        super().__init__()
        self.fp_encoder = nn.Sequential(nn.Linear(2048, 512), nn.BatchNorm1d(512), nn.GELU())
        self.target_embedding = nn.Embedding(n_targets, 256)
        self.target_bias = nn.Embedding(n_targets, 1)
        self.endpoint_bias = nn.Embedding(3, 1)
        self.head = nn.Sequential(
            nn.Linear(512 + 256 + 12, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Linear(512, 1),
        )

    def forward(self, fp: torch.Tensor, descriptors: torch.Tensor, target: torch.Tensor, endpoint: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([self.fp_encoder(torch.log1p(fp)), self.target_embedding(target), descriptors], dim=1)
        return (
            self.head(combined).squeeze(1)
            + self.target_bias(target).squeeze(1)
            + self.endpoint_bias(endpoint).squeeze(1)
        )


def target_mapping(train: pd.DataFrame, validation: pd.DataFrame, targets: pd.DataFrame):
    training_ids = sorted(train["target_chembl_id"].unique())
    sequence_table = targets[targets["target_chembl_id"].isin(set(training_ids) | set(validation["target_chembl_id"]))].copy()
    sequence_table = sequence_table.sort_values(["target_chembl_id", "uniprot_id", "sequence"], kind="mergesort")
    sequence_table = sequence_table.drop_duplicates("target_chembl_id", keep="first")
    feature_by_id = {
        row.target_chembl_id: BASE.protein_features(row.sequence)
        for row in sequence_table[["target_chembl_id", "sequence"]].itertuples(index=False)
    }
    missing = (set(training_ids) | set(validation["target_chembl_id"])) - set(feature_by_id)
    if missing:
        raise RuntimeError(f"missing {len(missing)} target sequences")
    training_features = np.stack([feature_by_id[target] for target in training_ids]).astype(np.float64)
    norms = np.linalg.norm(training_features, axis=1, keepdims=True)
    normalized_training = training_features / np.maximum(norms, 1e-12)
    index = {target: position for position, target in enumerate(training_ids)}
    oov_map = {}
    for target in sorted(set(validation["target_chembl_id"]) - set(training_ids)):
        feature = feature_by_id[target].astype(np.float64)
        normalized = feature / max(np.linalg.norm(feature), 1e-12)
        similarities = normalized_training @ normalized
        best = int(np.flatnonzero(similarities == similarities.max())[0])
        index[target] = best
        oov_map[target] = {"mapped_target": training_ids[best], "cosine": float(similarities[best])}
    return index, oov_map, training_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["S1", "S2"], default="S1")
    parser.add_argument("--max-train", type=int, default=256000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--member-only", action="store_true")
    args = parser.parse_args()
    if args.stage == "S1" and args.max_train > 256000:
        raise RuntimeError("H52 S1 cap exceeded")
    if args.stage == "S2" and args.max_train > 768000:
        raise RuntimeError("H53 S2 cap exceeded")
    if (os.cpu_count() or 1) < 31:
        raise RuntimeError("cannot preserve 30 CPU cores")
    started = time.time()
    parquet = pq.ParquetFile(ACTIVITIES)
    columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "pchembl_value_filled", "split", "canonical_smiles",
    ]
    train_pool = parquet.read_row_group(0, columns=columns).to_pandas()
    if set(train_pool["split"]) != {"train"}:
        raise RuntimeError("H52 pool is not physical train-only")
    train_pool = train_pool.rename(columns={"pchembl_value_filled": "pchembl_value"})
    train = BASE.select_complete_assays(train_pool, args.max_train)
    validation_source = H50_PREDICTIONS if args.stage == "S1" else H52_PREDICTIONS
    validation = pd.read_parquet(validation_source)
    targets = pq.read_table(TARGETS).to_pandas()
    map_target, oov_map, training_ids = target_mapping(train, validation, targets)

    fingerprints, descriptors, ligand_index, _, _ = BASE.build_features(
        train, validation, targets, 64,
        "h50_s1_256000" if args.stage == "S1" else f"h50_s2_{args.max_train}",
    )
    train_lig = train["ligand_chembl_id"].map(ligand_index).to_numpy(np.int64)
    val_lig = validation["ligand_chembl_id"].map(ligand_index).to_numpy(np.int64)
    train_target = train["target_chembl_id"].map(map_target).to_numpy(np.int64)
    val_target = validation["target_chembl_id"].map(map_target).to_numpy(np.int64)
    endpoint_map = {"IC50": 0, "Kd": 1, "Ki": 2}
    train_endpoint = train["standard_type"].map(endpoint_map).to_numpy(np.int64)
    val_endpoint = validation["standard_type"].map(endpoint_map).to_numpy(np.int64)
    desc_mean = descriptors[train_lig].mean(axis=0).astype(np.float32)
    desc_scale = descriptors[train_lig].std(axis=0).astype(np.float32)
    desc_scale[desc_scale < 1e-6] = 1.0
    y = train["pchembl_value"].to_numpy(np.float32)
    y_mean, y_scale = float(y.mean()), float(y.std())
    standardized = ((y - y_mean) / y_scale).astype(np.float32)

    seed, batch_size, device = args.seed, 4096, "cuda:0"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TargetEmbeddingPCM(len(training_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)

    def make_batch(ligands, target_ids, endpoints):
        fp = torch.from_numpy(np.asarray(fingerprints[ligands], dtype=np.float32)).to(device, non_blocking=True)
        desc_np = (np.asarray(descriptors[ligands], dtype=np.float32) - desc_mean) / desc_scale
        desc = torch.from_numpy(desc_np).to(device, non_blocking=True)
        target_tensor = torch.from_numpy(target_ids).to(device, non_blocking=True)
        endpoint_tensor = torch.from_numpy(endpoints).to(device, non_blocking=True)
        return fp, desc, target_tensor, endpoint_tensor

    losses = []
    model.train()
    for epoch in range(10):
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            fp, desc, target_tensor, endpoint_tensor = make_batch(
                train_lig[batch], train_target[batch], train_endpoint[batch]
            )
            target = torch.from_numpy(standardized[batch]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(fp, desc, target_tensor, endpoint_tensor)
            loss = torch.nn.functional.mse_loss(prediction, target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(train))

    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(validation), batch_size):
            stop = min(start + batch_size, len(validation))
            fp, desc, target_tensor, endpoint_tensor = make_batch(
                val_lig[start:stop], val_target[start:stop], val_endpoint[start:stop]
            )
            predictions.append(model(fp, desc, target_tensor, endpoint_tensor).cpu().numpy())
    validation = validation.copy()
    candidate_column = "pred_target_embedding" if args.stage == "S1" else "pred_target_embedding_s2"
    raw_predictions = np.concatenate(predictions) * y_scale + y_mean
    if args.member_only:
        member_column = f"pred_{args.stage.lower()}_seed{args.seed}"
        validation[member_column] = raw_predictions
        member_path = ROOT / f"external/ntab_cache/h56_{args.stage.lower()}_seed{args.seed}.parquet"
        bundle_path = ROOT / f"external/ntab_cache/h56_{args.stage.lower()}_seed{args.seed}.pt"
        validation.to_parquet(member_path, index=False)
        reference_path = H52_PREDICTIONS if args.stage == "S1" else ROOT / "external/ntab_cache/h53_validation_predictions.parquet"
        reference_column = "pred_target_embedding" if args.stage == "S1" else "pred_target_embedding_s2"
        replay_delta = None
        if args.seed == 20260718 and reference_path.exists():
            reference = pd.read_parquet(reference_path, columns=[reference_column])[reference_column].to_numpy(float)
            replay_delta = float(np.max(np.abs(reference - raw_predictions)))
        torch.save(
            {
                "stage": args.stage,
                "max_train": args.max_train,
                "seed": args.seed,
                "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "training_target_ids": training_ids,
                "descriptor_mean": desc_mean,
                "descriptor_scale": desc_scale,
                "label_mean": y_mean,
                "label_scale": y_scale,
                "training_losses": losses,
            },
            bundle_path,
        )
        print(json.dumps({
            "status": "PASS", "classification": "h56_validation_member_and_test_inference_bundle",
            "stage": args.stage, "seed": args.seed, "rows": len(validation),
            "targets": len(training_ids), "oov_targets": len(oov_map),
            "seed18_replay_max_abs_delta": replay_delta,
            "member_path": str(member_path.relative_to(ROOT)),
            "bundle_path": str(bundle_path.relative_to(ROOT)),
        }, indent=2, sort_keys=True))
        return
    baseline_column = "pred_absolute" if args.stage == "S1" else "pred_target_embedding"
    validation[candidate_column] = raw_predictions
    predictions_path = ROOT / (
        "external/ntab_cache/h52_validation_predictions.parquet"
        if args.stage == "S1" else "external/ntab_cache/h53_validation_predictions.parquet"
    )
    validation.to_parquet(predictions_path, index=False)
    evaluation = H51.evaluate_delta(
        validation, candidate_column, baseline=baseline_column,
        minimum_delta=0.03 if args.stage == "S1" else 0.02,
    )
    by_endpoint = {}
    for endpoint, group in validation.groupby("standard_type", sort=True):
        by_endpoint[str(endpoint)] = {
            "baseline": BASE.metrics(group, baseline_column),
            "candidate": BASE.metrics(group, candidate_column),
        }
    protocol = (
        "data/protocols/ntab_target_embedding_smoke_v1.md"
        if args.stage == "S1" else "data/protocols/ntab_target_embedding_scale_v1.md"
    )
    state = {
        "protocol": protocol,
        "stage": args.stage,
        "fixed_comparator_column": baseline_column,
        "outcome_firewall": {"ntab_test_outcomes_read": [], "validation_source": "exact_ChEMBL_36_reconstruction"},
        "capacity": {
            "train_rows": int(len(train)), "train_assays": int(train["composite_assay"].nunique()),
            "train_targets": len(training_ids), "validation_rows": int(len(validation)),
            "validation_targets": int(validation["target_chembl_id"].nunique()),
            "validation_exact_targets": int(validation[validation["target_chembl_id"].isin(training_ids)]["target_chembl_id"].nunique()),
            "validation_oov_targets": len(oov_map),
        },
        "mapping": {"oov_count": len(oov_map), "oov_min_cosine": min((item["cosine"] for item in oov_map.values()), default=1.0)},
        "evaluation": evaluation,
        "by_endpoint": by_endpoint,
        "training_loss": losses,
        ("h52_status" if args.stage == "S1" else "h53_status"): "PASS" if evaluation["qualifies"] else "FAIL",
        "larger_smoke_authorized": bool(evaluation["qualifies"]),
        "wall_time_min": (time.time() - started) / 60.0,
        "plots_generated": 0,
    }
    results_path = ROOT / (
        "experiments/h52_ntab_target_embedding_smoke.json"
        if args.stage == "S1" else "experiments/h53_ntab_target_embedding_scale.json"
    )
    results_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

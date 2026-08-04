#!/usr/bin/env python3
"""H159: fixed-epoch sequence-CNN on the locked H153 target-disjoint cohort."""

from __future__ import annotations

import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/h153_ntab_target_disjoint_inputs"
CACHE = ROOT / "external/ntab_cache"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
PREDICTIONS = ROOT / "artifacts/tables/h159_ntab_strict_target_disjoint_sequence_cnn_predictions.parquet"
METRICS = ROOT / "artifacts/tables/h159_ntab_strict_target_disjoint_sequence_cnn_assay_metrics.csv"
RESULT = ROOT / "experiments/h159_ntab_strict_target_disjoint_sequence_cnn.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def load_module(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    if PREDICTIONS.exists() or METRICS.exists() or RESULT.exists():
        raise RuntimeError("H159 outputs already exist; refusing to overwrite")
    h156 = load_module("h156_for_h159", "156_run_ntab_sequence_cnn_baseline.py")
    h152 = load_module("h152_for_h159", "152_run_ntab_ecfp_xgboost.py")
    train = pd.read_csv(INPUT / "train.csv")
    test = pd.read_csv(INPUT / "test.csv")
    if len(train) != 247030 or len(test) != 5110:
        raise RuntimeError("H159 locked target-disjoint cohort dimensions changed")
    target_table = pq.read_table(TARGETS, columns=["target_chembl_id", "sequence"]).to_pandas().dropna(subset=["sequence"])
    target_table = target_table.sort_values(["target_chembl_id", "sequence"], kind="mergesort").drop_duplicates("target_chembl_id")
    sequence_map = {str(row.target_chembl_id): h156.tokenize(row.sequence) for row in target_table.itertuples(index=False)}
    train_tokens = np.stack([sequence_map[str(target)] for target in train.target_chembl_id])
    test_tokens = np.stack([sequence_map[str(target)] for target in test.target_chembl_id])
    fingerprint_ids = pd.read_parquet(CACHE / "h50_s1_256000_ligand_ids.parquet").ligand_chembl_id.astype(str).tolist()
    fingerprint = np.load(CACHE / "h50_s1_256000_fingerprints.npy", mmap_mode="r")
    index = {ligand: position for position, ligand in enumerate(fingerprint_ids)}
    train_ligand = train.ligand_chembl_id.astype(str).map(index).to_numpy()
    test_ligand = test.ligand_chembl_id.astype(str).map(index).to_numpy()
    if pd.isna(train_ligand).any() or pd.isna(test_ligand).any():
        raise RuntimeError("H159 cohort is not covered by H50 fingerprint cache")
    train_ligand = train_ligand.astype(np.int64)
    test_ligand = test_ligand.astype(np.int64)
    train_endpoint = h156.endpoint_values(train)
    test_endpoint = h156.endpoint_values(test)
    mean, scale = float(train.pchembl.mean()), float(train.pchembl.std())
    torch.manual_seed(159)
    np.random.seed(159)
    random.seed(159)
    gpu = h156.free_gpu_excluding_chemprop()
    device = torch.device(f"cuda:{gpu}")
    model = h156.SequenceCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    batch_size = 1024
    losses = []
    started = time.perf_counter()
    values = train.pchembl.to_numpy(np.float32)
    for epoch in range(5):
        order = np.random.default_rng(159 + epoch).permutation(len(train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            fp = torch.as_tensor(np.log1p(np.asarray(fingerprint[train_ligand[rows]], dtype=np.float32)), device=device)
            tokens = torch.as_tensor(train_tokens[rows], dtype=torch.long, device=device)
            endpoint = torch.as_tensor(train_endpoint[rows], dtype=torch.float32, device=device)
            outcome = torch.as_tensor((values[rows] - mean) / scale, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(fp, tokens, endpoint), outcome)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        losses.append(total / len(train))
    output = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(test), batch_size):
            stop = min(start + batch_size, len(test))
            fp = torch.as_tensor(np.log1p(np.asarray(fingerprint[test_ligand[start:stop]], dtype=np.float32)), device=device)
            tokens = torch.as_tensor(test_tokens[start:stop], dtype=torch.long, device=device)
            endpoint = torch.as_tensor(test_endpoint[start:stop], dtype=torch.float32, device=device)
            output.append(model(fp, tokens, endpoint).cpu().numpy())
    test = test.copy()
    test["pred_sequence_cnn"] = np.concatenate(output).astype(np.float32) * scale + mean
    if not np.isfinite(test.pred_sequence_cnn.to_numpy(float)).all():
        raise RuntimeError("H159 produced non-finite predictions")
    metrics = h152.assay_metrics(test.rename(columns={"pred_sequence_cnn": "pred_ecfp_xgboost"}))
    if len(metrics) != 100:
        raise RuntimeError(f"H159 expected 100 assay metrics, found {len(metrics)}")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    test[[*KEYS, "composite_assay", "pchembl", "pred_sequence_cnn"]].to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    state = {
        "protocol": "data/protocols/h159_ntab_strict_target_disjoint_sequence_cnn_v1.md",
        "classification": "strict_target_disjoint_fixed_epoch_sequence_model",
        "model": "H156 DeepDTA-style sequence-CNN with ECFP ligand branch",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_assays": int(len(metrics)),
        "test_targets": int(test.target_chembl_id.nunique()),
        "macro_assay_pearson": float(metrics.pearson.mean()),
        "mean_assay_mae": float(metrics.mae.mean()),
        "training_mse": losses,
        "gpu": gpu,
        "gates": {"target_ids_disjoint_from_h153": True, "exactly_100_assays": len(metrics) == 100, "fixed_five_epochs": len(losses) == 5, "finite_predictions": True},
        "outputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "assay_metrics": str(METRICS.relative_to(ROOT))},
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

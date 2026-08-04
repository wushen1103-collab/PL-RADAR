#!/usr/bin/env python3
"""H156: fixed-epoch DeepDTA-style sequence-CNN baseline on H150 inputs."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/h150_ntab_unified_multimodel_inputs"
CACHE = ROOT / "external/ntab_cache"
PREDICTIONS = ROOT / "artifacts/tables/h156_ntab_sequence_cnn_predictions.parquet"
METRICS = ROOT / "artifacts/tables/h156_ntab_sequence_cnn_assay_metrics.csv"
RESULT = ROOT / "experiments/h156_ntab_sequence_cnn.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {letter: index + 1 for index, letter in enumerate(AA)}
MAX_LENGTH = 512


def load_module(name: str, filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenize(sequence: str) -> np.ndarray:
    return np.asarray([AA_INDEX.get(letter, 0) for letter in str(sequence).upper()[:MAX_LENGTH]] + [0] * max(0, MAX_LENGTH - len(str(sequence))), dtype=np.int64)


class SequenceCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ligand = nn.Sequential(nn.Linear(2048, 512), nn.GELU(), nn.Dropout(0.10), nn.Linear(512, 192), nn.GELU())
        self.embedding = nn.Embedding(len(AA) + 1, 32, padding_idx=0)
        self.sequence = nn.Sequential(nn.Conv1d(32, 64, kernel_size=8, padding=3), nn.GELU(), nn.Conv1d(64, 128, kernel_size=8, padding=3), nn.GELU())
        self.endpoint = nn.Sequential(nn.Linear(3, 24), nn.GELU())
        self.head = nn.Sequential(nn.Linear(192 + 128 + 24, 256), nn.GELU(), nn.Dropout(0.10), nn.Linear(256, 1))

    def forward(self, fingerprint: torch.Tensor, tokens: torch.Tensor, endpoint: torch.Tensor) -> torch.Tensor:
        ligand = self.ligand(fingerprint)
        sequence = self.sequence(self.embedding(tokens).transpose(1, 2)).amax(dim=2)
        return self.head(torch.cat([ligand, sequence, self.endpoint(endpoint)], dim=1)).squeeze(1)


def endpoint_values(frame: pd.DataFrame) -> np.ndarray:
    mapping = {"IC50": 0, "Kd": 1, "Ki": 2}
    index = frame.standard_type.astype(str).map(mapping).to_numpy(int)
    if (index < 0).any():
        raise RuntimeError("unknown endpoint in H156 input")
    return np.eye(3, dtype=np.float32)[index]


def free_gpu_excluding_chemprop() -> int:
    """Choose an idle GPU while H154's Chemprop job owns GPU 1."""
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    idle = []
    for line in output.splitlines():
        index, memory, utilization = [int(value.strip()) for value in line.split(",")]
        if index != 1 and memory <= 64 and utilization == 0:
            idle.append(index)
    if not idle:
        raise RuntimeError("H156 GPU guard found no idle GPU outside Chemprop's reservation")
    return min(idle)


def main() -> None:
    if PREDICTIONS.exists() or METRICS.exists() or RESULT.exists():
        raise RuntimeError("H156 outputs already exist; refusing to overwrite")
    h152 = load_module("h152_for_h156", "152_run_ntab_ecfp_xgboost.py")
    train = pd.read_csv(INPUT / "train.csv")
    validation = pd.read_csv(INPUT / "validation.csv")
    sequences = pd.read_csv(INPUT / "target_sequences.csv").dropna(subset=["sequence"])
    if len(train) != 256000 or len(validation) != 22302:
        raise RuntimeError("H156 common cohort dimensions changed")
    fingerprint_ids = pd.read_parquet(CACHE / "h50_s1_256000_ligand_ids.parquet").ligand_chembl_id.astype(str).tolist()
    fingerprint = np.load(CACHE / "h50_s1_256000_fingerprints.npy", mmap_mode="r")
    if len(fingerprint_ids) != len(fingerprint) or fingerprint.shape[1] != 2048:
        raise RuntimeError("H156 H50 fingerprint cache shape mismatch")
    index = {ligand: position for position, ligand in enumerate(fingerprint_ids)}
    train_ligand = train.ligand_chembl_id.astype(str).map(index).to_numpy()
    validation_ligand = validation.ligand_chembl_id.astype(str).map(index).to_numpy()
    if np.isnan(train_ligand).any() or np.isnan(validation_ligand).any():
        raise RuntimeError("H156 common cohort is not covered by H50 fingerprints")
    sequence_map = {str(row.target_chembl_id): tokenize(row.sequence) for row in sequences.itertuples(index=False)}
    train_tokens = np.stack([sequence_map[str(target)] for target in train.target_chembl_id])
    validation_tokens = np.stack([sequence_map[str(target)] for target in validation.target_chembl_id])
    train_endpoint = endpoint_values(train)
    validation_endpoint = endpoint_values(validation)
    mean, scale = float(train.pchembl.mean()), float(train.pchembl.std())
    if scale <= 0:
        raise RuntimeError("H156 training label scale is zero")
    torch.manual_seed(156)
    np.random.seed(156)
    random.seed(156)
    gpu = free_gpu_excluding_chemprop()
    device = torch.device(f"cuda:{gpu}")
    model = SequenceCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    batch_size = 1024
    losses = []
    started = time.perf_counter()
    for epoch in range(5):
        order = np.random.default_rng(156 + epoch).permutation(len(train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            fp = torch.as_tensor(np.log1p(np.asarray(fingerprint[train_ligand[rows]], dtype=np.float32)), device=device)
            tok = torch.as_tensor(train_tokens[rows], dtype=torch.long, device=device)
            endpoint = torch.as_tensor(train_endpoint[rows], dtype=torch.float32, device=device)
            target = torch.as_tensor(((train.pchembl.to_numpy(np.float32)[rows] - mean) / scale), device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(fp, tok, endpoint), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        losses.append(total / len(train))
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(validation), batch_size):
            stop = min(start + batch_size, len(validation))
            fp = torch.as_tensor(np.log1p(np.asarray(fingerprint[validation_ligand[start:stop]], dtype=np.float32)), device=device)
            tok = torch.as_tensor(validation_tokens[start:stop], dtype=torch.long, device=device)
            endpoint = torch.as_tensor(validation_endpoint[start:stop], dtype=torch.float32, device=device)
            output.append(model(fp, tok, endpoint).cpu().numpy())
    validation = validation.copy()
    validation["pred_sequence_cnn"] = np.concatenate(output).astype(np.float32) * scale + mean
    if not np.isfinite(validation.pred_sequence_cnn.to_numpy(float)).all():
        raise RuntimeError("H156 produced non-finite predictions")
    # Reuse H152's assay scoring after exposing the method column it expects.
    scoring = validation.rename(columns={"pred_sequence_cnn": "pred_ecfp_xgboost"})
    metrics = h152.assay_metrics(scoring).rename(columns={"pred_ecfp_xgboost": "pred_sequence_cnn"})
    if len(metrics) != 523:
        raise RuntimeError(f"H156 expected 523 assay metrics, found {len(metrics)}")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    validation[[*KEYS, "composite_assay", "pchembl", "pred_sequence_cnn"]].to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    state = {
        "protocol": "data/protocols/h156_ntab_sequence_cnn_v1.md",
        "classification": "fixed_epoch_common_cohort_sequence_model",
        "model": {"family": "DeepDTA-style amino-acid embedding and 1D sequence CNN with ECFP ligand branch", "epochs": 5, "batch_size": batch_size, "selection": "fixed final epoch; no validation checkpoint selection"},
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "eligible_assays": int(len(metrics)),
        "macro_assay_pearson": float(metrics.pearson.mean()),
        "mean_assay_mae": float(metrics.mae.mean()),
        "training_mse": losses,
        "gpu": gpu,
        "gates": {"same_h150_cohort": True, "fixed_five_epochs": len(losses) == 5, "finite_predictions": True, "at_least_500_assays": len(metrics) >= 500},
        "outputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "assay_metrics": str(METRICS.relative_to(ROOT))},
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

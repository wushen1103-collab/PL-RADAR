#!/usr/bin/env python3
"""H152: fixed-capacity ECFP--XGBoost baseline on H150's common cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/h150_ntab_unified_multimodel_inputs"
PREDICTIONS = ROOT / "artifacts/tables/h152_ntab_ecfp_xgboost_predictions.parquet"
METRICS = ROOT / "artifacts/tables/h152_ntab_ecfp_xgboost_assay_metrics.csv"
RESULT = ROOT / "experiments/h152_ntab_ecfp_xgboost.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
FP_BITS = 2048


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def on_bits(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("invalid SMILES in H152 input")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS, includeChirality=True)
    return np.asarray(generator.GetFingerprint(molecule).GetOnBits(), dtype=np.int32)


def build_molecule_matrix(frame: pd.DataFrame, workers: int) -> sp.csr_matrix:
    unique = frame[["smiles"]].drop_duplicates().sort_values("smiles", kind="mergesort").reset_index(drop=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(on_bits, unique.smiles.astype(str).tolist(), chunksize=256))
    lookup = dict(zip(unique.smiles.astype(str), values))
    rows = [lookup[value] for value in frame.smiles.astype(str)]
    counts = np.asarray([len(value) for value in rows], dtype=np.int64)
    indices = np.concatenate(rows).astype(np.int32, copy=False)
    indptr = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    data = np.ones(len(indices), dtype=np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(frame), FP_BITS), dtype=np.float32)


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else math.nan


def assay_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        y = group.pchembl.to_numpy(float)
        prediction = group.pred_ecfp_xgboost.to_numpy(float)
        ranks_y = pd.Series(y).rank(method="average").to_numpy(float)
        ranks_prediction = pd.Series(prediction).rank(method="average").to_numpy(float)
        rows.append(
            {
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "composite_assay": str(assay),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "pearson": correlation(prediction, y),
                "spearman": correlation(ranks_prediction, ranks_y),
                "mae": float(np.mean(np.abs(prediction - y))),
                "rmse": float(np.sqrt(np.mean((prediction - y) ** 2))),
            }
        )
    return pd.DataFrame.from_records(rows)


def free_gpu() -> int:
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    candidates = []
    for line in output.splitlines():
        index, memory, utilization = [int(value.strip()) for value in line.split(",")]
        if memory <= 64 and utilization == 0:
            candidates.append(index)
    if not candidates:
        raise RuntimeError("H152 GPU guard found no idle GPU")
    return min(candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trees", type=int, default=300)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8 or args.trees != 300:
        raise ValueError("H152 fixes four CPU workers (or fewer) and exactly 300 trees")
    if PREDICTIONS.exists() or METRICS.exists() or RESULT.exists():
        raise RuntimeError("H152 outputs already exist; refusing to overwrite")
    required = [INPUT / "train.csv", INPUT / "validation.csv", INPUT / "train_context.npy", INPUT / "validation_context.npy"]
    if any(not path.is_file() for path in required):
        raise RuntimeError("H152 requires completed H150 common-cohort inputs")
    started = time.perf_counter()
    train = pd.read_csv(INPUT / "train.csv")
    validation = pd.read_csv(INPUT / "validation.csv")
    train_context = np.load(INPUT / "train_context.npy", mmap_mode="r")
    validation_context = np.load(INPUT / "validation_context.npy", mmap_mode="r")
    if len(train) != 256000 or len(validation) != 22302:
        raise RuntimeError("H152 common cohort dimensions changed")
    if train_context.shape != (len(train), 152) or validation_context.shape != (len(validation), 152):
        raise RuntimeError("H152 context-row alignment mismatch")
    union = pd.concat([train[["smiles"]], validation[["smiles"]]], ignore_index=True)
    union_molecule = build_molecule_matrix(union, args.workers)
    train_molecule = union_molecule[: len(train)]
    validation_molecule = union_molecule[len(train) :]
    train_x = sp.hstack([train_molecule, sp.csr_matrix(train_context)], format="csr", dtype=np.float32)
    validation_x = sp.hstack([validation_molecule, sp.csr_matrix(validation_context)], format="csr", dtype=np.float32)
    gpu = free_gpu()
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        min_child_weight=10.0,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=1.0,
        objective="reg:squarederror",
        tree_method="hist",
        device=f"cuda:{gpu}",
        n_jobs=args.workers,
        random_state=152,
        verbosity=1,
    )
    model.fit(train_x, train.pchembl.to_numpy(np.float32))
    validation = validation.copy()
    validation["pred_ecfp_xgboost"] = model.predict(validation_x).astype(np.float32)
    if not np.isfinite(validation.pred_ecfp_xgboost.to_numpy(float)).all():
        raise RuntimeError("H152 produced non-finite predictions")
    metrics = assay_metrics(validation)
    if len(metrics) < 500:
        raise RuntimeError("H152 produced too few eligible assay metrics")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    validation[[*KEYS, "composite_assay", "pchembl", "pred_ecfp_xgboost"]].to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    result = {
        "protocol": "data/protocols/h152_ntab_ecfp_xgboost_v1.md",
        "classification": "fixed_capacity_common_cohort_model",
        "model": {
            "family": "ECFP4 plus protein-sequence and endpoint context XGBoost",
            "trees": 300,
            "max_depth": 8,
            "learning_rate": 0.05,
            "selection": "no validation-based hyperparameter selection; fixed before outcome evaluation",
        },
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in required},
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "eligible_assays": int(len(metrics)),
        "macro_assay_pearson": float(metrics.pearson.mean()),
        "mean_assay_mae": float(metrics.mae.mean()),
        "gpu": gpu,
        "outputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "assay_metrics": str(METRICS.relative_to(ROOT))},
        "gates": {"same_h150_cohort": True, "finite_predictions": True, "at_least_500_assays": len(metrics) >= 500},
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H155: ECFP--XGBoost evaluation on the locked H153 target-disjoint cohort."""

from __future__ import annotations

import importlib.util
import json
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
INPUT = ROOT / "artifacts/h153_ntab_target_disjoint_inputs"
PREDICTIONS = ROOT / "artifacts/tables/h155_ntab_strict_target_disjoint_xgboost_predictions.parquet"
METRICS = ROOT / "artifacts/tables/h155_ntab_strict_target_disjoint_xgboost_assay_metrics.csv"
RESULT = ROOT / "experiments/h155_ntab_strict_target_disjoint_xgboost.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
FP_BITS = 2048


def load_h152():
    path = ROOT / "scripts/152_run_ntab_ecfp_xgboost.py"
    spec = importlib.util.spec_from_file_location("h152_for_h155", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import H152 feature and metric routines")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def on_bits(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("invalid SMILES in H155 input")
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
    return sp.csr_matrix((np.ones(len(indices), dtype=np.float32), indices, indptr), shape=(len(frame), FP_BITS), dtype=np.float32)


def main() -> None:
    if PREDICTIONS.exists() or METRICS.exists() or RESULT.exists():
        raise RuntimeError("H155 outputs already exist; refusing to overwrite")
    required = [INPUT / "train.csv", INPUT / "test.csv", INPUT / "train_context.npy", INPUT / "test_context.npy"]
    if any(not path.is_file() for path in required):
        raise RuntimeError("H155 requires completed H153 inputs")
    h152 = load_h152()
    started = time.perf_counter()
    train = pd.read_csv(INPUT / "train.csv")
    test = pd.read_csv(INPUT / "test.csv")
    train_context = np.load(INPUT / "train_context.npy", mmap_mode="r")
    test_context = np.load(INPUT / "test_context.npy", mmap_mode="r")
    if len(train) != 247030 or len(test) != 5110:
        raise RuntimeError(f"H155 locked cohort dimensions changed: {len(train)}, {len(test)}")
    if train_context.shape != (len(train), 152) or test_context.shape != (len(test), 152):
        raise RuntimeError("H155 context-row alignment mismatch")
    all_rows = pd.concat([train[["smiles"]], test[["smiles"]]], ignore_index=True)
    molecule = build_molecule_matrix(all_rows, workers=4)
    train_x = sp.hstack([molecule[: len(train)], sp.csr_matrix(train_context)], format="csr", dtype=np.float32)
    test_x = sp.hstack([molecule[len(train) :], sp.csr_matrix(test_context)], format="csr", dtype=np.float32)
    gpu = h152.free_gpu()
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
        n_jobs=4,
        random_state=155,
        verbosity=1,
    )
    model.fit(train_x, train.pchembl.to_numpy(np.float32))
    test = test.copy()
    test["pred_ecfp_xgboost"] = model.predict(test_x).astype(np.float32)
    if not np.isfinite(test.pred_ecfp_xgboost.to_numpy(float)).all():
        raise RuntimeError("H155 produced non-finite predictions")
    metrics = h152.assay_metrics(test)
    if len(metrics) != 100:
        raise RuntimeError(f"H155 expected 100 assay metrics, found {len(metrics)}")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    test[[*KEYS, "composite_assay", "pchembl", "pred_ecfp_xgboost"]].to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    state = {
        "protocol": "data/protocols/h155_ntab_strict_target_disjoint_xgboost_v1.md",
        "classification": "strict_target_disjoint_fixed_capacity_model",
        "model": "H152 fixed ECFP4 plus protein-sequence and endpoint context XGBoost",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_assays": int(len(metrics)),
        "test_targets": int(test.target_chembl_id.nunique()),
        "macro_assay_pearson": float(metrics.pearson.mean()),
        "mean_assay_mae": float(metrics.mae.mean()),
        "gpu": gpu,
        "gates": {"target_ids_disjoint_from_h153": True, "exactly_100_assays": len(metrics) == 100, "finite_predictions": True},
        "outputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "assay_metrics": str(METRICS.relative_to(ROOT))},
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

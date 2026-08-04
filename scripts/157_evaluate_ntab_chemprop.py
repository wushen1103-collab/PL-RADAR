#!/usr/bin/env python3
"""H157: lock Chemprop validation predictions and assay-level metrics for H150."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/h150_ntab_unified_multimodel_inputs"
MODEL = ROOT / "artifacts/h154_ntab_chemprop_retry2/model_0/best.pt"
RUNTIME = ROOT / "artifacts/h157_ntab_chemprop_validation_input.csv"
RAW = ROOT / "artifacts/h157_ntab_chemprop_validation_predictions.csv"
PREDICTIONS = ROOT / "artifacts/tables/h157_ntab_chemprop_predictions.parquet"
METRICS = ROOT / "artifacts/tables/h157_ntab_chemprop_assay_metrics.csv"
RESULT = ROOT / "experiments/h157_ntab_chemprop.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def load_h152():
    path = ROOT / "scripts/152_run_ntab_ecfp_xgboost.py"
    spec = importlib.util.spec_from_file_location("h152_for_h157", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import H152 metrics")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    outputs = [RUNTIME, RAW, PREDICTIONS, METRICS, RESULT]
    if any(path.exists() for path in outputs):
        raise RuntimeError("H157 outputs already exist; refusing to overwrite")
    if not MODEL.is_file():
        raise RuntimeError("H157 requires H154's trained Chemprop model")
    validation = pd.read_csv(INPUT / "validation.csv")
    if len(validation) != 22302:
        raise RuntimeError("H157 validation cohort dimensions changed")
    validation.drop(columns=["pchembl"]).to_csv(RUNTIME, index=False)
    command = [
        str(ROOT / ".ntab-env/bin/chemprop"),
        "predict",
        "-i", str(RUNTIME),
        "-s", "smiles",
        "--descriptors-path", str(INPUT / "validation_context_chemprop.npz"),
        "--model-paths", str(MODEL),
        "--accelerator", "cpu",
        "--batch-size", "512",
        "--num-workers", "4",
        "-o", str(RAW),
    ]
    started = time.perf_counter()
    subprocess.run(command, check=True)
    raw = pd.read_csv(RAW)
    if "row_id" not in raw or "pchembl" not in raw:
        raise RuntimeError(f"unexpected H157 Chemprop prediction columns: {list(raw.columns)}")
    joined = validation.merge(raw[["row_id", "pchembl"]].rename(columns={"pchembl": "pred_chemprop"}), on="row_id", how="inner", validate="one_to_one")
    if len(joined) != len(validation) or not joined.pred_chemprop.notna().all():
        raise RuntimeError("H157 failed row-aligned prediction recovery")
    h152 = load_h152()
    scoring = joined.rename(columns={"pred_chemprop": "pred_ecfp_xgboost"})
    metrics = h152.assay_metrics(scoring)
    if len(metrics) != 523:
        raise RuntimeError(f"H157 expected 523 assays, found {len(metrics)}")
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    joined[[*KEYS, "composite_assay", "pchembl", "pred_chemprop"]].to_parquet(PREDICTIONS, index=False)
    metrics.to_csv(METRICS, index=False)
    state = {
        "protocol": "data/protocols/h157_ntab_chemprop_evaluation_v1.md",
        "classification": "common_cohort_ligand_gnn_evaluation",
        "model": "H154 Chemprop D-MPNN plus fixed protein-sequence and endpoint descriptors",
        "train_rows": 256000,
        "validation_rows": int(len(joined)),
        "eligible_assays": int(len(metrics)),
        "macro_assay_pearson": float(metrics.pearson.mean()),
        "mean_assay_mae": float(metrics.mae.mean()),
        "gates": {"same_h150_cohort": True, "model_prediction_row_alignment": True, "finite_predictions": True},
        "outputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "assay_metrics": str(METRICS.relative_to(ROOT))},
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

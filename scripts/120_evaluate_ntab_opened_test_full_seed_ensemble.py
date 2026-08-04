#!/usr/bin/env python3
"""H65 fixed H64 rule on the already-open NTAB test."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from gpu_guard import snapshot
from ntab_baseline.preprocess_pred_data import preprocess_for_inference


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44]
HARD = "test_sim_0.00_0.35"


def load_h64():
    path = ROOT / "scripts/119_evaluate_ntab_full_seed_ensemble.py"
    spec = importlib.util.spec_from_file_location("h64_infer_h65", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


H64 = load_h64()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def correlations(frame: pd.DataFrame, column: str) -> pd.Series:
    values = {}
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        pred = group[column].to_numpy(np.float64)
        outcome = group.pchembl_value.to_numpy(np.float64)
        value = 0.0 if np.std(pred) == 0 or np.std(outcome) == 0 else float(
            np.corrcoef(pred, outcome)[0, 1]
        )
        if math.isfinite(value):
            values[assay] = value
    return pd.Series(values, dtype=np.float64)


def metric(frame: pd.DataFrame, column: str) -> dict[str, float | int]:
    values = correlations(frame, column)
    return {
        "macro_assay_pearson": float(values.mean()),
        "eligible_assays": len(values),
        "eligible_rows": int(
            sum(len(group) for _, group in frame.groupby("composite_assay") if len(group) >= 10)
        ),
        "micro_mae": float(np.mean(np.abs(frame[column] - frame.pchembl_value))),
    }


def bundle(frame: pd.DataFrame, column: str) -> dict:
    return {
        "overall": metric(frame, column),
        "by_novelty": {
            str(split): metric(group, column)
            for split, group in frame.groupby("split", sort=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--h56-test-predictions", type=Path, required=True)
    parser.add_argument("--test-metadata", type=Path, required=True)
    parser.add_argument("--targets-parquet", type=Path, required=True)
    parser.add_argument("--released-fpdesc", type=Path, required=True)
    parser.add_argument("--predictions-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoint) != 3:
        raise RuntimeError("H65 requires exactly seeds 42/43/44")
    started = time.perf_counter()
    h56 = pd.read_parquet(args.h56_test_predictions)
    metadata_columns = [
        "target_chembl_id",
        "assay_chembl_id",
        "ligand_chembl_id",
        "standard_type",
        "split",
    ]
    keys = metadata_columns
    test_metadata = pq.read_table(
        args.test_metadata, columns=metadata_columns + ["canonical_smiles"]
    ).to_pandas()
    h56 = h56.copy()
    h56["prediction_row"] = np.arange(len(h56), dtype=np.int64)
    ordered = h56.merge(
        test_metadata,
        on=keys,
        how="inner",
        validate="one_to_one",
    ).sort_values("prediction_row", kind="mergesort")
    if len(ordered) != 21107:
        raise RuntimeError("H65 H56/test-metadata keyed intersection mismatch")
    predictions = ordered[metadata_columns].reset_index(drop=True)
    predictions["composite_assay"] = (
        predictions.assay_chembl_id.astype(str) + "|" + predictions.standard_type.astype(str)
    )
    predictions["pred_h56"] = ordered.pred_pchembl.to_numpy(np.float32)
    targets = pq.read_table(
        args.targets_parquet, columns=["target_chembl_id", "uniprot_id"]
    ).to_pandas()
    targets = targets.sort_values(
        ["target_chembl_id", "uniprot_id"], kind="mergesort"
    ).drop_duplicates("target_chembl_id", keep="first")
    inference_frame = ordered.merge(
        targets, on="target_chembl_id", how="left", validate="many_to_one"
    ).rename(
        columns={"ligand_chembl_id": "ligand_name", "canonical_smiles": "smiles"}
    )
    fp_matrix, props_matrix, fp_indices, target_indices, endpoint_indices, filtered = (
        preprocess_for_inference(
            inference_frame[
                ["ligand_name", "smiles", "uniprot_id", "standard_type"]
            ],
            args.data_dir,
        )
    )
    if len(filtered) != len(predictions) or not np.array_equal(
        filtered.ligand_name.astype(str).to_numpy(),
        predictions.ligand_chembl_id.astype(str).to_numpy(),
    ):
        raise RuntimeError("H65 inference preprocessing changed row coverage/order")
    gpu_rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in gpu_rows if row["free"]]
    if not free:
        raise RuntimeError("H65 GPU guard found no free GPU")
    device = f"cuda:{free[0]}"
    members = []
    for seed, checkpoint in zip(SEEDS, args.checkpoint):
        member = H64.infer(
            checkpoint,
            fp_matrix,
            props_matrix,
            fp_indices,
            target_indices,
            endpoint_indices,
            device,
        )
        predictions[f"pred_full_seed{seed}"] = member
        members.append(member)
    predictions["pred_full_seed_mean"] = np.mean(
        np.stack(members), axis=0, dtype=np.float32
    )
    predictions["pred_primary"] = (
        (predictions.pred_full_seed_mean + predictions.pred_h56) / 2.0
    ).astype(np.float32)
    prediction_columns = [column for column in predictions if column.startswith("pred_")]
    finite = bool(np.isfinite(predictions[prediction_columns].to_numpy()).all())
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.predictions_output, index=False)

    # The test is already open, but outcomes remain delayed until fixed predictions exist.
    released = pd.read_csv(args.released_fpdesc)
    released = released.rename(
        columns={
            "assay_id": "assay_chembl_id",
            "ligand_name": "ligand_chembl_id",
        }
    )
    released = predictions[keys].assign(
        prediction_row=np.arange(len(predictions), dtype=np.int64)
    ).merge(
        released,
        on=["assay_chembl_id", "ligand_chembl_id", "standard_type", "split"],
        how="inner",
        validate="one_to_one",
    ).sort_values("prediction_row", kind="mergesort")
    if len(released) != len(predictions):
        raise RuntimeError("H65 released/prediction keyed intersection mismatch")
    predictions["pchembl_value"] = released.pchembl_value.to_numpy(np.float64)
    released_frame = predictions[metadata_columns + ["composite_assay"]].copy()
    released_frame["pchembl_value"] = released.pchembl_value.to_numpy(np.float64)
    released_frame["pred_released"] = released.pred_pchembl.to_numpy(np.float32)
    own = bundle(predictions, "pred_primary")
    control = bundle(released_frame, "pred_released")
    own_corr = correlations(predictions, "pred_primary")
    control_corr = correlations(released_frame, "pred_released")
    paired = pd.concat(
        [own_corr.rename("own"), control_corr.rename("control")], axis=1
    ).dropna()
    differences = (paired.own - paired.control).to_numpy(np.float64)
    rng = np.random.default_rng(20260718)
    draws = rng.integers(0, len(differences), size=(10000, len(differences)))
    boot = differences[draws].mean(axis=1)
    interval = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    overall = own["overall"]["macro_assay_pearson"]
    hard = own["by_novelty"][HARD]["macro_assay_pearson"]
    control_overall = control["overall"]["macro_assay_pearson"]
    control_hard = control["by_novelty"][HARD]["macro_assay_pearson"]
    gates = {
        "finite_predictions": finite,
        "overall_at_least_0.30": overall >= 0.30,
        "hardest_at_least_0.145": hard >= 0.145,
        "beats_released_overall": overall > control_overall,
        "beats_released_hardest": hard > control_hard,
        "overall_bootstrap_lower_positive": interval[0] > 0,
    }
    result = {
        "protocol": "data/protocols/ntab_opened_test_full_seed_ensemble_v1.md",
        "classification": "opened_ntab_test_fixed_full_seed_ensemble_development",
        "own": own,
        "released_fpdesc": control,
        "overall_delta_vs_released": overall - control_overall,
        "hardest_delta_vs_released": hard - control_hard,
        "overall_paired_assay_delta_ci95": interval,
        "gates": gates,
        "h65_status": "PASS" if all(gates.values()) else "FAIL",
        "chembl37_prediction_lock_authorized": bool(all(gates.values())),
        "checkpoint_sha256": {
            str(seed): sha256(path) for seed, path in zip(SEEDS, args.checkpoint)
        },
        "predictions_sha256": sha256(args.predictions_output),
        "gpu_snapshot_immediately_before_inference": gpu_rows,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h65_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

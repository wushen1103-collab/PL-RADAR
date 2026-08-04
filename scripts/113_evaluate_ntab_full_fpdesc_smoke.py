#!/usr/bin/env python3
"""Evaluate the frozen H59 five-epoch smoke on opened NTAB development data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpu_guard import snapshot
from ntab_baseline.model import AffinityModel
from ntab_baseline.predict_on_benchmark import (
    _assemble_output_df,
    load_activities_as_standard_df,
    run_inference,
)
from ntab_baseline.preprocess_pred_data import preprocess_for_inference
from ntab_evaluate.metrics import aggregate_per_assay, pearson_r_per_assay


TEST_SPLITS = [
    "test_sim_0.00_0.35",
    "test_sim_0.35_0.50",
    "test_sim_0.50_0.70",
    "test_sim_0.70_1.00",
    "test_sim_1.00",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric(frame: pd.DataFrame) -> dict[str, float | int]:
    assay = [f"{a}_{s}" for a, s in zip(frame.assay_id, frame.standard_type)]
    _, r_values, sizes = pearson_r_per_assay(
        frame.pred_pchembl.to_numpy(np.float32),
        frame.pchembl_value.to_numpy(np.float32),
        assay,
        min_assay_size=10,
    )
    value, _, _, _ = aggregate_per_assay(r_values)
    return {
        "macro_assay_pearson": float(value),
        "eligible_assays": int(len(r_values)),
        "eligible_rows": int(sizes.sum()),
        "micro_mae": float(np.mean(np.abs(frame.pred_pchembl - frame.pchembl_value))),
    }


def metric_bundle(frame: pd.DataFrame) -> dict:
    return {
        "overall": metric(frame),
        "by_novelty": {
            split: metric(frame.loc[frame.split == split]) for split in TEST_SPLITS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--activities", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--released-fpdesc", type=Path, required=True)
    parser.add_argument("--predictions-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    args = parser.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    validation = metrics.loc[metrics.val_pearson_r.notna(), ["epoch", "val_loss", "val_pearson_r"]]
    validation_rows = [
        {
            "epoch": int(row.epoch),
            "val_loss": float(row.val_loss),
            "val_pearson_r": float(row.val_pearson_r),
        }
        for row in validation.itertuples()
    ]
    curve = [row["val_pearson_r"] for row in validation_rows]
    gates = {
        "exactly_five_epochs": len(curve) == 5,
        "best_validation_at_least_0.25": max(curve) >= 0.25,
        "finite_curve": bool(np.isfinite(validation[["val_loss", "val_pearson_r"]]).all().all()),
        "epochs_4_5_not_both_below_epoch_3": not (curve[3] < curve[2] and curve[4] < curve[2]),
    }

    frame = load_activities_as_standard_df(args.activities, args.targets, TEST_SPLITS)
    fp, props, fp_idx, target_idx, endpoint_idx, filtered = preprocess_for_inference(
        frame, args.data_dir
    )
    model = AffinityModel.load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    gpu_rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in gpu_rows if row["free"]]
    device = f"cuda:{free[0]}" if free else "cpu"
    prediction = run_inference(
        model,
        fp,
        props,
        fp_idx,
        target_idx,
        endpoint_idx,
        batch_size=1024,
        device=device,
    )
    output = _assemble_output_df(filtered, prediction)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.predictions_output, index=False)

    released = pd.read_csv(args.released_fpdesc)
    released = released.loc[released.split.isin(TEST_SPLITS)].copy()
    own_metrics = metric_bundle(output)
    released_metrics = metric_bundle(released)
    result = {
        "protocol": "data/protocols/ntab_full_fpdesc_smoke_v1.md",
        "classification": "opened_ntab_development_smoke",
        "validation_curve": validation_rows,
        "gates": gates,
        "h59_status": "PASS" if all(gates.values()) else "FAIL",
        "own_test_diagnostic": own_metrics,
        "released_fpdesc_test": released_metrics,
        "overall_macro_delta_vs_released": own_metrics["overall"]["macro_assay_pearson"]
        - released_metrics["overall"]["macro_assay_pearson"],
        "hardest_macro_delta_vs_released": own_metrics["by_novelty"][TEST_SPLITS[0]][
            "macro_assay_pearson"
        ]
        - released_metrics["by_novelty"][TEST_SPLITS[0]]["macro_assay_pearson"],
        "checkpoint_sha256": sha256(args.checkpoint),
        "predictions_sha256": sha256(args.predictions_output),
        "inference_device": device,
        "gpu_snapshot_immediately_before_inference": gpu_rows,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
    }
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h59_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

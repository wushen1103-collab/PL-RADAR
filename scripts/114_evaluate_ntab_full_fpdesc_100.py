#!/usr/bin/env python3
"""Evaluate the H60 best-validation checkpoint after the 100-epoch run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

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


def assay_metric(frame: pd.DataFrame) -> dict[str, float | int]:
    groups = [f"{a}_{s}" for a, s in zip(frame.assay_id, frame.standard_type)]
    _, values, sizes = pearson_r_per_assay(
        frame.pred_pchembl.to_numpy(np.float32),
        frame.pchembl_value.to_numpy(np.float32),
        groups,
        min_assay_size=10,
    )
    score, _, _, _ = aggregate_per_assay(values)
    return {
        "macro_assay_pearson": float(score),
        "eligible_assays": int(len(values)),
        "eligible_rows": int(sizes.sum()),
        "micro_mae": float(np.mean(np.abs(frame.pred_pchembl - frame.pchembl_value))),
    }


def bundle(frame: pd.DataFrame) -> dict:
    return {
        "overall": assay_metric(frame),
        "by_novelty": {
            split: assay_metric(frame.loc[frame.split == split]) for split in TEST_SPLITS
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

    raw_metrics = pd.read_csv(args.metrics_csv)
    validation = raw_metrics.loc[
        raw_metrics.val_pearson_r.notna(), ["epoch", "val_loss", "val_pearson_r"]
    ].copy()
    best_row = validation.loc[validation.val_pearson_r.idxmax()]

    frame = load_activities_as_standard_df(args.activities, args.targets, TEST_SPLITS)
    fp, props, fp_idx, target_idx, endpoint_idx, filtered = preprocess_for_inference(
        frame, args.data_dir
    )
    model = AffinityModel.load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    gpu_rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in gpu_rows if row["free"]]
    device = f"cuda:{free[0]}" if free else "cpu"
    pred = run_inference(
        model,
        fp,
        props,
        fp_idx,
        target_idx,
        endpoint_idx,
        batch_size=1024,
        device=device,
    )
    output = _assemble_output_df(filtered, pred)
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.predictions_output, index=False)
    released = pd.read_csv(args.released_fpdesc)
    released = released.loc[released.split.isin(TEST_SPLITS)].copy()
    own = bundle(output)
    control = bundle(released)
    overall = own["overall"]["macro_assay_pearson"]
    hardest = own["by_novelty"][TEST_SPLITS[0]]["macro_assay_pearson"]
    gates = {
        "exactly_100_finite_epochs": len(validation) == 100
        and bool(np.isfinite(validation[["val_loss", "val_pearson_r"]]).all().all()),
        "best_validation_at_least_0.32": float(best_row.val_pearson_r) >= 0.32,
        "opened_test_overall_at_least_0.28": overall >= 0.28,
        "opened_test_hardest_at_least_0.13": hardest >= 0.13,
    }
    result = {
        "protocol": "data/protocols/ntab_full_fpdesc_100_v1.md",
        "classification": "opened_ntab_development_full_replay",
        "epochs_completed": int(len(validation)),
        "best_validation": {
            "epoch": int(best_row.epoch),
            "macro_assay_pearson": float(best_row.val_pearson_r),
            "loss": float(best_row.val_loss),
        },
        "gates": gates,
        "h60_status": "PASS" if all(gates.values()) else "FAIL",
        "own_test_diagnostic": own,
        "released_fpdesc_test": control,
        "overall_macro_delta_vs_released": overall
        - control["overall"]["macro_assay_pearson"],
        "hardest_macro_delta_vs_released": hardest
        - control["by_novelty"][TEST_SPLITS[0]]["macro_assay_pearson"],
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
    if result["h60_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

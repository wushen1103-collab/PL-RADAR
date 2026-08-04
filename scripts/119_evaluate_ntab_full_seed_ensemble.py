#!/usr/bin/env python3
"""Evaluate H64 full-data seeds and the fixed H56/full-data ensemble."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from gpu_guard import snapshot
from ntab_baseline.model import AffinityModel


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44]
H56_SEEDS = [20260718, 20260719, 20260720]


def load_h63_module():
    path = ROOT / "scripts/117_evaluate_ntab_full_complementarity.py"
    spec = importlib.util.spec_from_file_location("h63_metrics_h64", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


H63 = load_h63_module()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer(
    checkpoint: Path,
    fps: np.ndarray,
    props: np.ndarray,
    fp_indices: np.ndarray,
    target_indices: np.ndarray,
    endpoint_indices: np.ndarray,
    device: str,
) -> np.ndarray:
    model = AffinityModel.load_from_checkpoint(str(checkpoint), map_location="cpu").to(device)
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(fp_indices), 1024):
            stop = min(start + 1024, len(fp_indices))
            rows = fp_indices[start:stop]
            prediction = model(
                torch.as_tensor(np.asarray(fps[rows], dtype=np.float32), device=device),
                torch.as_tensor(np.asarray(props[rows], dtype=np.float32), device=device),
                torch.as_tensor(target_indices[start:stop], dtype=torch.long, device=device),
                torch.as_tensor(endpoint_indices[start:stop], dtype=torch.long, device=device),
            ).squeeze(1)
            output.append(prediction.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(output).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--metrics-csv", type=Path, action="append", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-metadata", type=Path, required=True)
    parser.add_argument("--h56-cache-dir", type=Path, required=True)
    parser.add_argument("--h63-result", type=Path, required=True)
    parser.add_argument("--predictions-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoint) != 3 or len(args.metrics_csv) != 3:
        raise RuntimeError("H64 requires exactly seeds 42/43/44")
    started = time.perf_counter()
    metadata_columns = [
        "target_chembl_id",
        "assay_chembl_id",
        "ligand_chembl_id",
        "standard_type",
        "split",
        "composite_assay",
    ]
    metadata = pq.read_table(
        args.validation_metadata, columns=metadata_columns
    ).to_pandas()
    validation = np.load(args.data_dir / "val.npz", allow_pickle=True)
    expected_ligands = metadata.ligand_chembl_id.astype(str).to_numpy()
    if not np.array_equal(expected_ligands, validation["ligand_ids"].astype(str)):
        raise RuntimeError("H64 validation order mismatch")

    h56_members = []
    for seed in H56_SEEDS:
        s1_column = f"pred_s1_seed{seed}"
        s2_column = f"pred_s2_seed{seed}"
        s1 = pq.read_table(
            args.h56_cache_dir / f"h56_s1_seed{seed}.parquet",
            columns=["ligand_chembl_id", s1_column],
        ).to_pandas()
        s2 = pq.read_table(
            args.h56_cache_dir / f"h56_s2_seed{seed}.parquet",
            columns=["ligand_chembl_id", s2_column],
        ).to_pandas()
        if not np.array_equal(s1.ligand_chembl_id.astype(str), expected_ligands):
            raise RuntimeError("H64 H56 S1 order mismatch")
        if not np.array_equal(s2.ligand_chembl_id.astype(str), expected_ligands):
            raise RuntimeError("H64 H56 S2 order mismatch")
        h56_members.append(
            np.where(
                metadata.split.to_numpy() == H63.TIERS[0],
                s1[s1_column].to_numpy(np.float32),
                s2[s2_column].to_numpy(np.float32),
            )
        )
    h56_mean = np.mean(np.stack(h56_members), axis=0, dtype=np.float32)

    fp_archive = np.load(args.data_dir / "fingerprints_ecfp4.npz", allow_pickle=True)
    prop_archive = np.load(args.data_dir / "mol_properties.npz", allow_pickle=True)
    gpu_rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in gpu_rows if row["free"]]
    if not free:
        raise RuntimeError("H64 evaluation GPU guard found no free GPU")
    device = f"cuda:{free[0]}"
    full_members = []
    curve_records = {}
    for seed, checkpoint, metrics_path in zip(SEEDS, args.checkpoint, args.metrics_csv):
        raw = pd.read_csv(metrics_path)
        curve = raw.loc[
            raw.val_pearson_r.notna(), ["epoch", "val_loss", "val_pearson_r"]
        ]
        curve_records[str(seed)] = [
            {
                "epoch": int(row.epoch),
                "val_loss": float(row.val_loss),
                "val_pearson_r": float(row.val_pearson_r),
            }
            for row in curve.itertuples(index=False)
        ]
        full_members.append(
            infer(
                checkpoint,
                fp_archive["fps"],
                prop_archive["props"],
                validation["fp_indices"].astype(np.int64),
                validation["target_indices"].astype(np.int64),
                validation["standard_type_indices"].astype(np.int64),
                device,
            )
        )
    full_seed_mean = np.mean(np.stack(full_members), axis=0, dtype=np.float32)
    primary = ((full_seed_mean + h56_mean) / 2.0).astype(np.float32)
    predictions = metadata.copy()
    for seed, values in zip(SEEDS, full_members):
        predictions[f"pred_full_seed{seed}"] = values
    predictions["pred_full_seed_mean"] = full_seed_mean
    predictions["pred_h56"] = h56_mean
    predictions["pred_primary"] = primary
    prediction_columns = [column for column in predictions if column.startswith("pred_")]
    finite = bool(np.isfinite(predictions[prediction_columns].to_numpy()).all())
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.predictions_output, index=False)

    labels = validation["labels"].astype(np.float64)
    predictions["pchembl_value"] = labels
    metric_names = [f"full_seed{seed}" for seed in SEEDS] + [
        "full_seed_mean",
        "h56",
        "primary",
    ]
    metrics = {
        name: H63.bundle(predictions, f"pred_{name}") for name in metric_names
    }
    h63 = json.loads(args.h63_result.read_text())
    h63_overall = float(h63["metrics"]["fixed_mean"]["overall"]["macro_assay_pearson"])
    h63_hard = float(
        h63["metrics"]["fixed_mean"]["by_novelty"][H63.TIERS[0]][
            "macro_assay_pearson"
        ]
    )
    seed42_overall = metrics["full_seed42"]["overall"]["macro_assay_pearson"]
    full_mean_overall = metrics["full_seed_mean"]["overall"]["macro_assay_pearson"]
    primary_overall = metrics["primary"]["overall"]["macro_assay_pearson"]
    primary_hard = metrics["primary"]["by_novelty"][H63.TIERS[0]]["macro_assay_pearson"]
    curves_finite = all(
        len(curve_records[str(seed)]) == 5
        and np.isfinite(
            [[row["val_loss"], row["val_pearson_r"]] for row in curve_records[str(seed)]]
        ).all()
        and max(row["val_pearson_r"] for row in curve_records[str(seed)]) >= 0.28
        for seed in SEEDS
    )
    gates = {
        "three_five_epoch_finite_curves_best_at_least_0.28": bool(curves_finite),
        "finite_predictions": finite,
        "same_rows_and_assays": all(
            metrics[name]["overall"]["eligible_rows"]
            == metrics["full_seed42"]["overall"]["eligible_rows"]
            and metrics[name]["overall"]["eligible_assays"]
            == metrics["full_seed42"]["overall"]["eligible_assays"]
            for name in metric_names
        ),
        "full_seed_mean_plus_0.01_vs_seed42": full_mean_overall - seed42_overall >= 0.01,
        "primary_plus_0.005_vs_h63": primary_overall - h63_overall >= 0.005,
        "primary_hard_noninferior_minus_0.005": primary_hard >= h63_hard - 0.005,
    }
    result = {
        "protocol": "data/protocols/ntab_full_seed_ensemble_v1.md",
        "classification": "opened_ntab_validation_full_seed_ensemble_smoke",
        "training_curves": curve_records,
        "metrics": metrics,
        "deltas": {
            "full_seed_mean_vs_seed42": full_mean_overall - seed42_overall,
            "primary_vs_h63": primary_overall - h63_overall,
            "primary_hard_vs_h63": primary_hard - h63_hard,
        },
        "gates": gates,
        "h64_status": "PASS" if all(gates.values()) else "FAIL",
        "opened_test_diagnostic_authorized": bool(all(gates.values())),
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
    if result["h64_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

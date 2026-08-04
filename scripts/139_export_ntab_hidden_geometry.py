#!/usr/bin/env python3
"""H83 outcome-free hidden-geometry export for frozen NTAB checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpu_guard import snapshot


SEEDS = (42, 43, 44)
PREDICTION_COLUMNS = ("full_seed42", "full_seed43", "full_seed44")
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
GEOMETRY_NAMES = (
    "hidden_norm_mean",
    "hidden_norm_std",
    "centroid_norm",
    "covariance_trace",
    "effective_rank",
    "top_eigenvalue_share",
    "output_alignment_mean",
    "output_alignment_std",
    "pseudo_nc1_within_between",
    "pseudo_simplex_deviation",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry(projected: np.ndarray, hidden_norm: np.ndarray, alignment: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    centered = projected - projected.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(projected) - 1, 1)
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance), 0.0, None)
    total = float(eigenvalues.sum())
    probabilities = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    positive = probabilities > 0
    effective_rank = float(np.exp(-np.sum(probabilities[positive] * np.log(probabilities[positive])))) if positive.any() else 0.0

    order = np.argsort(prediction, kind="mergesort")
    tertile = np.empty(len(prediction), dtype=np.int64)
    tertile[order] = np.minimum(2, np.arange(len(prediction)) * 3 // len(prediction))
    centroids = np.stack([projected[tertile == value].mean(axis=0) for value in range(3)])
    within = float(np.mean([np.mean(np.sum((projected[tertile == value] - centroids[value]) ** 2, axis=1)) for value in range(3)]))
    global_centroid = projected.mean(axis=0)
    between = float(np.mean(np.sum((centroids - global_centroid) ** 2, axis=1)))
    centered_centroids = centroids - centroids.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered_centroids, axis=1, keepdims=True)
    normalized = centered_centroids / np.maximum(norms, 1e-12)
    cosine = normalized @ normalized.T
    off_diagonal = cosine[np.triu_indices(3, 1)]
    return {
        "hidden_norm_mean": float(np.mean(hidden_norm)),
        "hidden_norm_std": float(np.std(hidden_norm)),
        "centroid_norm": float(np.linalg.norm(projected.mean(axis=0))),
        "covariance_trace": total,
        "effective_rank": effective_rank,
        "top_eigenvalue_share": float(eigenvalues[-1] / total) if total > 0 else 0.0,
        "output_alignment_mean": float(np.mean(alignment)),
        "output_alignment_std": float(np.std(alignment)),
        "pseudo_nc1_within_between": within / (between + 1e-12),
        "pseudo_simplex_deviation": float(np.mean(np.abs(off_diagonal + 0.5))),
    }


def extract(
    checkpoint: Path,
    fps: np.ndarray,
    props: np.ndarray,
    validation: np.lib.npyio.NpzFile,
    projection: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from ntab_baseline.model import AffinityModel

    model = AffinityModel.load_from_checkpoint(str(checkpoint), map_location="cpu").to(device)
    model.eval()
    predictions, projected_rows, norm_rows, alignment_rows = [], [], [], []
    output_direction = model.head[6].weight.detach().to(device).squeeze(0)
    output_direction_norm = torch.linalg.vector_norm(output_direction).clamp_min(1e-12)
    projection_tensor = torch.as_tensor(projection, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, len(validation["fp_indices"]), 512):
            stop = min(start + 512, len(validation["fp_indices"]))
            indices = validation["fp_indices"][start:stop].astype(np.int64)
            fp = torch.as_tensor(np.asarray(fps[indices], dtype=np.float32), device=device)
            prop = torch.as_tensor(np.asarray(props[indices], dtype=np.float32), device=device)
            target = torch.as_tensor(validation["target_indices"][start:stop].astype(np.int64), dtype=torch.long, device=device)
            endpoint = torch.as_tensor(validation["standard_type_indices"][start:stop].astype(np.int64), dtype=torch.long, device=device)
            fp_hidden = model.fp_encoder(torch.log1p(fp))
            combined = torch.cat([fp_hidden, model.target_embedding(target), prop], dim=1)
            first = model.head[2](model.head[1](model.head[0](combined)))
            hidden = model.head[5](model.head[4](model.head[3](first)))
            prediction = model.head[6](hidden) + model.target_bias(target) + model.assay_type_bias(endpoint)
            hidden_norm = torch.linalg.vector_norm(hidden, dim=1).clamp_min(1e-12)
            alignment = (hidden @ output_direction) / (hidden_norm * output_direction_norm)
            predictions.append(prediction.squeeze(1).cpu().numpy().astype(np.float32))
            projected_rows.append((hidden @ projection_tensor).cpu().numpy().astype(np.float32))
            norm_rows.append(hidden_norm.cpu().numpy().astype(np.float32))
            alignment_rows.append(alignment.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    return (
        np.concatenate(predictions),
        np.concatenate(projected_rows),
        np.concatenate(norm_rows),
        np.concatenate(alignment_rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-ledger", type=Path, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--geometry-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.checkpoint) != 3:
        raise RuntimeError("H83 requires exact seeds 42/43/44")
    started = time.perf_counter()
    torch.set_num_threads(32)

    metadata_columns = KEYS + ["composite_assay", *PREDICTION_COLUMNS]
    metadata = pd.read_parquet(args.validation_ledger, columns=metadata_columns)
    if len(metadata) != 22302:
        raise RuntimeError("H83 requires the exact 22,302-row H81 ledger")
    validation = np.load(args.data_dir / "val.npz", allow_pickle=True)
    if not np.array_equal(metadata.ligand_chembl_id.astype(str).to_numpy(), validation["ligand_ids"].astype(str)):
        raise RuntimeError("H83 validation order differs from official preprocessed order")
    fp_archive = np.load(args.data_dir / "fingerprints_ecfp4.npz", allow_pickle=True)
    prop_archive = np.load(args.data_dir / "mol_properties.npz", allow_pickle=True)
    gpu_rows = snapshot(memory_limit_mib=64)
    selected = [row for row in gpu_rows if int(row["index"]) == args.device_index]
    if len(selected) != 1 or not selected[0]["free"]:
        raise RuntimeError(f"H83 requested GPU {args.device_index} is not free")
    device = f"cuda:{args.device_index}"
    rng = np.random.default_rng(20260719)
    projection = rng.normal(0.0, 1.0 / math.sqrt(64), size=(2048, 64)).astype(np.float32)

    assay_rows = [
        {
            "target_chembl_id": str(group.target_chembl_id.iloc[0]),
            "composite_assay": str(assay),
            "rows": int(len(group)),
        }
        for assay, group in metadata.groupby("composite_assay", sort=True)
        if len(group) >= 10
    ]
    output = pd.DataFrame.from_records(assay_rows)
    replay = {}
    for seed, checkpoint, prediction_column in zip(SEEDS, args.checkpoint, PREDICTION_COLUMNS):
        prediction, projected, hidden_norm, alignment = extract(
            checkpoint,
            fp_archive["fps"],
            prop_archive["props"],
            validation,
            projection,
            device,
        )
        maximum = float(np.max(np.abs(prediction - metadata[prediction_column].to_numpy(np.float32))))
        replay[str(seed)] = {"maximum_absolute_difference": maximum, "passes_1e-5": maximum <= 1e-5}
        if maximum > 1e-5:
            raise RuntimeError(f"H83 seed {seed} prediction replay differs by {maximum}")
        records = []
        for assay, group in metadata.groupby("composite_assay", sort=True):
            if len(group) < 10:
                continue
            indices = group.index.to_numpy(np.int64)
            record = {"composite_assay": str(assay)}
            values = geometry(projected[indices], hidden_norm[indices], alignment[indices], prediction[indices])
            record.update({f"seed{seed}_{name}": value for name, value in values.items()})
            records.append(record)
        output = output.merge(pd.DataFrame.from_records(records), on="composite_assay", validate="one_to_one")
        del projected, hidden_norm, alignment, prediction

    for name in GEOMETRY_NAMES:
        columns = [f"seed{seed}_{name}" for seed in SEEDS]
        values = output[columns].to_numpy(np.float64)
        output[f"seed_mean_{name}"] = values.mean(axis=1)
        output[f"seed_std_{name}"] = values.std(axis=1)
        output[f"seed_range_{name}"] = values.max(axis=1) - values.min(axis=1)
    numeric = output.drop(columns=["target_chembl_id", "composite_assay"]).to_numpy(np.float64)
    if len(output) != 523 or not np.isfinite(numeric).all():
        raise RuntimeError("H83 geometry output is incomplete or non-finite")
    args.geometry_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.geometry_output, index=False)
    result = {
        "protocol": "data/protocols/bib_ntab_hidden_geometry_certificate_v1.md",
        "classification": "outcome_free_hidden_geometry_export",
        "rows": int(len(output)),
        "seeds": list(SEEDS),
        "projection_seed": 20260719,
        "projection_shape": [2048, 64],
        "prediction_replay": replay,
        "geometry_output": str(args.geometry_output),
        "geometry_sha256": sha256(args.geometry_output),
        "checkpoint_sha256": {str(seed): sha256(path) for seed, path in zip(SEEDS, args.checkpoint)},
        "gpu_snapshot_immediately_before_export": gpu_rows,
        "validation_outcome_read_count": 0,
        "opened_test_outcome_read_count": 0,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

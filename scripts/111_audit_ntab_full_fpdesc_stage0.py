#!/usr/bin/env python3
"""H59 Stage-0 artifact and one-batch gradient audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ntab_baseline.model import AffinityModel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    meta = json.loads((args.data_dir / "meta.json").read_text())
    train = np.load(args.data_dir / "train.npz", allow_pickle=True)
    val = np.load(args.data_dir / "val.npz", allow_pickle=True)
    fps_archive = np.load(args.data_dir / "fingerprints_ecfp4.npz")
    props_archive = np.load(args.data_dir / "mol_properties.npz")
    fps = fps_archive["fps"]
    props = props_archive["props"]
    n = min(256, len(train["labels"]))
    take = train["fp_indices"][:n]

    torch.manual_seed(42)
    model = AffinityModel(
        n_targets=int(meta["n_targets"]),
        n_standard_types=int(meta["n_standard_types"]),
        hidden_dim=2048,
        target_embed_dim=256,
        use_fps=True,
        use_mol_props=True,
        use_chemprop=False,
    )
    model.train()
    pred = model(
        torch.from_numpy(fps[take].astype(np.float32)),
        torch.from_numpy(props[take].astype(np.float32)),
        torch.from_numpy(train["target_indices"][:n]),
        torch.from_numpy(train["standard_type_indices"][:n]),
    ).squeeze(1)
    label = torch.from_numpy(train["labels"][:n].astype(np.float32))
    loss = F.mse_loss(pred, label)
    loss.backward()
    gradient_finite = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )
    counts = {
        "train_rows_after_official_averaging": int(len(train["labels"])),
        "validation_rows": int(len(val["labels"])),
        "fingerprinted_molecules": int(fps.shape[0]),
        "training_molecules": int(np.unique(train["fp_indices"]).size),
        "training_targets": int(meta["n_targets"]),
        "oov_targets": int(
            len(json.loads((args.data_dir / "oov_target_mapping.json").read_text()))
        ),
    }
    gates = {
        "averaged_train_rows_at_least_850000": counts[
            "train_rows_after_official_averaging"
        ]
        >= 850000,
        "training_molecules_at_least_300000": counts["training_molecules"] >= 300000,
        "validation_rows_exact_22302": counts["validation_rows"] == 22302,
        "fp_shape_exact_2048": list(fps.shape)[1] == 2048,
        "features_finite": bool(np.isfinite(fps).all() and np.isfinite(props).all()),
        "forward_finite": bool(torch.isfinite(pred).all().item()),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "gradients_finite": bool(gradient_finite),
    }
    result = {
        "protocol": "data/protocols/ntab_full_fpdesc_smoke_v1.md",
        "classification": "opened_ntab_development_stage0",
        "counts": counts,
        "feature_shapes": {"fingerprints": list(fps.shape), "properties": list(props.shape)},
        "one_batch_loss": float(loss.item()),
        "gates": gates,
        "h59_stage0_status": "PASS" if all(gates.values()) else "FAIL",
        "artifact_sha256": {
            name: file_sha256(args.data_dir / name)
            for name in [
                "fingerprints_ecfp4.npz",
                "mol_properties.npz",
                "train.npz",
                "val.npz",
                "target_index.json",
                "oov_target_mapping.json",
                "meta.json",
            ]
        },
        "outcome_context": "NTAB opened development after H57",
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h59_stage0_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

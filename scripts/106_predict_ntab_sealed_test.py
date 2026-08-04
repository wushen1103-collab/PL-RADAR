#!/usr/bin/env python3
"""Generate and hash H57 test predictions without opening outcomes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BASE = load_module("h50_base_h57", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
MODEL_MODULE = load_module("h52_model_h57", ROOT / "scripts/101_run_ntab_target_embedding_smoke.py")
CACHE = ROOT / "external/ntab_cache"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
OUTPUT = ROOT / "artifacts/predictions/h57_ntab_test_predictions.parquet"
MANIFEST = ROOT / "data/manifests/ntab_test_prediction_lock_v1.json"
SEEDS = [20260718, 20260719, 20260720]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def map_targets(training_ids: list[str], test: pd.DataFrame, targets: pd.DataFrame):
    needed = set(training_ids) | set(test["target_chembl_id"])
    table = targets[targets["target_chembl_id"].isin(needed)].copy()
    table = table.sort_values(["target_chembl_id", "uniprot_id", "sequence"], kind="mergesort")
    table = table.drop_duplicates("target_chembl_id", keep="first")
    feature_by_id = {row.target_chembl_id: BASE.protein_features(row.sequence) for row in table.itertuples(index=False)}
    if needed - set(feature_by_id):
        raise RuntimeError("missing target sequence during H57 inference")
    train_features = np.stack([feature_by_id[target] for target in training_ids]).astype(np.float64)
    train_features /= np.maximum(np.linalg.norm(train_features, axis=1, keepdims=True), 1e-12)
    mapping = {target: index for index, target in enumerate(training_ids)}
    oov = {}
    for target in sorted(set(test["target_chembl_id"]) - set(training_ids)):
        feature = feature_by_id[target].astype(np.float64)
        feature /= max(np.linalg.norm(feature), 1e-12)
        similarities = train_features @ feature
        best = int(np.flatnonzero(similarities == similarities.max())[0])
        mapping[target] = best
        oov[target] = {"mapped_target": training_ids[best], "cosine": float(similarities[best])}
    return mapping, oov


def predict_bundle(bundle_path: Path, test: pd.DataFrame, fingerprints, descriptors, ligand_index, targets, device: str):
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    training_ids = list(bundle["training_target_ids"])
    target_map, oov = map_targets(training_ids, test, targets)
    model = MODEL_MODULE.TargetEmbeddingPCM(len(training_ids)).to(device)
    model.load_state_dict(bundle["model_state"], strict=True)
    model.eval()
    ligands = test["ligand_chembl_id"].map(ligand_index).to_numpy(np.int64)
    target_ids = test["target_chembl_id"].map(target_map).to_numpy(np.int64)
    endpoint_map = {"IC50": 0, "Kd": 1, "Ki": 2}
    endpoints = test["standard_type"].map(endpoint_map).to_numpy(np.int64)
    desc_mean = np.asarray(bundle["descriptor_mean"], dtype=np.float32)
    desc_scale = np.asarray(bundle["descriptor_scale"], dtype=np.float32)
    output, batch_size = [], 4096
    with torch.inference_mode():
        for start in range(0, len(test), batch_size):
            stop = min(start + batch_size, len(test))
            fp = torch.from_numpy(np.asarray(fingerprints[ligands[start:stop]], dtype=np.float32)).to(device)
            desc_np = (np.asarray(descriptors[ligands[start:stop]], dtype=np.float32) - desc_mean) / desc_scale
            desc = torch.from_numpy(desc_np).to(device)
            target_tensor = torch.from_numpy(target_ids[start:stop]).to(device)
            endpoint_tensor = torch.from_numpy(endpoints[start:stop]).to(device)
            output.append(model(fp, desc, target_tensor, endpoint_tensor).cpu().numpy())
    prediction = np.concatenate(output) * float(bundle["label_scale"]) + float(bundle["label_mean"])
    return prediction, oov


def main() -> None:
    test = pd.read_parquet(CACHE / "h57_test_metadata.parquet")
    ligand_ids = pd.read_parquet(CACHE / "h57_test_ligand_ids.parquet")["ligand_chembl_id"].tolist()
    ligand_index = {value: index for index, value in enumerate(ligand_ids)}
    fingerprints = np.load(CACHE / "h57_test_fingerprints.npy", mmap_mode="r")
    descriptors = np.load(CACHE / "h57_test_descriptors.npy", mmap_mode="r")
    targets = pq.read_table(TARGETS).to_pandas()
    hard = test["max_sim_pre_2023"].to_numpy(float) < 0.35
    if not np.array_equal(hard, test["split"].astype(str).eq("test_sim_0.00_0.35").to_numpy()):
        raise RuntimeError("H57 novelty route does not match official hardest tier")
    routed, bundle_hashes, mappings = [], {}, {}
    for seed in SEEDS:
        predictions = {}
        for stage in ["s1", "s2"]:
            bundle_path = CACHE / f"h56_{stage}_seed{seed}.pt"
            prediction, oov = predict_bundle(
                bundle_path, test, fingerprints, descriptors, ligand_index, targets, "cuda:0"
            )
            predictions[stage] = prediction
            bundle_hashes[bundle_path.name] = sha256(bundle_path)
            mappings[f"{stage}_seed{seed}"] = {
                "exact_targets": int(test[test["target_chembl_id"].isin(torch.load(bundle_path, map_location="cpu", weights_only=False)["training_target_ids"])]["target_chembl_id"].nunique()),
                "oov_targets": len(oov),
                "oov_min_cosine": min((item["cosine"] for item in oov.values()), default=1.0),
            }
        routed.append(np.where(hard, predictions["s1"], predictions["s2"]))
    routed_matrix = np.stack(routed, axis=1)
    output = test[[
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split", "max_sim_pre_2023"
    ]].copy()
    for index, seed in enumerate(SEEDS):
        output[f"routed_seed_{seed}"] = routed_matrix[:, index]
    output["pred_pchembl"] = routed_matrix.mean(axis=1)
    output["exploratory_seed_std"] = routed_matrix.std(axis=1, ddof=0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT, index=False)
    feature_paths = [
        CACHE / "h57_test_metadata.parquet", CACHE / "h57_test_ligand_ids.parquet",
        CACHE / "h57_test_fingerprints.npy", CACHE / "h57_test_descriptors.npy",
    ]
    state = {
        "protocol": "data/protocols/ntab_sealed_test_v1.md",
        "classification": "sealed_test_prediction_lock_no_outcomes",
        "outcome_columns_read": [],
        "rows": int(len(output)),
        "seeds": SEEDS,
        "route": "s1_if_max_sim_pre_2023_below_0.35_else_s2",
        "hard_rows": int(hard.sum()),
        "bundle_sha256": bundle_hashes,
        "feature_sha256": {path.name: sha256(path) for path in feature_paths},
        "prediction_file": str(OUTPUT.relative_to(ROOT)),
        "prediction_sha256": sha256(OUTPUT),
        "mapping": mappings,
        "promoted_point_column": "pred_pchembl",
        "exploratory_only_column": "exploratory_seed_std",
        "status": "PASS",
        "plots_generated": 0,
    }
    MANIFEST.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the frozen H50 absolute-vs-assay-centered validation smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
VAL_LABELS = ROOT / "external/ntab_cache/h50_validation_labels_ch36.parquet"
CACHE = ROOT / "external/ntab_cache"
PREDICTIONS = CACHE / "h50_validation_predictions.parquet"
RESULTS = ROOT / "experiments/h50_ntab_validation_multismoke.json"
FEATURE_MANIFEST = ROOT / "data/manifests/ntab_h50_feature_mechanics_v1.json"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {letter: index for index, letter in enumerate(AA)}


def stable_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def select_complete_assays(frame: pd.DataFrame, cap: int) -> pd.DataFrame:
    frame = frame.copy()
    frame["composite_assay"] = frame["assay_chembl_id"].astype(str) + "|" + frame["standard_type"].astype(str)
    sizes = frame.groupby("composite_assay", sort=False).size().rename("rows").reset_index()
    sizes["digest"] = sizes["composite_assay"].map(stable_digest)
    sizes = sizes.sort_values(["digest", "composite_assay"], kind="mergesort")
    chosen, total = [], 0
    for group, rows in sizes[["composite_assay", "rows"]].itertuples(index=False, name=None):
        if total + int(rows) <= cap:
            chosen.append(group)
            total += int(rows)
        if total == cap:
            break
    selected = frame[frame["composite_assay"].isin(chosen)].copy()
    return selected.sort_values(
        ["composite_assay", "ligand_chembl_id"], kind="mergesort"
    ).reset_index(drop=True)


def molecule_features(item: tuple[str, str]) -> tuple[str, np.ndarray, np.ndarray]:
    ligand_id, smiles = item
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ligand_id, np.zeros(2048, dtype=np.uint8), np.full(12, np.nan, dtype=np.float32)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    sparse = generator.GetCountFingerprint(mol)
    fingerprint = np.zeros(2048, dtype=np.uint8)
    for index, count in sparse.GetNonzeroElements().items():
        fingerprint[int(index)] = min(int(count), 255)
    descriptors = np.asarray(
        [
            Descriptors.MolWt(mol) / 500.0,
            Crippen.MolLogP(mol) / 5.0,
            Descriptors.TPSA(mol) / 150.0,
            Lipinski.NumHDonors(mol) / 10.0,
            Lipinski.NumHAcceptors(mol) / 15.0,
            Lipinski.NumRotatableBonds(mol) / 15.0,
            Lipinski.RingCount(mol) / 10.0,
            Lipinski.FractionCSP3(mol),
            Lipinski.HeavyAtomCount(mol) / 60.0,
            Chem.GetFormalCharge(mol) / 5.0,
            Lipinski.NumHeteroatoms(mol) / 30.0,
            QED.qed(mol),
        ],
        dtype=np.float32,
    )
    return ligand_id, fingerprint, descriptors


def protein_features(sequence: str) -> np.ndarray:
    sequence = "".join(letter for letter in str(sequence).upper() if letter in AA_INDEX)
    result = np.zeros(149, dtype=np.float32)
    if not sequence:
        return result
    for letter in sequence:
        result[AA_INDEX[letter]] += 1.0
    result[:20] /= len(sequence)
    if len(sequence) > 1:
        for left, right in zip(sequence[:-1], sequence[1:]):
            bucket = int.from_bytes(hashlib.blake2b((left + right).encode(), digest_size=2).digest(), "little") % 128
            result[20 + bucket] += 1.0
        result[20:148] /= len(sequence) - 1
    result[148] = math.log1p(len(sequence)) / 10.0
    return result


class PCM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ligand = nn.Sequential(nn.Linear(2060, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.10), nn.Linear(512, 256), nn.GELU())
        self.protein = nn.Sequential(nn.Linear(149, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.endpoint = nn.Sequential(nn.Linear(3, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(800, 256), nn.GELU(), nn.Dropout(0.10), nn.Linear(256, 1))

    def forward(self, ligand: torch.Tensor, protein: torch.Tensor, endpoint: torch.Tensor) -> torch.Tensor:
        ligand_latent = self.ligand(ligand)
        protein_latent = self.protein(protein)
        endpoint_latent = self.endpoint(endpoint)
        combined = torch.cat([ligand_latent, protein_latent, ligand_latent * protein_latent, endpoint_latent], dim=1)
        return self.head(combined).squeeze(1)


def build_features(train: pd.DataFrame, validation: pd.DataFrame, targets: pd.DataFrame, workers: int, tag: str):
    ligand_table = pd.concat(
        [train[["ligand_chembl_id", "canonical_smiles"]], validation[["ligand_chembl_id", "canonical_smiles"]]],
        ignore_index=True,
    ).drop_duplicates("ligand_chembl_id", keep="first")
    if ligand_table.groupby("ligand_chembl_id")["canonical_smiles"].nunique().max() > 1:
        raise RuntimeError("one ligand ID maps to multiple canonical SMILES")
    ligand_table = ligand_table.sort_values("ligand_chembl_id").reset_index(drop=True)
    fp_path, desc_path, ids_path = (
        CACHE / f"{tag}_fingerprints.npy", CACHE / f"{tag}_descriptors.npy", CACHE / f"{tag}_ligand_ids.parquet"
    )
    if fp_path.exists() and desc_path.exists() and ids_path.exists():
        cached_ids = pd.read_parquet(ids_path)
        if cached_ids["ligand_chembl_id"].tolist() == ligand_table["ligand_chembl_id"].tolist():
            fingerprints = np.load(fp_path, mmap_mode="r")
            descriptors = np.load(desc_path, mmap_mode="r")
        else:
            raise RuntimeError("feature cache ligand index mismatch")
    else:
        tasks = list(ligand_table.itertuples(index=False, name=None))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(molecule_features, tasks, chunksize=256))
        fingerprints = np.stack([row[1] for row in rows])
        descriptors = np.stack([row[2] for row in rows])
        if not np.isfinite(descriptors).all():
            raise RuntimeError("invalid molecule in frozen NTAB feature set")
        np.save(fp_path, fingerprints)
        np.save(desc_path, descriptors)
        ligand_table[["ligand_chembl_id"]].to_parquet(ids_path, index=False)
        fingerprints = np.load(fp_path, mmap_mode="r")
        descriptors = np.load(desc_path, mmap_mode="r")
    ligand_index = {value: index for index, value in enumerate(ligand_table["ligand_chembl_id"])}

    target_ids = sorted(set(train["target_chembl_id"]) | set(validation["target_chembl_id"]))
    target_table = targets[targets["target_chembl_id"].isin(target_ids)].copy()
    target_table = target_table.sort_values(["target_chembl_id", "uniprot_id", "sequence"], kind="mergesort")
    target_table = target_table.drop_duplicates("target_chembl_id", keep="first")
    missing = set(target_ids) - set(target_table["target_chembl_id"])
    if missing:
        raise RuntimeError(f"missing {len(missing)} target sequences")
    proteins = np.stack([protein_features(sequence) for sequence in target_table["sequence"]])
    target_index = {value: index for index, value in enumerate(target_table["target_chembl_id"])}
    return fingerprints, descriptors, ligand_index, proteins, target_index


def indices(frame: pd.DataFrame, ligand_index: dict, target_index: dict):
    ligands = frame["ligand_chembl_id"].map(ligand_index).to_numpy(np.int64)
    proteins = frame["target_chembl_id"].map(target_index).to_numpy(np.int64)
    endpoint_map = {"IC50": 0, "Kd": 1, "Ki": 2}
    endpoints = frame["standard_type"].map(endpoint_map).to_numpy(np.int64)
    if (ligands < 0).any() or (proteins < 0).any() or (endpoints < 0).any():
        raise RuntimeError("feature index mapping failed")
    return ligands, proteins, endpoints


def train_predict(
    name: str, y_train: np.ndarray, arrays: tuple, fingerprints: np.ndarray,
    descriptors: np.ndarray, protein_matrix: np.ndarray, device: str, seed: int,
) -> tuple[np.ndarray, list[float]]:
    train_lig, train_prot, train_ep, val_lig, val_prot, val_ep = arrays
    mean, scale = float(y_train.mean()), float(y_train.std())
    if scale <= 0:
        raise RuntimeError(f"zero target scale for {name}")
    standardized = ((y_train - mean) / scale).astype(np.float32)
    desc_mean = descriptors[train_lig].mean(axis=0).astype(np.float32)
    desc_scale = descriptors[train_lig].std(axis=0).astype(np.float32)
    desc_scale[desc_scale < 1e-6] = 1.0
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PCM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    batch_size, losses = 4096, []

    def make_batch(lig_idx, prot_idx, ep_idx):
        fp = np.log1p(np.asarray(fingerprints[lig_idx], dtype=np.float32))
        desc = (np.asarray(descriptors[lig_idx], dtype=np.float32) - desc_mean) / desc_scale
        ligand = torch.from_numpy(np.concatenate([fp, desc], axis=1)).to(device, non_blocking=True)
        protein = torch.from_numpy(np.asarray(protein_matrix[prot_idx], dtype=np.float32)).to(device, non_blocking=True)
        endpoint = torch.nn.functional.one_hot(torch.from_numpy(ep_idx), num_classes=3).float().to(device, non_blocking=True)
        return ligand, protein, endpoint

    model.train()
    for epoch in range(10):
        order = np.random.default_rng(seed + epoch).permutation(len(y_train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            ligand, protein, endpoint = make_batch(train_lig[batch], train_prot[batch], train_ep[batch])
            target = torch.from_numpy(standardized[batch]).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(ligand, protein, endpoint)
            loss = torch.nn.functional.mse_loss(prediction, target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(y_train))

    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(val_lig), batch_size):
            stop = min(start + batch_size, len(val_lig))
            ligand, protein, endpoint = make_batch(val_lig[start:stop], val_prot[start:stop], val_ep[start:stop])
            predictions.append(model(ligand, protein, endpoint).cpu().numpy())
    return np.concatenate(predictions) * scale + mean, losses


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def metrics(frame: pd.DataFrame, prediction: str) -> dict:
    y, pred = frame["pchembl_value"].to_numpy(float), frame[prediction].to_numpy(float)
    correlations = []
    for _, group in frame.groupby("composite_assay", sort=True):
        if len(group) >= 10:
            value = correlation(group["pchembl_value"].to_numpy(float), group[prediction].to_numpy(float))
            if math.isfinite(value):
                correlations.append(value)
    return {
        "rows": int(len(frame)),
        "eligible_assays": len(correlations),
        "macro_assay_pearson": float(np.mean(correlations)),
        "micro_pearson": correlation(y, pred),
        "micro_mae": float(np.mean(np.abs(y - pred))),
    }


def assay_correlations(frame: pd.DataFrame, prediction: str) -> pd.Series:
    result = {}
    for key, group in frame.groupby("composite_assay", sort=True):
        if len(group) >= 10:
            value = correlation(group["pchembl_value"].to_numpy(float), group[prediction].to_numpy(float))
            if math.isfinite(value):
                result[key] = value
    return pd.Series(result, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["S1", "S2"], default="S1")
    parser.add_argument("--max-train", type=int, default=256000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers > max(1, (os.cpu_count() or 1) - 30):
        raise RuntimeError("worker request violates 30-core reserve")
    if args.stage == "S1" and args.max_train > 256000:
        raise RuntimeError("S1 train cap exceeds protocol")
    if args.stage == "S2" and args.max_train > 768000:
        raise RuntimeError("S2 train cap exceeds protocol")
    started = time.time()
    parquet = pq.ParquetFile(ACTIVITIES)
    split_column = parquet.schema_arrow.names.index("split")
    split_stats = parquet.metadata.row_group(0).column(split_column).statistics
    if split_stats.min != "train" or split_stats.max != "train":
        raise RuntimeError("row group 0 is not physically train-only")
    train_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "split", "canonical_smiles",
    ]
    if not args.prepare_only:
        train_columns.append("pchembl_value_filled")
    train_pool = parquet.read_row_group(0, columns=train_columns).to_pandas()
    if set(train_pool["split"]) != {"train"}:
        raise RuntimeError("non-train row entered safe training pool")
    train_pool = train_pool.rename(columns={"pchembl_value_filled": "pchembl_value"})
    train = select_complete_assays(train_pool, args.max_train)
    val_meta_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "split", "max_sim_pre_2022", "canonical_smiles",
    ]
    val_meta = pq.read_table(ACTIVITIES, columns=val_meta_columns).to_pandas()
    val_meta = val_meta[val_meta["split"].astype(str).str.startswith("val_")]
    validation = val_meta.copy()
    validation["composite_assay"] = validation["assay_chembl_id"].astype(str) + "|" + validation["standard_type"].astype(str)
    targets = pq.read_table(TARGETS).to_pandas()

    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"h50_{args.stage.lower()}_{args.max_train}"
    fingerprints, descriptors, ligand_index, protein_matrix, target_index = build_features(
        train, validation, targets, args.workers, tag
    )
    if args.prepare_only:
        state = {
            "protocol": "data/protocols/ntab_validation_multismoke_v1.md",
            "classification": "label_free_feature_mechanics",
            "outcome_columns_read": [],
            "train_pool_rows": int(len(train_pool)),
            "selected_train_rows": int(len(train)),
            "selected_train_assays": int(train["composite_assay"].nunique()),
            "validation_rows": int(len(validation)),
            "unique_feature_ligands": int(len(fingerprints)),
            "protein_feature_rows": int(len(protein_matrix)),
            "fingerprint_shape": list(fingerprints.shape),
            "descriptor_shape": list(descriptors.shape),
            "status": "PASS",
        }
        FEATURE_MANIFEST.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(state, indent=2, sort_keys=True))
        return

    val_labels = pd.read_parquet(VAL_LABELS)
    if val_labels["pchembl_value"].isna().any():
        raise RuntimeError("validation reconstruction is incomplete")
    keys = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
    validation = validation.merge(val_labels[[*keys, "pchembl_value"]], on=keys, how="inner", validate="one_to_one")
    train_lig, train_prot, train_ep = indices(train, ligand_index, target_index)
    val_lig, val_prot, val_ep = indices(validation, ligand_index, target_index)
    arrays = (train_lig, train_prot, train_ep, val_lig, val_prot, val_ep)
    y_absolute = train["pchembl_value"].to_numpy(np.float32)
    group_mean = train.groupby("composite_assay")["pchembl_value"].transform("mean").to_numpy(np.float32)
    y_centered = y_absolute - group_mean
    absolute, absolute_losses = train_predict(
        "absolute", y_absolute, arrays, fingerprints, descriptors, protein_matrix, args.device, 20260718
    )
    centered_residual, centered_losses = train_predict(
        "centered", y_centered, arrays, fingerprints, descriptors, protein_matrix, args.device, 20260718
    )
    target_endpoint = train.groupby(["target_chembl_id", "standard_type"])["pchembl_value"].mean()
    endpoint = train.groupby("standard_type")["pchembl_value"].mean()
    global_mean = float(train["pchembl_value"].mean())
    offsets = []
    for target, standard_type in validation[["target_chembl_id", "standard_type"]].itertuples(index=False, name=None):
        offsets.append(float(target_endpoint.get((target, standard_type), endpoint.get(standard_type, global_mean))))
    validation = validation.copy()
    validation["pred_absolute"] = absolute
    validation["pred_centered"] = centered_residual + np.asarray(offsets)
    validation.to_parquet(PREDICTIONS, index=False)

    primary_abs, primary_centered = metrics(validation, "pred_absolute"), metrics(validation, "pred_centered")
    by_novelty = {}
    for split, group in validation.groupby("split", sort=True):
        by_novelty[str(split)] = {
            "absolute": metrics(group, "pred_absolute"),
            "centered": metrics(group, "pred_centered"),
        }
    by_endpoint = {}
    for endpoint_name, group in validation.groupby("standard_type", sort=True):
        by_endpoint[str(endpoint_name)] = {
            "absolute": metrics(group, "pred_absolute"),
            "centered": metrics(group, "pred_centered"),
        }
    corr_abs = assay_correlations(validation, "pred_absolute")
    corr_centered = assay_correlations(validation, "pred_centered")
    paired = pd.concat([corr_abs.rename("absolute"), corr_centered.rename("centered")], axis=1).dropna()
    delta_per_assay = (paired["centered"] - paired["absolute"]).to_numpy()
    rng = np.random.default_rng(20260718)
    draws = rng.integers(0, len(delta_per_assay), size=(10000, len(delta_per_assay)))
    bootstrap = delta_per_assay[draws].mean(axis=1)
    ci = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    lowest_split = sorted(by_novelty)[0]
    delta = primary_centered["macro_assay_pearson"] - primary_abs["macro_assay_pearson"]
    lowest_delta = (
        by_novelty[lowest_split]["centered"]["macro_assay_pearson"]
        - by_novelty[lowest_split]["absolute"]["macro_assay_pearson"]
    )
    state = {
        "protocol": "data/protocols/ntab_validation_multismoke_v1.md",
        "stage": args.stage,
        "outcome_firewall": {
            "train_source": "physical_row_group_0_train_only",
            "validation_source": "independent_exact_ChEMBL_36_reconstruction",
            "ntab_test_outcomes_read": [],
        },
        "capacity": {
            "train_pool_rows": int(len(train_pool)), "selected_train_rows": int(len(train)),
            "selected_train_assays": int(train["composite_assay"].nunique()),
            "selected_train_targets": int(train["target_chembl_id"].nunique()),
            "validation_rows": int(len(validation)), "validation_assays": int(validation["composite_assay"].nunique()),
            "validation_targets": int(validation["target_chembl_id"].nunique()),
            "unique_feature_ligands": int(len(fingerprints)),
        },
        "absolute": primary_abs,
        "centered": primary_centered,
        "macro_pearson_delta": float(delta),
        "paired_assay_bootstrap_delta_ci95": ci,
        "lowest_novelty_split": lowest_split,
        "lowest_novelty_macro_delta": float(lowest_delta),
        "by_novelty": by_novelty,
        "by_endpoint": by_endpoint,
        "training_loss": {"absolute": absolute_losses, "centered": centered_losses},
        "s2_authorized": bool(args.stage == "S1" and delta >= 0.02 and lowest_delta >= -0.01),
        "h50_status": "PASS" if delta >= 0.03 and lowest_delta >= -0.01 and ci[0] > 0 else "FAIL",
        "wall_time_min": (time.time() - started) / 60.0,
        "plots_generated": 0,
    }
    RESULTS.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

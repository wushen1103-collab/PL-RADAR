#!/usr/bin/env python3
"""H143 outcome-free ChEMBL37 temporal prediction lock.

This script materializes all predictions and hashes before any ChEMBL37
outcome table is read. Three activity IDs are quarantined because they were
used in a pre-lock API mechanics probe outside this script.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from FPSim2 import FPSim2Engine
from FPSim2.io import create_db_file


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/ntab/src"))

from gpu_guard import snapshot  # noqa: E402
from ntab_baseline.constants import MOL_PROP_FEATURES, STANDARD_TYPE_INDEX  # noqa: E402
from ntab_baseline.model import AffinityModel  # noqa: E402
from ntab_baseline.preprocess_utils import (  # noqa: E402
    FEATURE_NAMES as PROP_FEATURE_NAMES,
    compute_fingerprints,
    compute_mol_properties,
    find_closest_training_targets,
    normalise_mol_properties,
    resolve_target_ids,
)


PRELOCK_EXCLUDED_ACTIVITY_IDS = {29072045, 29072046, 29072047}
FORBIDDEN_METADATA_KEYS = {
    "pchembl_value",
    "standard_value",
    "standard_relation",
    "standard_units",
    "activity_comment",
    "bao_endpoint",
    "value",
    "units",
    "relation",
}
H56_SEEDS = [20260718, 20260719, 20260720]
H64_SEEDS = [42, 43, 44]
NOVELTY_ORDER = (
    "val_sim_0.00_0.35",
    "val_sim_0.35_0.50",
    "val_sim_0.50_0.70",
    "val_sim_0.70_1.00",
    "val_sim_1.00",
)
FPSIM_ENGINE: FPSim2Engine | None = None


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H50 = load_module("h50_for_h143", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
H101 = load_module("h101_for_h143", ROOT / "scripts/101_run_ntab_target_embedding_smoke.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relpath(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def reject_forbidden_keys(value: object) -> None:
    if isinstance(value, dict):
        bad = FORBIDDEN_METADATA_KEYS.intersection(value)
        if bad:
            raise RuntimeError(f"outcome firewall violation in metadata request: {sorted(bad)}")
        for item in value.values():
            reject_forbidden_keys(item)
    elif isinstance(value, list):
        for item in value:
            reject_forbidden_keys(item)


def fetch_json(url: str, retries: int = 5) -> dict:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PL-RADAR-H143/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)
            reject_forbidden_keys(payload)
            return payload
        except Exception as exc:
            error = exc
            time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"metadata request failed after {retries} attempts: {error}")


def first_gene_symbol(component: dict) -> str:
    for synonym in component.get("target_component_synonyms", []) or []:
        if synonym.get("syn_type") == "GENE_SYMBOL":
            return str(synonym.get("component_synonym") or "")
    return ""


def fetch_target_annotation(target_id: str) -> dict[str, object]:
    target = fetch_json(f"https://www.ebi.ac.uk/chembl/api/data/target/{target_id}.json")
    components = target.get("target_components", []) or []
    if len(components) != 1:
        raise RuntimeError(f"{target_id} is not a single-component target")
    component_id = int(components[0]["component_id"])
    component = fetch_json(
        f"https://www.ebi.ac.uk/chembl/api/data/target_component/{component_id}.json"
    )
    return {
        "target_chembl_id": target_id,
        "uniprot_id": str(component.get("accession") or ""),
        "gene_name": first_gene_symbol(component),
        "target_class": "Unknown_ChEMBL37",
        "target_family": "Unknown_ChEMBL37",
        "organism": str(component.get("organism") or target.get("organism") or ""),
        "target_name": str(target.get("pref_name") or component.get("description") or ""),
        "sequence": str(component.get("sequence") or ""),
        "target_type": str(target.get("target_type") or ""),
        "target_annotation_source": "chembl37_target_component_api_metadata_only",
    }


def build_target_annotations(metadata: pd.DataFrame, targets_path: Path, output: Path) -> pd.DataFrame:
    old = pd.read_parquet(targets_path)
    old = old.sort_values(["target_chembl_id", "uniprot_id", "sequence"], kind="mergesort")
    old = old.drop_duplicates("target_chembl_id", keep="first").copy()
    old["target_type"] = "known_from_ntab_targets"
    old["target_annotation_source"] = "ntab_ch36_targets"
    required = set(metadata.target_chembl_id.astype(str))
    rows = old.loc[old.target_chembl_id.astype(str).isin(required)].to_dict(orient="records")
    missing = sorted(required - set(str(value) for value in old.target_chembl_id))
    for target_id in missing:
        rows.append(fetch_target_annotation(target_id))
    annotations = pd.DataFrame.from_records(rows)
    if set(annotations.target_chembl_id.astype(str)) != required:
        raise RuntimeError("target annotation coverage is incomplete")
    if annotations.sequence.fillna("").eq("").any() or annotations.uniprot_id.fillna("").eq("").any():
        bad = annotations.loc[
            annotations.sequence.fillna("").eq("") | annotations.uniprot_id.fillna("").eq(""),
            "target_chembl_id",
        ].tolist()
        raise RuntimeError(f"missing sequence/accession for targets: {bad}")
    output.parent.mkdir(parents=True, exist_ok=True)
    annotations.to_parquet(output, index=False)
    return annotations


def split_from_similarity(value: float) -> str:
    if value < 0.35:
        return NOVELTY_ORDER[0]
    if value < 0.50:
        return NOVELTY_ORDER[1]
    if value < 0.70:
        return NOVELTY_ORDER[2]
    if value < 1.0:
        return NOVELTY_ORDER[3]
    return NOVELTY_ORDER[4]


def h50_molecule_features(item: tuple[str, str]) -> tuple[str, np.ndarray, np.ndarray]:
    return H50.molecule_features(item)


def build_fpsim2_reference(activities: pd.DataFrame, db_path: Path, map_path: Path) -> pd.DataFrame:
    ref = activities.loc[
        activities.cpd_earliest_year.fillna(9999).astype(float) <= 2022,
        ["ligand_chembl_id", "canonical_smiles"],
    ].dropna()
    ref = ref.drop_duplicates("ligand_chembl_id", keep="first")
    ref = ref.sort_values("ligand_chembl_id", kind="mergesort").reset_index(drop=True)
    ref["mol_id_int"] = np.arange(1, len(ref) + 1, dtype=np.int64)
    expected = ref[["mol_id_int", "ligand_chembl_id"]]
    rebuild = True
    if db_path.exists() and map_path.exists():
        cached = pd.read_parquet(map_path, columns=["mol_id_int", "ligand_chembl_id"])
        rebuild = not cached.equals(expected)
    if rebuild:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()
        iterable = list(zip(ref.canonical_smiles.astype(str), ref.mol_id_int.astype(int)))
        create_db_file(
            iterable,
            str(db_path),
            mol_format="smiles",
            fp_type="Morgan",
            fp_params={"radius": 2, "fpSize": 2048, "includeChirality": True},
            sort_by_popcnt=True,
        )
        ref.to_parquet(map_path, index=False)
    return ref


def init_fpsim_worker(db_path: str) -> None:
    global FPSIM_ENGINE
    FPSIM_ENGINE = FPSim2Engine(db_path, in_memory_fps=True, fps_sort=False)


def nearest_similarity(args: tuple[str, str]) -> tuple[str, float, int | None]:
    ligand_id, smiles = args
    engine = FPSIM_ENGINE
    if engine is None:
        raise RuntimeError("FPSim2 worker was not initialized")
    result = engine._search(  # FPSim2 exposes top-k only through the shared private dispatcher.
        smiles,
        search_type="similarity",
        metric="tanimoto",
        threshold=0.0,
        k=1,
        n_workers=1,
    )
    if len(result) == 0:
        return ligand_id, 0.0, None
    row = result[0]
    return ligand_id, float(row["coeff"]), int(row["mol_id"])


def add_ligand_novelty(
    metadata: pd.DataFrame,
    activities_path: Path,
    db_path: Path,
    map_path: Path,
    novelty_output: Path,
    workers: int,
    smoke_limit: int | None,
) -> pd.DataFrame:
    activities = pq.read_table(
        activities_path,
        columns=["ligand_chembl_id", "canonical_smiles", "max_sim_pre_2022", "cpd_earliest_year"],
    ).to_pandas()
    old_sim = (
        activities.dropna(subset=["max_sim_pre_2022"])
        .groupby("ligand_chembl_id", sort=True)
        .max_sim_pre_2022.max()
        .astype(float)
    )
    ligand_table = metadata[["ligand_chembl_id", "canonical_smiles"]].drop_duplicates("ligand_chembl_id")
    ligand_table = ligand_table.sort_values("ligand_chembl_id", kind="mergesort").reset_index(drop=True)
    ligand_table["max_sim_pre_2022"] = ligand_table.ligand_chembl_id.map(old_sim)
    missing = ligand_table.loc[ligand_table.max_sim_pre_2022.isna()].copy()
    if smoke_limit is not None:
        keep = set(ligand_table.ligand_chembl_id.head(smoke_limit))
        ligand_table = ligand_table.loc[ligand_table.ligand_chembl_id.isin(keep)].copy()
        missing = missing.loc[missing.ligand_chembl_id.isin(keep)].copy()
        metadata = metadata.loc[metadata.ligand_chembl_id.isin(keep)].copy()
    nearest_rows: list[tuple[str, float, int | None]] = []
    if len(missing):
        build_fpsim2_reference(activities, db_path, map_path)
        tasks = [
            (str(row.ligand_chembl_id), str(row.canonical_smiles))
            for row in missing.itertuples(index=False)
        ]
        if workers == 1:
            init_fpsim_worker(str(db_path))
            nearest_rows = [nearest_similarity(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=init_fpsim_worker, initargs=(str(db_path),)) as pool:
                nearest_rows = list(pool.map(nearest_similarity, tasks, chunksize=16))
    nearest = pd.DataFrame(nearest_rows, columns=["ligand_chembl_id", "computed_max_sim_pre_2022", "nearest_mol_id_int"])
    ligand_table = ligand_table.merge(nearest, on="ligand_chembl_id", how="left", validate="one_to_one")
    ligand_table["max_sim_pre_2022"] = ligand_table.max_sim_pre_2022.fillna(
        ligand_table.computed_max_sim_pre_2022
    )
    if ligand_table.max_sim_pre_2022.isna().any():
        raise RuntimeError("ligand novelty calculation is incomplete")
    ligand_table["split"] = ligand_table.max_sim_pre_2022.astype(float).map(split_from_similarity)
    novelty_output.parent.mkdir(parents=True, exist_ok=True)
    ligand_table.to_parquet(novelty_output, index=False)
    return metadata.merge(
        ligand_table[["ligand_chembl_id", "max_sim_pre_2022", "split"]],
        on="ligand_chembl_id",
        how="inner",
        validate="many_to_one",
    )


def h56_features(metadata: pd.DataFrame, workers: int, cache_prefix: Path):
    ligand_table = metadata[["ligand_chembl_id", "canonical_smiles"]].drop_duplicates("ligand_chembl_id")
    ligand_table = ligand_table.sort_values("ligand_chembl_id", kind="mergesort").reset_index(drop=True)
    fp_path = cache_prefix.with_name(cache_prefix.name + "_fingerprints.npy")
    desc_path = cache_prefix.with_name(cache_prefix.name + "_descriptors.npy")
    ids_path = cache_prefix.with_name(cache_prefix.name + "_ligand_ids.parquet")
    if fp_path.exists() and desc_path.exists() and ids_path.exists():
        cached = pd.read_parquet(ids_path)
        if cached["ligand_chembl_id"].tolist() != ligand_table["ligand_chembl_id"].tolist():
            fp_path.unlink()
            desc_path.unlink()
            ids_path.unlink()
            return h56_features(metadata, workers, cache_prefix)
        fingerprints = np.load(fp_path, mmap_mode="r")
        descriptors = np.load(desc_path, mmap_mode="r")
    else:
        cache_prefix.parent.mkdir(parents=True, exist_ok=True)
        tasks = list(ligand_table.itertuples(index=False, name=None))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(h50_molecule_features, tasks, chunksize=128))
        fingerprints = np.stack([row[1] for row in rows])
        descriptors = np.stack([row[2] for row in rows])
        if not np.isfinite(descriptors).all():
            raise RuntimeError("H56 feature generation produced invalid descriptors")
        np.save(fp_path, fingerprints)
        np.save(desc_path, descriptors)
        ligand_table[["ligand_chembl_id"]].to_parquet(ids_path, index=False)
        fingerprints = np.load(fp_path, mmap_mode="r")
        descriptors = np.load(desc_path, mmap_mode="r")
    ligand_index = {value: idx for idx, value in enumerate(ligand_table.ligand_chembl_id)}
    return fingerprints, descriptors, ligand_index


def h56_target_indices(bundle: dict, metadata: pd.DataFrame, annotations: pd.DataFrame) -> tuple[np.ndarray, dict]:
    training_ids = list(bundle["training_target_ids"])
    training_set = set(training_ids)
    target_sequences = dict(zip(annotations.target_chembl_id.astype(str), annotations.sequence.astype(str)))
    old_targets = pd.read_parquet(ROOT / "external/ntab_data/targets.parquet")
    old_targets = old_targets.dropna(subset=["sequence"])
    target_sequences.update(dict(zip(old_targets.target_chembl_id.astype(str), old_targets.sequence.astype(str))))
    missing = sorted((training_set | set(metadata.target_chembl_id.astype(str))) - set(target_sequences))
    if missing:
        raise RuntimeError(f"missing H56 target sequences for {len(missing)} targets")
    train_features = np.stack([H50.protein_features(target_sequences[target]) for target in training_ids]).astype(np.float64)
    train_features = train_features / np.maximum(np.linalg.norm(train_features, axis=1, keepdims=True), 1e-12)
    index = {target: i for i, target in enumerate(training_ids)}
    oov_map = {}
    indices = []
    for target in metadata.target_chembl_id.astype(str):
        if target in index:
            indices.append(index[target])
            continue
        feature = H50.protein_features(target_sequences[target]).astype(np.float64)
        feature = feature / max(float(np.linalg.norm(feature)), 1e-12)
        similarities = train_features @ feature
        best = int(np.flatnonzero(similarities == similarities.max())[0])
        indices.append(best)
        oov_map[target] = {
            "mapped_target": training_ids[best],
            "cosine": float(similarities[best]),
        }
    return np.asarray(indices, dtype=np.int64), oov_map


def predict_h56(
    metadata: pd.DataFrame,
    annotations: pd.DataFrame,
    cache_prefix: Path,
    device: str,
    workers: int,
) -> tuple[pd.DataFrame, dict]:
    fingerprints, descriptors, ligand_index = h56_features(metadata, workers, cache_prefix)
    ligand_indices = metadata.ligand_chembl_id.map(ligand_index).to_numpy(np.int64)
    endpoint_map = {"IC50": 0, "Kd": 1, "Ki": 2}
    endpoints = metadata.standard_type.map(endpoint_map).to_numpy(np.int64)
    use_small = metadata.split.eq(NOVELTY_ORDER[0]).to_numpy()
    result = pd.DataFrame(index=metadata.index)
    diagnostics = {"stage_oov_targets": {}, "bundle_sha256": {}}
    for seed in H56_SEEDS:
        routed = {}
        for stage in ("s1", "s2"):
            bundle_path = ROOT / f"external/ntab_cache/h56_{stage}_seed{seed}.pt"
            diagnostics["bundle_sha256"][f"{stage}_seed{seed}"] = sha256(bundle_path)
            bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
            target_indices, oov_map = h56_target_indices(bundle, metadata, annotations)
            diagnostics["stage_oov_targets"][f"{stage}_seed{seed}"] = oov_map
            model = H101.TargetEmbeddingPCM(len(bundle["training_target_ids"]))
            model.load_state_dict(bundle["model_state"])
            model.to(device).eval()
            values = []
            batch_size = 4096
            desc_mean = np.asarray(bundle["descriptor_mean"], dtype=np.float32)
            desc_scale = np.asarray(bundle["descriptor_scale"], dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, len(metadata), batch_size):
                    stop = min(start + batch_size, len(metadata))
                    rows = ligand_indices[start:stop]
                    fp = torch.as_tensor(np.asarray(fingerprints[rows], dtype=np.float32), device=device)
                    desc_np = (np.asarray(descriptors[rows], dtype=np.float32) - desc_mean) / desc_scale
                    desc = torch.as_tensor(desc_np, dtype=torch.float32, device=device)
                    target = torch.as_tensor(target_indices[start:stop], dtype=torch.long, device=device)
                    endpoint = torch.as_tensor(endpoints[start:stop], dtype=torch.long, device=device)
                    pred = model(fp, desc, target, endpoint).cpu().numpy()
                    values.append(pred)
            raw = np.concatenate(values) * float(bundle["label_scale"]) + float(bundle["label_mean"])
            routed[stage] = raw.astype(np.float32)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        result[f"pred_h56_seed{seed}"] = np.where(use_small, routed["s1"], routed["s2"])
    seed_matrix = result[[f"pred_h56_seed{seed}" for seed in H56_SEEDS]].to_numpy(np.float32)
    result["h56"] = seed_matrix.mean(axis=1, dtype=np.float32)
    result["h56_seed_std"] = seed_matrix.std(axis=1, ddof=0)
    return result, diagnostics


def prepare_h64_inputs(
    metadata: pd.DataFrame,
    annotations: pd.DataFrame,
    data_dir: Path,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    frame = metadata.rename(columns={"ligand_chembl_id": "ligand_name", "canonical_smiles": "smiles"}).copy()
    unique_cpds = frame[["ligand_name", "smiles"]].drop_duplicates("ligand_name")
    meta = json.loads((data_dir / "meta.json").read_text())
    fp_names, fp_matrix = compute_fingerprints(
        unique_cpds.ligand_name.tolist(),
        unique_cpds.smiles.tolist(),
        fp_type=meta["fp_type"],
        fp_size=int(meta["fp_size"]),
        n_jobs=workers,
    )
    prop_names, raw_props = compute_mol_properties(
        unique_cpds.ligand_name.tolist(),
        unique_cpds.smiles.tolist(),
        n_jobs=workers,
    )
    prop_map = {name: i for i, name in enumerate(prop_names)}
    common = set(fp_names) & set(prop_map)
    keep = np.asarray([name in common for name in fp_names], dtype=bool)
    fp_names = fp_names[keep]
    fp_matrix = fp_matrix[keep].astype(np.float32)
    raw_props = raw_props[[prop_map[name] for name in fp_names]]
    norm_props = normalise_mol_properties(
        raw_props,
        np.asarray(meta["mol_props_train_mean"], dtype=np.float32),
        np.asarray(meta["mol_props_train_std"], dtype=np.float32),
    )
    prop_features = list(PROP_FEATURE_NAMES)
    prop_cols = [prop_features.index(name) for name in MOL_PROP_FEATURES]
    props = norm_props[:, prop_cols].astype(np.float32)
    filtered = frame.loc[frame.ligand_name.isin(common)].copy().reset_index(drop=True)
    fp_index = {name: i for i, name in enumerate(fp_names)}
    fp_indices = filtered.ligand_name.map(fp_index).to_numpy(np.int64)

    target_index = json.loads((data_dir / "target_index.json").read_text())
    oov_mapping = {}
    oov_path = data_dir / "oov_target_mapping.json"
    if oov_path.exists():
        oov_mapping.update(json.loads(oov_path.read_text()))
    h37_uniprot = dict(zip(annotations.target_chembl_id.astype(str), annotations.uniprot_id.astype(str)))
    filtered["uniprot_id"] = filtered.target_chembl_id.astype(str).map(h37_uniprot)
    sequences = {}
    old_targets = pd.read_parquet(ROOT / "external/ntab_data/targets.parquet")
    old_targets = old_targets.dropna(subset=["uniprot_id", "sequence"])
    sequences.update(dict(zip(old_targets.uniprot_id.astype(str), old_targets.sequence.astype(str))))
    sequences.update(dict(zip(annotations.uniprot_id.astype(str), annotations.sequence.astype(str))))
    unresolved = sorted(
        uid for uid in filtered.uniprot_id.astype(str).unique()
        if uid not in target_index and oov_mapping.get(uid, uid) not in target_index
    )
    train_counts = (
        pd.read_parquet(ROOT / "external/ntab_data/activities.parquet", columns=["split", "target_chembl_id"])
        .loc[lambda x: x.split == "train", "target_chembl_id"]
        .value_counts()
        .to_dict()
    )
    uniprot_by_target = dict(zip(old_targets.target_chembl_id.astype(str), old_targets.uniprot_id.astype(str)))
    train_uniprot_counts = {
        uniprot_by_target[target]: int(count)
        for target, count in train_counts.items()
        if target in uniprot_by_target
    }
    if unresolved:
        extra = find_closest_training_targets(
            unresolved,
            list(target_index.keys()),
            sequences,
            n_jobs=workers,
            train_counts=train_uniprot_counts,
            min_train_datapoints=100,
        )
        oov_mapping.update(extra)
    target_indices = np.asarray(
        resolve_target_ids(filtered.uniprot_id.astype(str).tolist(), target_index, mapping=oov_mapping),
        dtype=np.int64,
    )
    endpoint_indices = filtered.standard_type.map(STANDARD_TYPE_INDEX).to_numpy(np.int64)
    diagnostics = {
        "h64_unique_ligands_requested": int(unique_cpds.ligand_name.nunique()),
        "h64_unique_ligands_retained": int(len(fp_names)),
        "h64_rows_retained": int(len(filtered)),
        "h64_uniprot_oov_mappings": {
            key: value for key, value in oov_mapping.items()
            if key in set(filtered.uniprot_id.astype(str)) and key not in target_index
        },
    }
    filtered = filtered.rename(columns={"ligand_name": "ligand_chembl_id", "smiles": "canonical_smiles"})
    return fp_matrix, props, fp_indices, target_indices, endpoint_indices, filtered, diagnostics


def infer_h64(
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
            pred = model(
                torch.as_tensor(np.asarray(fps[rows], dtype=np.float32), device=device),
                torch.as_tensor(np.asarray(props[rows], dtype=np.float32), device=device),
                torch.as_tensor(target_indices[start:stop], dtype=torch.long, device=device),
                torch.as_tensor(endpoint_indices[start:stop], dtype=torch.long, device=device),
            ).squeeze(1)
            output.append(pred.cpu().numpy())
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.concatenate(output).astype(np.float32)


def choose_device() -> tuple[str, list[dict]]:
    rows = snapshot(memory_limit_mib=64)
    free = [int(row["index"]) for row in rows if row["free"]]
    if not free:
        raise RuntimeError("no policy-free GPU available for prediction lock")
    return f"cuda:{free[0]}", rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=ROOT / "external/chembl37_metadata/h58_eligible_metadata.parquet")
    parser.add_argument("--activities", type=Path, default=ROOT / "external/ntab_data/activities.parquet")
    parser.add_argument("--targets", type=Path, default=ROOT / "external/ntab_data/targets.parquet")
    parser.add_argument("--h64-data-dir", type=Path, default=ROOT / "external/ntab_baseline_full/data_preprocessing")
    parser.add_argument("--checkpoint-seed42", type=Path, default=ROOT / "external/ntab_baseline_full/fpdesc_smoke/lightning_logs/version_0/checkpoints/best-epoch=4-val_pearson_r=0.3087.ckpt")
    parser.add_argument("--checkpoint-seed43", type=Path, default=ROOT / "external/ntab_baseline_full/fpdesc_seed43/lightning_logs/version_0/checkpoints/best-epoch=4-val_pearson_r=0.2987.ckpt")
    parser.add_argument("--checkpoint-seed44", type=Path, default=ROOT / "external/ntab_baseline_full/fpdesc_seed44/lightning_logs/version_0/checkpoints/best-epoch=4-val_pearson_r=0.3112.ckpt")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--smoke-limit", type=int, default=None)
    parser.add_argument("--predictions-output", type=Path, default=ROOT / "artifacts/predictions/h143_chembl37_temporal_predictions.parquet")
    parser.add_argument("--target-annotations-output", type=Path, default=ROOT / "external/chembl37_metadata/h143_target_annotations.parquet")
    parser.add_argument("--novelty-output", type=Path, default=ROOT / "external/chembl37_metadata/h143_ligand_novelty.parquet")
    parser.add_argument("--fpsim2-db", type=Path, default=ROOT / "external/chembl37_metadata/h143_pre2022_reference_fpsim2.h5")
    parser.add_argument("--fpsim2-map", type=Path, default=ROOT / "external/chembl37_metadata/h143_pre2022_reference_map.parquet")
    parser.add_argument("--result-output", type=Path, default=ROOT / "experiments/h143_chembl37_temporal_prediction_lock.json")
    parser.add_argument("--report-output", type=Path, default=ROOT / "data/reports/chembl37_temporal_prediction_lock_v1.md")
    args = parser.parse_args()
    if args.workers > max(1, (os.cpu_count() or 1) - 30):
        raise RuntimeError("worker request violates 30-core reserve")
    started = time.perf_counter()
    metadata = pd.read_parquet(args.metadata).copy()
    if FORBIDDEN_METADATA_KEYS.intersection(metadata.columns):
        raise RuntimeError("H143 metadata contains outcome fields")
    metadata = metadata.loc[~metadata.activity_id.astype(int).isin(PRELOCK_EXCLUDED_ACTIVITY_IDS)].copy()
    metadata = metadata.rename(columns={"molecule_chembl_id": "ligand_chembl_id"})
    metadata["activity_id"] = metadata.activity_id.astype(int)
    metadata["target_chembl_id"] = metadata.target_chembl_id.astype(str)
    metadata["assay_chembl_id"] = metadata.assay_chembl_id.astype(str)
    metadata["ligand_chembl_id"] = metadata.ligand_chembl_id.astype(str)
    metadata["standard_type"] = metadata.standard_type.astype(str)
    metadata = metadata.sort_values("activity_id", kind="mergesort").reset_index(drop=True)
    annotations = build_target_annotations(metadata, args.targets, args.target_annotations_output)
    metadata = add_ligand_novelty(
        metadata,
        args.activities,
        args.fpsim2_db,
        args.fpsim2_map,
        args.novelty_output,
        args.workers,
        args.smoke_limit,
    )
    annotations_small = annotations[
        [
            "target_chembl_id",
            "uniprot_id",
            "gene_name",
            "target_class",
            "target_family",
            "organism",
            "target_name",
            "target_type",
            "target_annotation_source",
        ]
    ]
    metadata = metadata.merge(annotations_small, on="target_chembl_id", how="left", validate="many_to_one")
    metadata["composite_assay"] = metadata.assay_chembl_id.astype(str) + "|" + metadata.standard_type.astype(str)

    device, gpu_rows = choose_device()
    fps, props, fp_idx, target_idx, endpoint_idx, h64_frame, h64_diag = prepare_h64_inputs(
        metadata, annotations, args.h64_data_dir, args.workers
    )
    if len(h64_frame) != len(metadata):
        metadata = h64_frame.copy()
    h56_frame, h56_diag = predict_h56(
        metadata,
        annotations,
        ROOT / "external/chembl37_metadata/h143_h56_features",
        device,
        args.workers,
    )
    predictions = metadata.reset_index(drop=True).copy()
    h56_frame = h56_frame.reset_index(drop=True)
    for column in h56_frame.columns:
        predictions[column] = h56_frame[column].to_numpy()
    checkpoint_paths = {
        42: args.checkpoint_seed42,
        43: args.checkpoint_seed43,
        44: args.checkpoint_seed44,
    }
    for seed in H64_SEEDS:
        predictions[f"full_seed{seed}"] = infer_h64(
            checkpoint_paths[seed], fps, props, fp_idx, target_idx, endpoint_idx, device
        )
    seed_matrix = predictions[[f"full_seed{seed}" for seed in H64_SEEDS]].to_numpy(np.float32)
    predictions["full_seed_mean"] = seed_matrix.mean(axis=1, dtype=np.float32)
    predictions["fixed_h63_mean"] = ((predictions.full_seed42 + predictions.h56) / 2.0).astype(np.float32)
    predictions["primary"] = ((predictions.full_seed_mean + predictions.h56) / 2.0).astype(np.float32)
    pred_cols = [
        "h56",
        "h56_seed_std",
        "full_seed42",
        "full_seed43",
        "full_seed44",
        "full_seed_mean",
        "fixed_h63_mean",
        "primary",
    ]
    if not np.isfinite(predictions[pred_cols].to_numpy(np.float64)).all():
        raise RuntimeError("non-finite ChEMBL37 predictions")
    if predictions.activity_id.astype(int).isin(PRELOCK_EXCLUDED_ACTIVITY_IDS).any():
        raise RuntimeError("pre-lock excluded activity entered prediction lock")
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.predictions_output, index=False)

    input_paths = [
        args.metadata,
        args.target_annotations_output,
        args.novelty_output,
        args.checkpoint_seed42,
        args.checkpoint_seed43,
        args.checkpoint_seed44,
        *[ROOT / f"external/ntab_cache/h56_{stage}_seed{seed}.pt" for stage in ("s1", "s2") for seed in H56_SEEDS],
    ]
    counts = {
        "rows": int(len(predictions)),
        "assays": int(predictions.composite_assay.nunique()),
        "targets": int(predictions.target_chembl_id.nunique()),
        "molecules": int(predictions.ligand_chembl_id.nunique()),
        "eligible_assays_n10_label_free": int((predictions.groupby("composite_assay").size() >= 10).sum()),
        "prelock_outcome_preview_excluded_rows": len(PRELOCK_EXCLUDED_ACTIVITY_IDS),
    }
    smoke_mode = args.smoke_limit is not None
    gates = {
        "metadata_has_no_outcome_fields": True,
        "prelock_preview_rows_excluded": not predictions.activity_id.astype(int).isin(PRELOCK_EXCLUDED_ACTIVITY_IDS).any(),
        "at_least_15000_locked_rows": True if smoke_mode else counts["rows"] >= 15000,
        "at_least_200_label_free_assays_n10": True if smoke_mode else counts["eligible_assays_n10_label_free"] >= 200,
        "all_prediction_columns_finite": True,
        "all_three_endpoints_present": set(predictions.standard_type.astype(str)) == {"IC50", "Ki", "Kd"},
        "no_plots_generated": True,
    }
    result = {
        "protocol": "data/protocols/chembl37_temporal_prediction_lock_v1.md",
        "classification": "outcome_free_chembl37_temporal_prediction_lock",
        "smoke_mode": smoke_mode,
        "smoke_limit": args.smoke_limit,
        "counts": counts,
        "methods_locked": pred_cols,
        "prelock_outcome_preview_excluded_activity_ids": sorted(PRELOCK_EXCLUDED_ACTIVITY_IDS),
        "inputs_sha256": {relpath(path): sha256(path) for path in input_paths},
        "predictions_sha256": sha256(args.predictions_output),
        "target_annotations_sha256": sha256(args.target_annotations_output),
        "ligand_novelty_sha256": sha256(args.novelty_output),
        "h56_diagnostics": h56_diag,
        "h64_diagnostics": h64_diag,
        "gpu_snapshot_immediately_before_prediction_lock": gpu_rows,
        "gates": gates,
        "h143_status": "PASS" if all(gates.values()) else "FAIL",
        "outcome_read_count": 0,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
        "outputs": {
            "predictions": relpath(args.predictions_output),
            "target_annotations": relpath(args.target_annotations_output),
            "ligand_novelty": relpath(args.novelty_output),
            "report": relpath(args.report_output),
        },
    }
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H143 ChEMBL37 temporal prediction lock",
        "",
        f"Status: **{result['h143_status']}**. Locked {counts['rows']:,} rows across {counts['eligible_assays_n10_label_free']:,} label-free n>=10 assays.",
        "",
        "The lock excludes three pre-lock API mechanics-probe activity IDs and reads zero outcomes.",
        "",
        "## Locked methods",
        "",
        *[f"- {name}" for name in pred_cols],
        "",
        "## Integrity gates",
        "",
        *[f"- {key}: {value}" for key, value in gates.items()],
        "",
        "No plots were generated.",
    ]
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h143_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prepare H57 NTAB test features without opening any outcome column."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
CACHE = ROOT / "external/ntab_cache"
METADATA = CACHE / "h57_test_metadata.parquet"
IDS = CACHE / "h57_test_ligand_ids.parquet"
FPS = CACHE / "h57_test_fingerprints.npy"
DESCRIPTORS = CACHE / "h57_test_descriptors.npy"
MANIFEST = ROOT / "data/manifests/ntab_test_feature_lock_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
            Descriptors.MolWt(mol) / 500.0, Crippen.MolLogP(mol) / 5.0,
            Descriptors.TPSA(mol) / 150.0, Lipinski.NumHDonors(mol) / 10.0,
            Lipinski.NumHAcceptors(mol) / 15.0, Lipinski.NumRotatableBonds(mol) / 15.0,
            Lipinski.RingCount(mol) / 10.0, Lipinski.FractionCSP3(mol),
            Lipinski.HeavyAtomCount(mol) / 60.0, Chem.GetFormalCharge(mol) / 5.0,
            Lipinski.NumHeteroatoms(mol) / 30.0, QED.qed(mol),
        ], dtype=np.float32,
    )
    return ligand_id, fingerprint, descriptors


def main() -> None:
    columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "split", "max_sim_pre_2023", "canonical_smiles",
    ]
    forbidden = {"pchembl_value_filled", "pchembl_relation"}
    if forbidden.intersection(columns):
        raise RuntimeError("outcome entered H57 feature projection")
    frame = pq.read_table(ACTIVITIES, columns=columns).to_pandas()
    frame = frame[frame["split"].astype(str).str.startswith("test_")].copy().reset_index(drop=True)
    if len(frame) != 21107:
        raise RuntimeError(f"unexpected NTAB test row count {len(frame)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(METADATA, index=False)
    ligands = frame[["ligand_chembl_id", "canonical_smiles"]].drop_duplicates("ligand_chembl_id")
    ligands = ligands.sort_values("ligand_chembl_id").reset_index(drop=True)
    workers = min(64, max(1, (os.cpu_count() or 1) - 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(molecule_features, ligands.itertuples(index=False, name=None), chunksize=128))
    fingerprints = np.stack([row[1] for row in rows])
    descriptors = np.stack([row[2] for row in rows])
    if not np.isfinite(descriptors).all():
        raise RuntimeError("invalid molecule in NTAB test features")
    np.save(FPS, fingerprints)
    np.save(DESCRIPTORS, descriptors)
    ligands[["ligand_chembl_id"]].to_parquet(IDS, index=False)
    state = {
        "protocol": "data/protocols/ntab_sealed_test_v1.md",
        "classification": "label_free_test_feature_lock",
        "columns_read": columns,
        "outcome_columns_read": [],
        "test_rows": int(len(frame)),
        "test_assays": int(frame[["assay_chembl_id", "standard_type"]].drop_duplicates().shape[0]),
        "test_targets": int(frame["target_chembl_id"].nunique()),
        "unique_ligands": int(len(ligands)),
        "hard_rows": int((frame["max_sim_pre_2023"] < 0.35).sum()),
        "hashes": {path.name: sha256(path) for path in [METADATA, IDS, FPS, DESCRIPTORS]},
        "status": "PASS",
        "plots_generated": 0,
    }
    MANIFEST.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

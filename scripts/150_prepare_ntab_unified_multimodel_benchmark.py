#!/usr/bin/env python3
"""H150: materialize the one common NTAB setting for cross-model comparison.

The resulting records are the exact H50 S1 train pool (256,000 rows) and its
22,302 row reconstructed validation cohort.  Each baseline receives the same
SMILES, target-sequence context and endpoint context; only the model family
changes in later H150 runners.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
VAL_LABELS = ROOT / "external/ntab_cache/h50_validation_labels_ch36.parquet"
OUT = ROOT / "artifacts/h150_ntab_unified_multimodel_inputs"
RESULT = ROOT / "experiments/h150_ntab_unified_multimodel_preparation.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def load_h50():
    path = ROOT / "scripts/99_run_ntab_validation_multismoke.py"
    spec = importlib.util.spec_from_file_location("h50_for_h150", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import H50 feature functions")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def context_matrix(frame: pd.DataFrame, sequences: dict[str, str], h50) -> np.ndarray:
    target_order = frame.target_chembl_id.astype(str).to_numpy()
    encoded: dict[str, np.ndarray] = {}
    for target in sorted(set(target_order)):
        sequence = sequences.get(target)
        if not sequence:
            raise RuntimeError(f"missing sequence for target {target}")
        encoded[target] = h50.protein_features(sequence)
    protein = np.stack([encoded[target] for target in target_order])
    endpoint = pd.get_dummies(frame.standard_type.astype(str)).reindex(columns=["IC50", "Kd", "Ki"], fill_value=0)
    return np.concatenate([np.stack(protein).astype(np.float32), endpoint.to_numpy(np.float32)], axis=1)


def export_rows(frame: pd.DataFrame, output: Path) -> None:
    exported = frame.copy().reset_index(drop=True)
    exported.insert(0, "row_id", np.arange(len(exported), dtype=np.int64))
    exported.rename(columns={"canonical_smiles": "smiles", "pchembl_value": "pchembl"}, inplace=True)
    exported.to_csv(
        output,
        index=False,
        columns=["row_id", *KEYS, "composite_assay", "smiles", "pchembl"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="allow replacing an incomplete H150 input directory")
    args = parser.parse_args()
    if RESULT.exists() and not args.force:
        raise RuntimeError("H150 preparation result already exists; refusing to overwrite")
    if OUT.exists() and any(OUT.iterdir()) and not args.force:
        raise RuntimeError("H150 input directory already exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    h50 = load_h50()
    parquet = pq.ParquetFile(ACTIVITIES)
    split_index = parquet.schema_arrow.names.index("split")
    split_stats = parquet.metadata.row_group(0).column(split_index).statistics
    if split_stats.min != "train" or split_stats.max != "train":
        raise RuntimeError("H150 requires H50's physically train-only row group")
    train_columns = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split", "canonical_smiles", "pchembl_value_filled"]
    train_pool = parquet.read_row_group(0, columns=train_columns).to_pandas()
    if set(train_pool.split.astype(str)) != {"train"}:
        raise RuntimeError("non-train row found in H150 train pool")
    train_pool = train_pool.rename(columns={"pchembl_value_filled": "pchembl_value"})
    train = h50.select_complete_assays(train_pool, 256000).copy()
    val_meta = pq.read_table(
        ACTIVITIES,
        columns=[*KEYS, "canonical_smiles"],
    ).to_pandas()
    validation = val_meta.loc[val_meta.split.astype(str).str.startswith("val_")].copy()
    labels = pd.read_parquet(VAL_LABELS)
    validation = validation.merge(labels[[*KEYS, "pchembl_value"]], on=KEYS, how="inner", validate="one_to_one")
    validation["composite_assay"] = validation.assay_chembl_id.astype(str) + "|" + validation.standard_type.astype(str)
    train["composite_assay"] = train.assay_chembl_id.astype(str) + "|" + train.standard_type.astype(str)
    if len(train) != 256000 or len(validation) != 22302:
        raise RuntimeError(f"unexpected H150 cohort sizes: train={len(train)} validation={len(validation)}")
    # The original H50 S1 train pool retains repeated measurements with the
    # same nominal key.  Row order is therefore the training identity; only
    # the reconstructed validation ledger must be one-to-one on its public
    # row keys.
    if validation.duplicated(KEYS).any():
        raise RuntimeError("duplicate row keys in H150 validation cohort")
    targets = pq.read_table(TARGETS, columns=["target_chembl_id", "sequence"]).to_pandas()
    targets = targets.dropna(subset=["sequence"]).sort_values(["target_chembl_id", "sequence"], kind="mergesort").drop_duplicates("target_chembl_id")
    sequences = dict(zip(targets.target_chembl_id.astype(str), targets.sequence.astype(str)))
    train_context = context_matrix(train, sequences, h50)
    validation_context = context_matrix(validation, sequences, h50)
    if train_context.shape != (256000, 152) or validation_context.shape != (22302, 152):
        raise RuntimeError(f"unexpected context shapes: {train_context.shape}, {validation_context.shape}")
    if not np.isfinite(train_context).all() or not np.isfinite(validation_context).all():
        raise RuntimeError("non-finite H150 context values")
    export_rows(train, OUT / "train.csv")
    export_rows(validation, OUT / "validation.csv")
    np.save(OUT / "train_context.npy", train_context)
    np.save(OUT / "validation_context.npy", validation_context)
    target_ids = sorted(set(train.target_chembl_id.astype(str)) | set(validation.target_chembl_id.astype(str)))
    targets.loc[targets.target_chembl_id.astype(str).isin(target_ids), ["target_chembl_id", "sequence"]].to_csv(OUT / "target_sequences.csv", index=False)
    state = {
        "protocol": "data/protocols/h150_ntab_unified_multimodel_benchmark_v1.md",
        "classification": "frozen_common_cohort_preparation",
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "validation_eligible_assays_n10": int(sum(len(group) >= 10 for _, group in validation.groupby("composite_assay"))),
        "validation_targets": int(validation.target_chembl_id.nunique()),
        "endpoints": sorted(validation.standard_type.astype(str).unique()),
        "context_shape": list(train_context.shape[1:]),
        "outputs": {
            path.name: {"sha256": sha256(path), "bytes": int(path.stat().st_size)}
            for path in sorted(OUT.iterdir())
            if path.is_file()
        },
        "gates": {
            "exact_h50_s1_train_cap": len(train) == 256000,
            "exact_h50_validation_rows": len(validation) == 22302,
            "all_three_endpoints": set(validation.standard_type.astype(str)) == {"IC50", "Kd", "Ki"},
            "finite_target_endpoint_context": True,
            "train_validation_key_disjoint": len(set(map(tuple, train[KEYS].astype(str).to_numpy())) & set(map(tuple, validation[KEYS].astype(str).to_numpy()))) == 0,
        },
        "plots_generated": 0,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

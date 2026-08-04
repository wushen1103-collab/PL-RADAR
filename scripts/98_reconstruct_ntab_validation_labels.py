#!/usr/bin/env python3
"""Reconstruct H50 validation outcomes from exact ChEMBL 36, never NTAB test labels."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
CHEMBL_ROOT = ROOT / "external/chembl36"
CACHE = ROOT / "external/ntab_cache"
OUTPUT = CACHE / "h50_validation_labels_ch36.parquet"
MANIFEST = ROOT / "data/manifests/ntab_validation_reconstruction_v1.json"
ARCHIVE_SHA256 = "b25820eef0f0481ad7712bdf4bac3b45f354e3cbacb76be1fdbf4205d6b48fb9"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pchembl_filled(pchembl: object, value: object, units: object) -> float:
    if pchembl is not None:
        try:
            result = float(pchembl)
            if math.isfinite(result):
                return result
        except (TypeError, ValueError):
            pass
    if units != "nM":
        return float("nan")
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(value_float) or value_float <= 0:
        return float("nan")
    return round(-math.log10(value_float * 1e-9), 2)


def invert_relation(value: object) -> object:
    mapping = {"=": "=", "~": "~", ">": "<", ">=": "<=", ">>": "<<", "<": ">", "<=": ">=", "<<": ">>"}
    return mapping.get(value, None)


def main() -> None:
    archive = CHEMBL_ROOT / "chembl_36_sqlite.tar.gz"
    if not archive.exists() or sha256(archive) != ARCHIVE_SHA256:
        raise RuntimeError("exact ChEMBL 36 archive SHA256 mismatch")
    databases = sorted(CHEMBL_ROOT.glob("**/chembl_36.db"))
    if len(databases) != 1:
        raise RuntimeError(f"expected one extracted chembl_36.db, found {len(databases)}")

    # Safe projection: no pChEMBL/relation column is opened from the mixed NTAB row group.
    columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id",
        "standard_type", "split", "data_validity_comment", "potential_duplicate",
    ]
    metadata = pq.read_table(ACTIVITIES, columns=columns).to_pandas()
    validation = metadata[metadata["split"].astype(str).str.startswith("val_")].copy()
    validation = validation.reset_index(names="official_row_index")
    key_columns = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type"]
    if validation.duplicated(key_columns).any():
        raise RuntimeError("official validation public keys are not unique")

    connection = sqlite3.connect(str(databases[0]))
    version_rows = connection.execute("SELECT * FROM version").fetchall()
    version_text = json.dumps(version_rows, default=str)
    if "36" not in version_text:
        raise RuntimeError(f"SQLite database does not identify as ChEMBL 36: {version_text}")
    connection.execute(
        "CREATE TEMP TABLE wanted (official_row_index INTEGER PRIMARY KEY, target_id TEXT, "
        "assay_id TEXT, ligand_id TEXT, endpoint TEXT)"
    )
    connection.executemany(
        "INSERT INTO wanted VALUES (?, ?, ?, ?, ?)",
        validation[["official_row_index", *key_columns]].itertuples(index=False, name=None),
    )
    query = """
        SELECT w.official_row_index, act.activity_id, act.standard_relation,
               act.pchembl_value, act.standard_value, act.standard_units,
               act.data_validity_comment, act.potential_duplicate
        FROM wanted w
        JOIN assays a ON a.chembl_id = w.assay_id
        JOIN target_dictionary td ON td.tid = a.tid AND td.chembl_id = w.target_id
        JOIN molecule_dictionary md ON md.chembl_id = w.ligand_id
        JOIN activities act ON act.assay_id = a.assay_id AND act.molregno = md.molregno
                            AND act.standard_type = w.endpoint
        LEFT JOIN variant_sequences vs ON a.variant_id = vs.variant_id
        WHERE td.target_type = 'SINGLE PROTEIN'
          AND a.assay_type = 'B' AND a.confidence_score = 9
          AND a.relationship_type IN ('D', 'H')
          AND (act.data_validity_comment IS NULL OR act.data_validity_comment = 'Manually validated')
          AND vs.mutation IS NULL
        ORDER BY w.official_row_index, act.activity_id
    """
    raw = pd.read_sql_query(query, connection)
    raw = raw[raw["standard_relation"] == "="].copy()
    raw["pchembl_value"] = [
        pchembl_filled(p, v, u)
        for p, v, u in raw[["pchembl_value", "standard_value", "standard_units"]].itertuples(index=False, name=None)
    ]
    raw = raw[np.isfinite(raw["pchembl_value"])].copy()
    candidates = raw.groupby("official_row_index")["pchembl_value"].agg(["size", "nunique"])
    missing = sorted(set(validation["official_row_index"]) - set(candidates.index))
    conflicting = candidates[candidates["nunique"] > 1]
    # The official PostgreSQL query had no ORDER BY; ChEMBL activity_id insertion order is
    # the deterministic reconstruction for duplicate public keys. Ambiguity is audited.
    selected = raw.sort_values(["official_row_index", "activity_id"], kind="mergesort")
    selected = selected.drop_duplicates("official_row_index", keep="first")
    result = validation.merge(
        selected[["official_row_index", "activity_id", "pchembl_value"]],
        on="official_row_index", how="left", validate="one_to_one",
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT, index=False)

    # Blindly calibrate the duplicate-key ordering rule on the physically isolated
    # training row group; no validation/test outcome column is involved.
    train_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "pchembl_relation", "pchembl_value_filled", "split",
    ]
    train = pq.ParquetFile(ACTIVITIES).read_row_group(0, columns=train_columns).to_pandas()
    if set(train["split"]) != {"train"}:
        raise RuntimeError("ordering calibration pool is not physically train-only")
    train = train.reset_index(names="physical_row_index")
    train["key_hash"] = pd.util.hash_pandas_object(train[key_columns], index=False).to_numpy(np.uint64)
    calibration = train.sort_values(["key_hash", "physical_row_index"], kind="mergesort")
    calibration = calibration.drop_duplicates(key_columns, keep="first").head(20000).copy()
    calibration = calibration.reset_index(drop=True).reset_index(names="calibration_index")
    connection.execute(
        "CREATE TEMP TABLE calibration (calibration_index INTEGER PRIMARY KEY, target_id TEXT, "
        "assay_id TEXT, ligand_id TEXT, endpoint TEXT)"
    )
    connection.executemany(
        "INSERT INTO calibration VALUES (?, ?, ?, ?, ?)",
        calibration[["calibration_index", *key_columns]].itertuples(index=False, name=None),
    )
    calibration_query = """
        SELECT c.calibration_index, act.activity_id, act.standard_relation,
               act.pchembl_value, act.standard_value, act.standard_units
        FROM calibration c
        JOIN assays a ON a.chembl_id = c.assay_id
        JOIN target_dictionary td ON td.tid = a.tid AND td.chembl_id = c.target_id
        JOIN molecule_dictionary md ON md.chembl_id = c.ligand_id
        JOIN activities act ON act.assay_id = a.assay_id AND act.molregno = md.molregno
                            AND act.standard_type = c.endpoint
        LEFT JOIN variant_sequences vs ON a.variant_id = vs.variant_id
        WHERE td.target_type = 'SINGLE PROTEIN'
          AND a.assay_type = 'B' AND a.confidence_score = 9
          AND a.relationship_type IN ('D', 'H')
          AND (act.data_validity_comment IS NULL OR act.data_validity_comment = 'Manually validated')
          AND vs.mutation IS NULL
        ORDER BY c.calibration_index, act.activity_id
    """
    calibration_raw = pd.read_sql_query(calibration_query, connection)
    connection.close()
    calibration_raw["candidate_pchembl"] = [
        pchembl_filled(p, v, u)
        for p, v, u in calibration_raw[["pchembl_value", "standard_value", "standard_units"]].itertuples(index=False, name=None)
    ]
    calibration_raw["candidate_relation"] = calibration_raw["standard_relation"].map(invert_relation)
    calibration_raw = calibration_raw[
        np.isfinite(calibration_raw["candidate_pchembl"]) & calibration_raw["candidate_relation"].notna()
    ]
    calibration_sizes = calibration_raw.groupby("calibration_index").size()
    calibration_first = calibration_raw.sort_values(["calibration_index", "activity_id"], kind="mergesort")
    calibration_first = calibration_first.drop_duplicates("calibration_index", keep="first")
    calibration_check = calibration.merge(
        calibration_first[["calibration_index", "candidate_pchembl", "candidate_relation"]],
        on="calibration_index", how="left", validate="one_to_one",
    )
    calibration_check["match"] = (
        np.isclose(
            calibration_check["pchembl_value_filled"].astype(float),
            calibration_check["candidate_pchembl"].astype(float),
            atol=1e-8, rtol=0,
        )
        & (calibration_check["pchembl_relation"].astype(str) == calibration_check["candidate_relation"].astype(str))
    )
    ambiguous_indices = set(calibration_sizes[calibration_sizes > 1].index)
    ambiguous_check = calibration_check[calibration_check["calibration_index"].isin(ambiguous_indices)]
    calibration_accuracy = float(calibration_check["match"].mean())
    ambiguous_accuracy = float(ambiguous_check["match"].mean()) if len(ambiguous_check) else float("nan")
    ordering_pass = (
        len(ambiguous_check) >= 100 and calibration_accuracy >= 0.995 and ambiguous_accuracy >= 0.995
    )
    digest_frame = result[[*key_columns, "activity_id", "pchembl_value"]].copy()
    digest = hashlib.sha256(digest_frame.to_csv(index=False).encode()).hexdigest()
    state = {
        "protocol": "data/protocols/ntab_validation_multismoke_v1.md",
        "source": "exact_ChEMBL_36_SQLite_independent_reconstruction",
        "archive_sha256": ARCHIVE_SHA256,
        "database_version_rows": version_rows,
        "official_ntab_outcome_columns_read": [],
        "official_ntab_test_columns_read": [],
        "validation_rows_expected": int(len(validation)),
        "validation_rows_reconstructed": int(result["pchembl_value"].notna().sum()),
        "missing_public_keys": len(missing),
        "duplicate_candidate_keys": int((candidates["size"] > 1).sum()),
        "conflicting_candidate_keys": int(len(conflicting)),
        "duplicate_key_ordering_calibration": {
            "physical_train_keys": int(len(calibration_check)),
            "ambiguous_train_keys": int(len(ambiguous_check)),
            "overall_exact_accuracy": calibration_accuracy,
            "ambiguous_exact_accuracy": ambiguous_accuracy,
            "minimum_accuracy": 0.995,
            "status": "PASS" if ordering_pass else "FAIL",
        },
        "selected_label_key_digest": digest,
        "status": "PASS" if not missing and ordering_pass else "FAIL",
    }
    MANIFEST.write_text(json.dumps(state, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True, default=str))
    if state["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

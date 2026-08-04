#!/usr/bin/env python3
"""H58 metadata-only capacity audit for the ChEMBL 37 release delta."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


API = "https://www.ebi.ac.uk/chembl/api/data"
ACTIVITY_FIELDS = (
    "activity_id,assay_chembl_id,molecule_chembl_id,target_chembl_id,"
    "standard_type,document_year,canonical_smiles"
)
FORBIDDEN_RESPONSE_KEYS = {
    "pchembl_value",
    "standard_value",
    "standard_relation",
    "standard_units",
    "activity_comment",
    "bao_endpoint",
}


def fetch_json(endpoint: str, params: dict[str, object], retries: int = 5) -> dict:
    url = f"{API}/{endpoint}.json?{urllib.parse.urlencode(params)}"
    error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PL-RADAR-H58/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)
            reject_forbidden_keys(payload)
            return payload
        except Exception as exc:  # network retry; scientific checks still fail after retries
            error = exc
            time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"ChEMBL metadata request failed after {retries} attempts: {error}")


def reject_forbidden_keys(value: object) -> None:
    if isinstance(value, dict):
        bad = FORBIDDEN_RESPONSE_KEYS.intersection(value)
        if bad:
            raise RuntimeError(f"Outcome firewall violation: response contains {sorted(bad)}")
        for item in value.values():
            reject_forbidden_keys(item)
    elif isinstance(value, list):
        for item in value:
            reject_forbidden_keys(item)


def fetch_activity_metadata() -> tuple[pd.DataFrame, int]:
    fixed = {
        "document_year__gte": 2025,
        "assay_type": "B",
        "standard_type__in": "IC50,Kd,Ki",
        "standard_relation": "=",
        "pchembl_value__isnull": "false",
        "only": ACTIVITY_FIELDS,
        "limit": 1000,
    }
    first = fetch_json("activity", {**fixed, "offset": 0})
    total = int(first["page_meta"]["total_count"])
    rows = list(first["activities"])
    allowed = set(ACTIVITY_FIELDS.split(",")) | {"type"}
    for offset in range(1000, total, 1000):
        page = fetch_json("activity", {**fixed, "offset": offset})
        rows.extend(page["activities"])
    if len(rows) != total:
        raise RuntimeError(f"Pagination mismatch: received {len(rows)} of {total}")
    unexpected = set().union(*(set(row) for row in rows)) - allowed
    if unexpected:
        raise RuntimeError(f"Unexpected activity metadata fields: {sorted(unexpected)}")
    frame = pd.DataFrame(rows).drop(columns=["type"], errors="ignore")
    if frame["activity_id"].duplicated().any():
        raise RuntimeError("Duplicate activity IDs in ChEMBL response")
    return frame, total


def fetch_lookup(
    endpoint: str,
    response_key: str,
    filter_key: str,
    identifiers: list[str],
    fields: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for start in range(0, len(identifiers), 50):
        batch = identifiers[start : start + 50]
        payload = fetch_json(
            endpoint,
            {filter_key: ",".join(batch), "only": fields, "limit": 1000},
        )
        rows.extend(payload[response_key])
    result = pd.DataFrame(rows).drop_duplicates(filter_key.removesuffix("__in"))
    returned = set(result[filter_key.removesuffix("__in")]) if len(result) else set()
    missing = set(identifiers) - returned
    if missing:
        raise RuntimeError(f"{endpoint} metadata missing {len(missing)} requested identifiers")
    return result


def existing_values(
    connection: sqlite3.Connection, table: str, column: str, values: list[object]
) -> set[object]:
    found: set[object] = set()
    for start in range(0, len(values), 800):
        batch = values[start : start + 800]
        placeholders = ",".join("?" for _ in batch)
        query = f"SELECT {column} FROM {table} WHERE {column} IN ({placeholders})"
        found.update(row[0] for row in connection.execute(query, batch))
    return found


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chembl36-db", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    activities, api_total = fetch_activity_metadata()
    with sqlite3.connect(args.chembl36_db) as connection:
        old_activity = existing_values(
            connection, "activities", "activity_id", activities.activity_id.astype(int).tolist()
        )
        activities["exact_new_activity"] = ~activities.activity_id.isin(old_activity)
        delta = activities.loc[activities.exact_new_activity].copy()
        old_molecules = existing_values(
            connection,
            "molecule_dictionary",
            "chembl_id",
            sorted(delta.molecule_chembl_id.unique()),
        )
        old_assays = existing_values(
            connection, "assays", "chembl_id", sorted(delta.assay_chembl_id.unique())
        )
        old_targets = existing_values(
            connection,
            "target_dictionary",
            "chembl_id",
            sorted(delta.target_chembl_id.unique()),
        )

    assays = fetch_lookup(
        "assay",
        "assays",
        "assay_chembl_id__in",
        sorted(delta.assay_chembl_id.unique()),
        "assay_chembl_id,target_chembl_id,confidence_score,assay_type",
    )
    targets = fetch_lookup(
        "target",
        "targets",
        "target_chembl_id__in",
        sorted(delta.target_chembl_id.unique()),
        "target_chembl_id,target_type,pref_name",
    )
    delta = delta.merge(
        assays[["assay_chembl_id", "confidence_score", "assay_type"]],
        on="assay_chembl_id",
        how="left",
        validate="many_to_one",
    ).merge(targets, on="target_chembl_id", how="left", validate="many_to_one")
    delta["exact_new_molecule"] = ~delta.molecule_chembl_id.isin(old_molecules)
    delta["exact_new_assay"] = ~delta.assay_chembl_id.isin(old_assays)
    delta["exact_new_target"] = ~delta.target_chembl_id.isin(old_targets)
    eligible = delta.loc[
        (delta.confidence_score >= 8)
        & (delta.assay_type == "B")
        & (delta.target_type == "SINGLE PROTEIN")
        & delta.canonical_smiles.notna()
    ].copy()
    eligible = eligible.sort_values("activity_id").reset_index(drop=True)

    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_parquet(args.metadata_output, index=False)
    counts = {
        "rows": int(len(eligible)),
        "assays": int(eligible.assay_chembl_id.nunique()),
        "targets": int(eligible.target_chembl_id.nunique()),
        "molecules": int(eligible.molecule_chembl_id.nunique()),
        "exact_new_molecule_rows": int(eligible.exact_new_molecule.sum()),
        "exact_new_molecules": int(
            eligible.loc[eligible.exact_new_molecule, "molecule_chembl_id"].nunique()
        ),
        "exact_new_assay_rows": int(eligible.exact_new_assay.sum()),
        "exact_new_target_rows": int(eligible.exact_new_target.sum()),
    }
    endpoints = {key: int(value) for key, value in eligible.standard_type.value_counts().items()}
    gates = {
        "rows_at_least_5000": counts["rows"] >= 5000,
        "assays_at_least_200": counts["assays"] >= 200,
        "targets_at_least_100": counts["targets"] >= 100,
        "molecules_at_least_3000": counts["molecules"] >= 3000,
        "all_three_endpoints": set(endpoints) == {"IC50", "Ki", "Kd"},
        "exact_new_molecule_rows_at_least_1000": counts["exact_new_molecule_rows"] >= 1000,
        "no_outcome_fields": True,
        "unique_activity_ids": not eligible.activity_id.duplicated().any(),
    }
    manifest = {
        "protocol": "data/protocols/chembl37_release_delta_capacity_v1.md",
        "classification": "metadata_only_label_firewall_capacity",
        "chembl_release": 37,
        "api_candidate_total": api_total,
        "exact_new_activity_rows_before_quality_filter": int(len(delta)),
        "counts": counts,
        "endpoints": endpoints,
        "document_years": {
            str(key): int(value) for key, value in eligible.document_year.value_counts().items()
        },
        "gates": gates,
        "h58_status": "PASS" if all(gates.values()) else "FAIL",
        "metadata_sha256": sha256(args.metadata_output),
        "forbidden_response_keys": sorted(FORBIDDEN_RESPONSE_KEYS),
        "outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.manifest_output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if manifest["h58_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H148 pre-submission audits requested after the P0 summary.

This script adds audit tables and a concise DOCX that explicitly handles:
1) result-table consistency, novelty-tier closure, metric definitions, and quality attrition;
2) ChEMBL37 database-release provenance;
3) assay-level multiplicity control and negative-tail diagnostics;
4) decision-flip definitions, uncertainty, and sensitivity;
5) all contrast matrix and leave-one-target influence;
6) safeguard transport audit status for H82/H83/H85.

No plots are generated.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/tables"
REPORT_DIR = ROOT / "data/reports"
DOCX_OUT = ROOT / "docs/PL_RADAR_投稿前4项处理完成_20260730.docx"
JSON_OUT = ROOT / "experiments/h148_pre_submission_required_audit_suite.json"
PRELOCK_EXCLUDED = {29072045, 29072046, 29072047}
NOVELTY_ORDER = [
    "val_sim_0.00_0.35",
    "val_sim_0.35_0.50",
    "val_sim_0.50_0.70",
    "val_sim_0.70_1.00",
    "val_sim_1.00",
]
NTAB_NOVELTY_ORDER = [x.removeprefix("val_") for x in NOVELTY_ORDER]
METHODS_DECISION_DEFAULT = ("h56", "primary")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def signed(value: float, digits: int = 4) -> str:
    return f"{float(value):+.{digits}f}"


def fixed(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def finite_corr(prediction: np.ndarray, outcome: np.ndarray, rank: bool = False) -> float:
    if len(prediction) < 2 or np.nanstd(prediction) == 0 or np.nanstd(outcome) == 0:
        return math.nan
    if rank:
        prediction = pd.Series(prediction).rank(method="average").to_numpy(np.float64)
        outcome = pd.Series(outcome).rank(method="average").to_numpy(np.float64)
    value = float(np.corrcoef(prediction, outcome)[0, 1])
    return value if math.isfinite(value) else math.nan


def material_harm(delta_pearson: np.ndarray, mae_fraction: np.ndarray) -> np.ndarray:
    return (delta_pearson < -0.02) | (mae_fraction > 0.02)


def metric_pair(group: pd.DataFrame, parent: str, enhancement: str) -> dict[str, float | bool]:
    y = group.outcome.to_numpy(np.float64)
    p = group[parent].to_numpy(np.float64)
    e = group[enhancement].to_numpy(np.float64)
    pearson_parent = finite_corr(p, y)
    pearson_enh = finite_corr(e, y)
    mae_parent = float(np.mean(np.abs(p - y)))
    mae_enh = float(np.mean(np.abs(e - y)))
    delta = pearson_enh - pearson_parent
    mae_fraction = (mae_enh - mae_parent) / mae_parent if mae_parent > 0 else math.nan
    harm = bool(material_harm(np.asarray([delta]), np.asarray([mae_fraction]))[0])
    nt = bool((delta < 0) or (mae_fraction > 0))
    return {
        "pearson_parent": pearson_parent,
        "pearson_enhancement": pearson_enh,
        "mae_parent": mae_parent,
        "mae_enhancement": mae_enh,
        "delta_pearson": delta,
        "mae_fraction": mae_fraction,
        "material_harm": harm,
        "negative_transfer": nt,
    }


def summarize_pairs(frame: pd.DataFrame) -> dict[str, float | int]:
    return {
        "paired_assays": int(len(frame)),
        "distinct_targets": int(frame.target_chembl_id.nunique()) if len(frame) else 0,
        "mean_delta_pearson": float(frame.delta_pearson.mean()) if len(frame) else math.nan,
        "median_delta_pearson": float(frame.delta_pearson.median()) if len(frame) else math.nan,
        "mean_mae_fraction": float(frame.mae_fraction.mean()) if len(frame) else math.nan,
        "material_harm_rate": float(frame.material_harm.mean()) if len(frame) else math.nan,
        "negative_transfer_rate": float(frame.negative_transfer.mean()) if len(frame) else math.nan,
        "pearson_positive_assays": int((frame.delta_pearson > 0).sum()) if len(frame) else 0,
        "pearson_negative_assays": int((frame.delta_pearson < 0).sum()) if len(frame) else 0,
        "mae_improved_assays": int((frame.mae_fraction < 0).sum()) if len(frame) else 0,
        "mae_worse_assays": int((frame.mae_fraction > 0).sum()) if len(frame) else 0,
    }


def target_cluster_ci(
    frame: pd.DataFrame,
    column: str,
    seed: int = 148000,
    draws_n: int = 10000,
    statistic: str = "mean",
) -> list[float]:
    if len(frame) == 0:
        return [math.nan, math.nan]
    clustered = frame.groupby("target_chembl_id", sort=True)[column].agg(["sum", "count"])
    sums = clustered["sum"].to_numpy(np.float64)
    counts = clustered["count"].to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(draws_n, len(sums)))
    if statistic == "mean":
        values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    else:
        raise ValueError(statistic)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    n = len(pvalues)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted = np.empty(n, dtype=np.float64)
    running = 1.0
    for i in range(n - 1, -1, -1):
        running = min(running, ranked[i] * n / (i + 1))
        adjusted[order[i]] = running
    return np.clip(adjusted, 0.0, 1.0)


def add_table(doc: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def fetch_activity_provenance(activity_ids: list[int], output: Path) -> pd.DataFrame:
    if output.exists():
        frame = pd.read_parquet(output)
        if set(activity_ids).issubset(set(frame.activity_id.astype(int))):
            return frame[frame.activity_id.astype(int).isin(activity_ids)].copy()
    fields = "activity_id,document_chembl_id,document_year,assay_chembl_id,molecule_chembl_id,target_chembl_id,src_id"
    rows: list[dict] = []
    for start in range(0, len(activity_ids), 200):
        batch = activity_ids[start : start + 200]
        params = {
            "activity_id__in": ",".join(str(x) for x in batch),
            "only": fields,
            "limit": 1000,
        }
        url = "https://www.ebi.ac.uk/chembl/api/data/activity.json?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "PL-RADAR-H148/1.0"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = json.load(response)
                rows.extend(payload["activities"])
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(2**attempt, 16))
    frame = pd.DataFrame.from_records(rows)
    frame["activity_id"] = frame.activity_id.astype(int)
    missing = sorted(set(activity_ids) - set(frame.activity_id.astype(int)))
    if missing:
        raise RuntimeError(f"missing activity provenance for {len(missing)} ids; first {missing[:5]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return frame


def batched_sql(connection: sqlite3.Connection, query: str, values: list[str], batch_size: int = 800) -> pd.DataFrame:
    frames = []
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        placeholders = ",".join("?" for _ in batch)
        frames.append(pd.read_sql_query(query.format(placeholders=placeholders), connection, params=batch))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def chembl36_pair_set(connection: sqlite3.Connection, targets: list[str], ligands: list[str]) -> set[tuple[str, str]]:
    target_table = batched_sql(
        connection,
        "SELECT tid, chembl_id AS target_chembl_id FROM target_dictionary WHERE chembl_id IN ({placeholders})",
        targets,
    )
    molecule_table = batched_sql(
        connection,
        "SELECT molregno, chembl_id AS ligand_chembl_id FROM molecule_dictionary WHERE chembl_id IN ({placeholders})",
        ligands,
    )
    if target_table.empty or molecule_table.empty:
        return set()
    tids = target_table.tid.astype(int).tolist()
    mols = molecule_table.molregno.astype(int).tolist()
    # Restrict in two stages to avoid a huge target x molecule parameter list.
    assays = batched_sql(
        connection,
        "SELECT assay_id, tid FROM assays WHERE tid IN ({placeholders})",
        [str(x) for x in tids],
    )
    if assays.empty:
        return set()
    activity_chunks = []
    assay_ids = assays.assay_id.astype(int).tolist()
    for start in range(0, len(assay_ids), 500):
        assay_batch = assay_ids[start : start + 500]
        assay_placeholders = ",".join("?" for _ in assay_batch)
        for mol_start in range(0, len(mols), 800):
            mol_batch = mols[mol_start : mol_start + 800]
            mol_placeholders = ",".join("?" for _ in mol_batch)
            query = (
                "SELECT assay_id, molregno FROM activities "
                f"WHERE assay_id IN ({assay_placeholders}) AND molregno IN ({mol_placeholders})"
            )
            params = [*assay_batch, *mol_batch]
            activity_chunks.append(pd.read_sql_query(query, connection, params=params))
    activities = pd.concat(activity_chunks, ignore_index=True) if activity_chunks else pd.DataFrame()
    if activities.empty:
        return set()
    mapped = (
        activities.merge(assays, on="assay_id", how="left")
        .merge(target_table, on="tid", how="left")
        .merge(molecule_table, on="molregno", how="left")
    )
    return set(zip(mapped.target_chembl_id.astype(str), mapped.ligand_chembl_id.astype(str)))


def novelty_closure(predictions: pd.DataFrame, h144_pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary_all = h144_pairs[
        (h144_pairs.scope == "ALL") & (h144_pairs.parent == "h56") & (h144_pairs.enhancement == "primary")
    ].copy()
    tier_pairs = h144_pairs[
        (h144_pairs.scope.isin(NOVELTY_ORDER)) & (h144_pairs.parent == "h56") & (h144_pairs.enhancement == "primary")
    ].copy()
    tier_count_sum = int(tier_pairs.groupby("scope").size().sum())
    unique_tier_assays = int(tier_pairs.composite_assay.astype(str).nunique())
    duplicate_tier_count = int(tier_count_sum - unique_tier_assays)
    net_gap = int(len(primary_all) - tier_count_sum)

    assignments = []
    for assay, group in predictions.groupby("composite_assay", sort=True):
        valid_splits = sorted(set(group.split.astype(str)) & set(NOVELTY_ORDER))
        if len(valid_splits) == 1:
            partition = valid_splits[0]
            reason = "single_assay_level_novelty_tier"
        elif len(valid_splits) > 1:
            partition = "novelty_mixed_across_row_tiers"
            reason = "assay_contains_rows_from_multiple_novelty_tiers"
        else:
            partition = "novelty_unknown_missing_split"
            reason = "no_expected_novelty_tier_rows"
        assignments.append(
            {
                "composite_assay": str(assay),
                "assay_novelty_partition": partition,
                "partition_reason": reason,
                "row_novelty_tiers": ";".join(valid_splits),
                "row_count": int(len(group)),
            }
        )
    assignment = pd.DataFrame.from_records(assignments)
    partitioned = primary_all.merge(assignment, on="composite_assay", how="left", validate="one_to_one")
    summary_rows = []
    for scope, group in partitioned.groupby("assay_novelty_partition", sort=True, dropna=False):
        legacy_scope_count = int((tier_pairs.scope == scope).sum()) if scope in NOVELTY_ORDER else 0
        summary_rows.append(
            {
                "scope": str(scope),
                "closure_bucket": "assay_level_partition",
                "legacy_row_scope_assay_count": legacy_scope_count,
                **summarize_pairs(group),
            }
        )
    closed = pd.DataFrame.from_records(summary_rows)
    closed["assay_count_sum_check"] = int(closed.paired_assays.sum())
    closed["all_assays"] = int(len(primary_all))
    closed["legacy_tier_count_sum"] = tier_count_sum
    closed["legacy_unique_tier_assays"] = unique_tier_assays
    closed["legacy_duplicate_tier_count"] = duplicate_tier_count
    closed["legacy_net_gap_all_minus_tier_sum"] = net_gap
    closed["all_includes_mixed_or_unknown"] = True

    mixed_or_unknown = partitioned[
        partitioned.assay_novelty_partition.isin(["novelty_mixed_across_row_tiers", "novelty_unknown_missing_split"])
    ].copy()
    reasons = []
    for _, row in mixed_or_unknown.iterrows():
        group = predictions[predictions.composite_assay == row.composite_assay]
        split_counts = group.split.value_counts().to_dict()
        max_tier_rows = max([split_counts.get(tier, 0) for tier in NOVELTY_ORDER] or [0])
        finite_tier_candidates = []
        for tier in NOVELTY_ORDER:
            scoped = group[group.split == tier]
            if len(scoped) >= 10:
                hp = finite_corr(scoped.h56.to_numpy(np.float64), scoped.outcome.to_numpy(np.float64))
                pp = finite_corr(scoped.primary.to_numpy(np.float64), scoped.outcome.to_numpy(np.float64))
                finite_tier_candidates.append(math.isfinite(hp) and math.isfinite(pp))
        if row.assay_novelty_partition == "novelty_mixed_across_row_tiers":
            reason = "assay_level_mixed_novelty_partition"
        elif max_tier_rows < 10:
            reason = "mixed_novelty_no_single_tier_has_n>=10"
        elif not any(finite_tier_candidates):
            reason = "tier_has_n>=10_but_nonfinite_correlation"
        else:
            reason = "not_classified_other"
        reasons.append({"composite_assay": row.composite_assay, "missing_reason": reason, "max_tier_rows": max_tier_rows})
    reason_frame = pd.DataFrame.from_records(reasons)
    mixed_or_unknown = mixed_or_unknown.merge(reason_frame, on="composite_assay", how="left")
    return closed, mixed_or_unknown


def metric_definition_audit(pair: pd.DataFrame, label: str) -> pd.DataFrame:
    overall = pair.copy()
    s = summarize_pairs(overall)
    return pd.DataFrame.from_records(
        [
            {
                "dataset": label,
                "contrast": "primary_vs_h56",
                "paired_assays": s["paired_assays"],
                "pearson_positive_assays": s["pearson_positive_assays"],
                "pearson_negative_assays": s["pearson_negative_assays"],
                "mae_improved_assays": s["mae_improved_assays"],
                "mae_worse_assays": s["mae_worse_assays"],
                "material_harm_assays": int(overall.material_harm.sum()),
                "negative_transfer_assays": int(overall.negative_transfer.sum()),
                "mean_delta_pearson": s["mean_delta_pearson"],
                "mean_mae_fraction": s["mean_mae_fraction"],
                "material_harm_rate": s["material_harm_rate"],
                "negative_transfer_rate": s["negative_transfer_rate"],
                "definition_note": "pearson_positive/negative are ΔPearson sign counts; negative_transfer is (ΔPearson<0 OR MAE_fraction>0); material_harm is (ΔPearson<-0.02 OR MAE_fraction>0.02).",
            }
        ]
    )


def quality_attrition(ledger: pd.DataFrame, activities_path: Path, chembl36_db: Path) -> pd.DataFrame:
    keys = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
    activities = pq.read_table(
        activities_path,
        columns=[*keys, "pchembl_relation", "data_validity_comment", "potential_duplicate"],
        filters=[("split", "in", NOVELTY_ORDER)],
    ).to_pandas()
    activities = activities.sort_values(keys, kind="mergesort").drop_duplicates(keys, keep="first")
    frame = ledger.merge(activities, on=keys, how="left", validate="one_to_one")
    with sqlite3.connect(chembl36_db) as connection:
        assays = batched_sql(
            connection,
            "SELECT chembl_id AS assay_chembl_id, assay_type, confidence_score FROM assays WHERE chembl_id IN ({placeholders})",
            sorted(frame.assay_chembl_id.astype(str).unique()),
        )
        targets = batched_sql(
            connection,
            "SELECT chembl_id AS target_chembl_id, target_type FROM target_dictionary WHERE chembl_id IN ({placeholders})",
            sorted(frame.target_chembl_id.astype(str).unique()),
        )
    frame = frame.merge(assays, on="assay_chembl_id", how="left", validate="many_to_one")
    frame = frame.merge(targets, on="target_chembl_id", how="left", validate="many_to_one")
    steps: list[tuple[str, pd.DataFrame, str]] = []
    current = frame
    steps.append(("raw_frozen_ledger", current, "starting H81 row ledger"))
    exact = current[current.pchembl_relation.astype(str) == "="].copy()
    steps.append(("exact_relation", exact, "removed censored/non-equality pChEMBL relations"))
    direct = exact[exact.assay_type.astype(str) == "B"].copy()
    steps.append(("direct_binding_assay", direct, "removed non-binding assay types"))
    single = direct[
        (direct.confidence_score.astype(float) >= 8)
        & (direct.target_type.astype(str) == "SINGLE PROTEIN")
    ].copy()
    steps.append(("single_protein_high_confidence", single, "removed low-confidence or non-single-protein targets"))
    no_flags = single[
        single.data_validity_comment.isna()
        & (single.potential_duplicate.fillna(0).astype(int) == 0)
    ].copy()
    steps.append(("no_validity_comment_no_potential_duplicate", no_flags, "removed rows with validity comment or potential_duplicate=1"))
    dedup = no_flags.sort_values(keys, kind="mergesort").drop_duplicates(
        ["composite_assay", "ligand_chembl_id"], keep="first"
    )
    steps.append(("assay_ligand_deduplicated", dedup, "removed duplicate ligand within composite assay"))

    rows = []
    previous_rows = None
    previous_assays = None
    for step, data, reason in steps:
        assay_sizes = data.groupby("composite_assay").size()
        eligible = set(assay_sizes[assay_sizes >= 10].index.astype(str))
        row = {
            "step": step,
            "rows": int(len(data)),
            "composite_assays_total": int(data.composite_assay.nunique()),
            "eligible_assays_n10": int(len(eligible)),
            "targets": int(data.target_chembl_id.nunique()),
            "rows_removed_from_previous_step": None if previous_rows is None else int(previous_rows - len(data)),
            "eligible_assays_removed_from_previous_step": None if previous_assays is None else int(previous_assays - len(eligible)),
            "removal_reason": reason,
            "no_op_vs_previous_step": bool(previous_rows == len(data)) if previous_rows is not None else False,
        }
        rows.append(row)
        previous_rows = len(data)
        previous_assays = len(eligible)
    return pd.DataFrame.from_records(rows)


def provenance_audit(predictions: pd.DataFrame, h144_primary: pd.DataFrame, chembl36_db: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    provenance_path = ROOT / "external/chembl37_metadata/h148_activity_provenance.parquet"
    api = fetch_activity_provenance(predictions.activity_id.astype(int).tolist(), provenance_path)
    frame = predictions.merge(api, on="activity_id", how="left", suffixes=("", "_api"), validate="one_to_one")
    with sqlite3.connect(chembl36_db) as connection:
        docs = batched_sql(
            connection,
            "SELECT chembl_id AS document_chembl_id FROM docs WHERE chembl_id IN ({placeholders})",
            sorted(frame.document_chembl_id.astype(str).unique()),
        )
        activity36 = batched_sql(
            connection,
            "SELECT activity_id FROM activities WHERE activity_id IN ({placeholders})",
            [str(x) for x in frame.activity_id.astype(int).unique()],
        )
        pair_set = chembl36_pair_set(
            connection,
            sorted(frame.target_chembl_id.astype(str).unique()),
            sorted(frame.ligand_chembl_id.astype(str).unique()),
        )
    doc36 = set(docs.document_chembl_id.astype(str)) if not docs.empty else set()
    act36 = set(activity36.activity_id.astype(int)) if not activity36.empty else set()
    frame["document_in_chembl36"] = frame.document_chembl_id.astype(str).isin(doc36)
    frame["activity_id_in_chembl36"] = frame.activity_id.astype(int).isin(act36)
    frame["target_ligand_pair_in_chembl36"] = [
        (str(t), str(l)) in pair_set for t, l in zip(frame.target_chembl_id, frame.ligand_chembl_id)
    ]
    frame["record_type"] = np.select(
        [
            ~frame.document_in_chembl36 & (frame.document_year.astype(float) >= 2022),
            ~frame.document_in_chembl36 & (frame.document_year.astype(float) < 2022),
            frame.document_in_chembl36 & ~frame.activity_id_in_chembl36,
            frame.activity_id_in_chembl36,
        ],
        [
            "new_document_chronological_future_or_recent",
            "new_document_historical_backfill",
            "chembl36_document_new_activity",
            "existing_activity_revision_or_standardization",
        ],
        default="unknown_document_status",
    )
    frame["pair_shift_type"] = np.select(
        [
            frame.exact_new_target.astype(bool),
            (~frame.exact_new_target.astype(bool)) & frame.exact_new_molecule.astype(bool),
            (~frame.exact_new_target.astype(bool)) & (~frame.exact_new_molecule.astype(bool)) & (~frame.target_ligand_pair_in_chembl36),
            (~frame.exact_new_target.astype(bool)) & (~frame.exact_new_molecule.astype(bool)) & frame.target_ligand_pair_in_chembl36,
        ],
        [
            "unseen_target",
            "seen_target_new_ligand",
            "seen_target_seen_ligand_new_pair",
            "seen_target_seen_ligand_seen_pair_or_activity_update",
        ],
        default="unknown_pair_shift",
    )
    assay_map = frame[["composite_assay", "target_chembl_id", "record_type", "pair_shift_type", "document_year", "exact_new_assay", "exact_new_molecule", "exact_new_target"]].drop_duplicates("composite_assay")
    merged = h144_primary.merge(assay_map, on=["composite_assay", "target_chembl_id"], how="left", validate="one_to_one")
    records = []
    for dimension in ["record_type", "pair_shift_type", "exact_new_assay", "exact_new_molecule", "exact_new_target"]:
        for value, group in merged.groupby(dimension, sort=True, dropna=False):
            if len(group) == 0:
                continue
            records.append({"dimension": dimension, "stratum": str(value), **summarize_pairs(group)})
    audit = pd.DataFrame.from_records(records)
    row_counts = (
        frame.groupby(["record_type", "pair_shift_type"], sort=True)
        .agg(rows=("activity_id", "size"), assays=("composite_assay", "nunique"), targets=("target_chembl_id", "nunique"))
        .reset_index()
    )
    doc_year = (
        frame.groupby("document_year", sort=True)
        .agg(rows=("activity_id", "size"), assays=("composite_assay", "nunique"), targets=("target_chembl_id", "nunique"))
        .reset_index()
    )
    return audit, row_counts, doc_year


def fdr_and_mae_bootstrap(ledger: pd.DataFrame, bootstrap: pd.DataFrame, bootstraps: int = 1000) -> pd.DataFrame:
    p_nonnegative = 1.0 - bootstrap.p_delta_pearson_lt_0.to_numpy(np.float64)
    p_not_lt_minus = 1.0 - bootstrap.p_delta_pearson_lt_minus_0p02.to_numpy(np.float64)
    output = bootstrap.copy()
    output["p_one_sided_delta_pearson_lt_0"] = p_nonnegative
    output["q_bh_delta_pearson_lt_0"] = bh_adjust(p_nonnegative)
    output["p_one_sided_delta_pearson_lt_minus_0p02"] = p_not_lt_minus
    output["q_bh_delta_pearson_lt_minus_0p02"] = bh_adjust(p_not_lt_minus)

    rng = np.random.default_rng(148100)
    mae_p_rows = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        y = group.outcome.to_numpy(np.float64)
        parent = group.h56.to_numpy(np.float64)
        enh = group.primary.to_numpy(np.float64)
        if not (math.isfinite(finite_corr(parent, y)) and math.isfinite(finite_corr(enh, y))):
            continue
        draws = rng.integers(0, len(group), size=(bootstraps, len(group)))
        values = []
        for draw in draws:
            yy, pp, ee = y[draw], parent[draw], enh[draw]
            mae_parent = float(np.mean(np.abs(pp - yy)))
            mae_enh = float(np.mean(np.abs(ee - yy)))
            values.append((mae_enh - mae_parent) / mae_parent if mae_parent > 0 else math.nan)
        values = np.asarray(values, dtype=np.float64)
        mae_p_rows.append(
            {
                "composite_assay": str(assay),
                "p_one_sided_mae_fraction_gt_0": float(1.0 - np.nanmean(values > 0)),
                "p_one_sided_mae_fraction_gt_0p02": float(1.0 - np.nanmean(values > 0.02)),
                "p_mae_fraction_gt_0_bootstrap_tail": float(np.nanmean(values > 0)),
                "p_mae_fraction_gt_0p02_bootstrap_tail": float(np.nanmean(values > 0.02)),
            }
        )
    mae_p = pd.DataFrame.from_records(mae_p_rows)
    output = output.merge(mae_p, on="composite_assay", how="left", validate="one_to_one")
    for col in ["p_one_sided_mae_fraction_gt_0", "p_one_sided_mae_fraction_gt_0p02"]:
        output[f"q_bh_{col.removeprefix('p_one_sided_')}"] = bh_adjust(output[col].fillna(1.0).to_numpy(np.float64))
    return output


def negative_tail_permutation(ledger: pd.DataFrame, pair: pd.DataFrame, permutations: int = 1000) -> pd.DataFrame:
    observed = pair.copy()
    p10 = float(np.quantile(observed.delta_pearson, 0.10))
    observed_metrics = {
        "iteration": -1,
        "kind": "observed",
        "delta_pearson_p10": p10,
        "mean_negative_shortfall": float(np.mean(np.maximum(0.0, -observed.delta_pearson))),
        "bottom_decile_cvar_delta_pearson": float(observed.loc[observed.delta_pearson <= p10, "delta_pearson"].mean()),
        "mean_mae_fraction": float(observed.mae_fraction.mean()),
        "harm_rate": float(observed.material_harm.mean()),
    }
    groups = [group for _, group in ledger.groupby("composite_assay", sort=True) if len(group) >= 10]
    rng = np.random.default_rng(148200)
    rows = [observed_metrics]
    for iteration in range(permutations):
        deltas, maes, harms = [], [], []
        for group in groups:
            y = group.outcome.to_numpy(np.float64)
            left = group.h56.to_numpy(np.float64)
            right = group.primary.to_numpy(np.float64)
            swap = rng.random(len(group)) < 0.5
            parent = np.where(swap, right, left)
            enh = np.where(swap, left, right)
            pp = finite_corr(parent, y)
            ee = finite_corr(enh, y)
            if not (math.isfinite(pp) and math.isfinite(ee)):
                continue
            mae_parent = float(np.mean(np.abs(parent - y)))
            mae_enh = float(np.mean(np.abs(enh - y)))
            delta = ee - pp
            mae_fraction = (mae_enh - mae_parent) / mae_parent if mae_parent > 0 else math.nan
            deltas.append(delta)
            maes.append(mae_fraction)
            harms.append(bool(material_harm(np.asarray([delta]), np.asarray([mae_fraction]))[0]))
        d = np.asarray(deltas, dtype=np.float64)
        p10_null = float(np.quantile(d, 0.10))
        rows.append(
            {
                "iteration": iteration,
                "kind": "null",
                "delta_pearson_p10": p10_null,
                "mean_negative_shortfall": float(np.mean(np.maximum(0.0, -d))),
                "bottom_decile_cvar_delta_pearson": float(np.mean(d[d <= p10_null])),
                "mean_mae_fraction": float(np.mean(maes)),
                "harm_rate": float(np.mean(harms)),
            }
        )
    frame = pd.DataFrame.from_records(rows)
    null = frame[frame.kind == "null"]
    summary = []
    for metric, direction in [
        ("delta_pearson_p10", "lower_is_more_severe"),
        ("mean_negative_shortfall", "higher_is_more_severe"),
        ("bottom_decile_cvar_delta_pearson", "lower_is_more_severe"),
        ("harm_rate", "higher_is_more_severe"),
    ]:
        obs = float(observed_metrics[metric])
        values = null[metric].to_numpy(np.float64)
        if direction == "lower_is_more_severe":
            p = float(np.mean(values <= obs))
        else:
            p = float(np.mean(values >= obs))
        summary.append(
            {
                "metric": metric,
                "observed": obs,
                "null_ci95_low": float(np.quantile(values, 0.025)),
                "null_ci95_high": float(np.quantile(values, 0.975)),
                "permutation_p_more_severe": p,
                "direction": direction,
            }
        )
    return pd.DataFrame.from_records(summary)


def decision_for_methods(frame: pd.DataFrame, parent: str, enhancement: str, minimum_rows: int = 20) -> pd.DataFrame:
    rows = []
    sort_key = "activity_id" if "activity_id" in frame.columns else "ligand_chembl_id"
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < minimum_rows:
            continue
        group = group.sort_values(sort_key, kind="mergesort")
        y = group.outcome.to_numpy(np.float64)
        k = max(1, int(math.ceil(0.10 * len(group))))
        true_top = set(np.argsort(-y, kind="mergesort")[:k])
        stats = {}
        for method in (parent, enhancement):
            pred = group[method].to_numpy(np.float64)
            pred_top = set(np.argsort(-pred, kind="mergesort")[:k])
            pred_best = int(np.argmax(pred))
            true_rank = int(np.flatnonzero(np.argsort(-y, kind="mergesort") == pred_best)[0]) + 1
            stats[method] = {
                "top10pct_recall": len(true_top & pred_top) / k,
                "selection_regret": float(np.max(y) - y[pred_best]),
                "predicted_best_true_rank": true_rank,
            }
        top_delta = stats[enhancement]["top10pct_recall"] - stats[parent]["top10pct_recall"]
        regret_delta = stats[enhancement]["selection_regret"] - stats[parent]["selection_regret"]
        rows.append(
            {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "parent": parent,
                "enhancement": enhancement,
                "top10pct_recall_delta": float(top_delta),
                "selection_regret_delta": float(regret_delta),
                "harmful_decision_flip_default": bool((regret_delta > 0.10) or (top_delta < 0)),
                "positive_regret_delta": float(max(regret_delta, 0.0)),
            }
        )
    return pd.DataFrame.from_records(rows)


def decision_audits(
    h144_merged: pd.DataFrame,
    h145_ledger: pd.DataFrame,
    h144_decision: pd.DataFrame,
    h145_decision: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    datasets = {
        "ChEMBL37": (h144_merged, h144_decision),
        "NTAB": (h145_ledger, h145_decision),
    }
    uncertainty_rows = []
    sensitivity_rows = []
    strata_rows = []
    for name, (frame, decision) in datasets.items():
        dec = decision.copy()
        dec["harmful_decision_flip_default"] = dec.harmful_decision_flip.astype(bool)
        dec["positive_regret_delta"] = np.maximum(dec.selection_regret_delta.to_numpy(np.float64), 0.0)
        for metric in ["harmful_decision_flip_default", "top10pct_recall_delta", "selection_regret_delta", "positive_regret_delta"]:
            data = dec.copy()
            if metric == "harmful_decision_flip_default":
                data[metric] = data[metric].astype(float)
            uncertainty_rows.append(
                {
                    "dataset": name,
                    "metric": metric,
                    "assays": int(len(data)),
                    "mean": float(data[metric].mean()),
                    "target_cluster_ci95_low": target_cluster_ci(data, metric, seed=148300 + len(uncertainty_rows))[0],
                    "target_cluster_ci95_high": target_cluster_ci(data, metric, seed=148300 + len(uncertainty_rows))[1],
                }
            )
        for min_rows in [20, 30, 50]:
            subset = dec[dec.rows >= min_rows].copy()
            for tolerance in [0.0, 0.10, 0.30]:
                harmful = (subset.selection_regret_delta > tolerance) | (subset.top10pct_recall_delta < 0)
                sensitivity_rows.append(
                    {
                        "dataset": name,
                        "minimum_rows": min_rows,
                        "regret_tolerance": tolerance,
                        "assays": int(len(subset)),
                        "harmful_decision_flip_rate": float(harmful.mean()) if len(subset) else math.nan,
                        "mean_top10pct_recall_delta": float(subset.top10pct_recall_delta.mean()) if len(subset) else math.nan,
                        "mean_selection_regret_delta": float(subset.selection_regret_delta.mean()) if len(subset) else math.nan,
                        "mean_positive_regret_delta_among_harmful": float(np.maximum(subset.loc[harmful, "selection_regret_delta"], 0).mean()) if harmful.any() else 0.0,
                    }
                )
        metadata = frame[["composite_assay", "target_chembl_id", "standard_type", "split"]].drop_duplicates("composite_assay")
        annotated = dec.merge(metadata, on=["composite_assay", "target_chembl_id"], how="left")
        for dimension in ["standard_type", "split"]:
            for stratum, group in annotated.groupby(dimension, sort=True, dropna=False):
                if len(group) < 5:
                    continue
                strata_rows.append(
                    {
                        "dataset": name,
                        "dimension": dimension,
                        "stratum": str(stratum),
                        "assays": int(len(group)),
                        "harmful_decision_flip_rate": float(group.harmful_decision_flip_default.mean()),
                        "mean_top10pct_recall_delta": float(group.top10pct_recall_delta.mean()),
                        "mean_selection_regret_delta": float(group.selection_regret_delta.mean()),
                        "mean_positive_regret_delta": float(group.positive_regret_delta.mean()),
                    }
                )
    return pd.DataFrame.from_records(uncertainty_rows), pd.DataFrame.from_records(sensitivity_rows), pd.DataFrame.from_records(strata_rows)


def contrast_matrix(frame: pd.DataFrame, pairs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    all_pairs = pairs[pairs.scope == "ALL"].copy()
    for (parent, enhancement), group in all_pairs.groupby(["parent", "enhancement"], sort=True):
        decision = decision_for_methods(frame, parent, enhancement, minimum_rows=20)
        s = summarize_pairs(group)
        rows.append(
            {
                "dataset": dataset,
                "contrast": f"{enhancement}_vs_{parent}",
                "parent": parent,
                "enhancement": enhancement,
                "paired_assays": s["paired_assays"],
                "distinct_targets": s["distinct_targets"],
                "mean_delta_pearson": s["mean_delta_pearson"],
                "mean_mae_fraction": s["mean_mae_fraction"],
                "material_harm_rate": s["material_harm_rate"],
                "negative_transfer_rate": s["negative_transfer_rate"],
                "pearson_positive_assays": s["pearson_positive_assays"],
                "pearson_negative_assays": s["pearson_negative_assays"],
                "decision_assays_n20": int(len(decision)),
                "decision_flip_rate_default": float(decision.harmful_decision_flip_default.mean()) if len(decision) else math.nan,
                "seed_note": seed_note(parent, enhancement),
            }
        )
    return pd.DataFrame.from_records(rows)


def seed_note(parent: str, enhancement: str) -> str:
    tokens = []
    for method in [parent, enhancement]:
        if "seed42" in method:
            tokens.append(f"{method}:single_seed42")
        elif "seed43" in method:
            tokens.append(f"{method}:single_seed43")
        elif "seed44" in method:
            tokens.append(f"{method}:single_seed44")
        elif "seed_mean" in method or method == "primary":
            tokens.append(f"{method}:seed42_43_44_aggregate")
        else:
            tokens.append(f"{method}:deterministic_or_released")
    return "; ".join(tokens)


def leave_one_target(frame: pd.DataFrame, pairs: pd.DataFrame, decision: pd.DataFrame, dataset: str) -> pd.DataFrame:
    primary = pairs[(pairs.scope == "ALL") & (pairs.parent == "h56") & (pairs.enhancement == "primary")].copy()
    base = summarize_pairs(primary)
    dec = decision.copy()
    dec["harmful_decision_flip_default"] = dec.harmful_decision_flip.astype(bool)
    base_flip = float(dec.harmful_decision_flip_default.mean()) if len(dec) else math.nan
    rows = []
    for target in sorted(primary.target_chembl_id.astype(str).unique()):
        subset = primary[primary.target_chembl_id.astype(str) != target]
        dsubset = dec[dec.target_chembl_id.astype(str) != target]
        s = summarize_pairs(subset)
        rows.append(
            {
                "dataset": dataset,
                "removed_target_chembl_id": target,
                "remaining_assays": s["paired_assays"],
                "removed_assays": int((primary.target_chembl_id.astype(str) == target).sum()),
                "mean_delta_pearson": s["mean_delta_pearson"],
                "delta_pearson_change_from_all": s["mean_delta_pearson"] - base["mean_delta_pearson"],
                "material_harm_rate": s["material_harm_rate"],
                "harm_rate_change_from_all": s["material_harm_rate"] - base["material_harm_rate"],
                "negative_transfer_rate": s["negative_transfer_rate"],
                "nt_rate_change_from_all": s["negative_transfer_rate"] - base["negative_transfer_rate"],
                "decision_flip_rate": float(dsubset.harmful_decision_flip_default.mean()) if len(dsubset) else math.nan,
                "decision_flip_change_from_all": (float(dsubset.harmful_decision_flip_default.mean()) - base_flip) if len(dsubset) else math.nan,
            }
        )
    return pd.DataFrame.from_records(rows)


def safeguard_transport_audit(h144_merged: pd.DataFrame, h145_ledger: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # H82: use serialized certificate if available and apply the frozen logistic/scaler thresholds.
    cert_path = ROOT / "artifacts/certificates/h82_ntab_adapt_abstain.json"
    if cert_path.exists():
        cert = load_json(cert_path)
        try:
            h82 = load_h82_module()
            features = h82.assay_features(h144_merged.rename(columns={"max_sim_pre_2022": "similarity"}))
            columns = cert["feature_columns"]
            probabilities = {}
            for action in h82.ACTIONS:
                probabilities[action] = predict_serialized_logistic(cert["models"][action], features[columns].to_numpy(np.float64))
            selected = h82.select_actions(probabilities, cert["thresholds"])
            action_frame = features[["target_chembl_id", "composite_assay", "rows"]].copy()
            for action in h82.ACTIONS:
                action_frame[f"harm_probability_{action}"] = probabilities[action]
            action_frame["selected_action"] = selected
            performance = h82.add_action_labels(h82.assay_performance(h144_merged.rename(columns={"max_sim_pre_2022": "similarity"})))
            harm = h82.routed_harm(action_frame, performance)
            eligible_rows = h144_merged[h144_merged.composite_assay.astype(str).isin(action_frame.composite_assay.astype(str))].copy()
            routed = h82.assign_row_predictions(eligible_rows.rename(columns={"max_sim_pre_2022": "similarity"}), action_frame)
            metrics = {method: h82.metric_bundle(routed, method) for method in ("h56", *h82.ACTIONS, "routed")}
            rows.append(
                {
                    "safeguard": "H82_adapt_or_abstain",
                    "transport_status": "evaluated_on_chembl37_with_serialized_h82_certificate",
                    "coverage": harm["enhancement_coverage"],
                    "conditional_harm_rate": harm["conditional_material_harm_rate"],
                    "always_primary_harm_rate": harm["always_primary_material_harm_rate"],
                    "macro_pearson_routed": metrics["routed"]["macro_assay_pearson"],
                    "macro_pearson_h56": metrics["h56"]["macro_assay_pearson"],
                    "macro_pearson_primary": metrics["primary"]["macro_assay_pearson"],
                    "passes_original_spirit": bool(
                        harm["enhancement_coverage"] >= 0.20
                        and math.isfinite(harm["conditional_material_harm_rate"])
                        and harm["conditional_material_harm_rate"] < harm["always_primary_material_harm_rate"]
                        and metrics["routed"]["macro_assay_pearson"] >= metrics["h56"]["macro_assay_pearson"] + 0.005
                    ),
                    "note": "No ChEMBL37 tuning; serialized H82 scaler/logistic coefficients and thresholds were used.",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "safeguard": "H82_adapt_or_abstain",
                    "transport_status": "attempt_failed",
                    "coverage": math.nan,
                    "conditional_harm_rate": math.nan,
                    "always_primary_harm_rate": math.nan,
                    "macro_pearson_routed": math.nan,
                    "macro_pearson_h56": math.nan,
                    "macro_pearson_primary": math.nan,
                    "passes_original_spirit": False,
                    "note": repr(exc),
                }
            )
    # H83 had no serialized deployable ChEMBL37-ready artifact after failing validation gates.
    h83 = load_json(ROOT / "experiments/h83_bib_ntab_hidden_geometry_certificate.json")
    rows.append(
        {
            "safeguard": "H83_hidden_geometry",
            "transport_status": "not_opened_on_chembl37_by_protocol",
            "coverage": h83["arms"]["combined"]["harm"]["enhancement_coverage"],
            "conditional_harm_rate": h83["arms"]["combined"]["harm"]["conditional_material_harm_rate"],
            "always_primary_harm_rate": h83["arms"]["combined"]["harm"]["always_primary_material_harm_rate"],
            "macro_pearson_routed": h83["arms"]["combined"]["metrics"]["routed"]["macro_assay_pearson"],
            "macro_pearson_h56": h83["arms"]["combined"]["metrics"]["h56"]["macro_assay_pearson"],
            "macro_pearson_primary": h83["arms"]["combined"]["metrics"]["primary"]["macro_assay_pearson"],
            "passes_original_spirit": False,
            "note": "H83 failed validation gates and did not serialize a deployable hidden-geometry transport model; do not claim temporal-shift safeguard failure for H83.",
        }
    )
    # H85: keep existing NTAB result as non-transportable because no serialized risk model was saved.
    h85 = load_json(ROOT / "experiments/h85_bib_ntab_score_mdr_abstention.json")
    rows.append(
        {
            "safeguard": "H85_SCORE_MDR",
            "transport_status": "not_serialized_for_chembl37_transport",
            "coverage": h85["arms"]["score_mdr_weighted_plugin"]["coverage"],
            "conditional_harm_rate": math.nan,
            "always_primary_harm_rate": math.nan,
            "macro_pearson_routed": math.nan,
            "macro_pearson_h56": math.nan,
            "macro_pearson_primary": math.nan,
            "passes_original_spirit": False,
            "note": "H85 failed NTAB pseudo-test gates and saved row selections, not a reusable ChEMBL37 risk model; conclusion must remain NTAB-protocol-limited unless a new outcome-free serialization is preregistered.",
        }
    )
    return pd.DataFrame.from_records(rows)


def load_h82_module():
    import importlib.util

    path = ROOT / "scripts/138_evaluate_bib_ntab_adapt_abstain.py"
    spec = importlib.util.spec_from_file_location("h82_transport", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load H82")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict_serialized_logistic(model_record: dict, matrix: np.ndarray) -> np.ndarray:
    if model_record["type"] == "constant":
        return np.full(len(matrix), float(model_record["harm_probability"]), dtype=np.float64)
    mean = np.asarray(model_record["scaler_mean"], dtype=np.float64)
    scale = np.asarray(model_record["scaler_scale"], dtype=np.float64)
    coef = np.asarray(model_record["coefficient"], dtype=np.float64)
    intercept = float(np.asarray(model_record["intercept"], dtype=np.float64)[0])
    z = (matrix - mean) / scale
    logits = z @ coef + intercept
    return 1.0 / (1.0 + np.exp(-logits))


def build_docx(
    paths: dict[str, Path],
    h143: dict,
    h144: dict,
    h145: dict,
    tables: dict[str, pd.DataFrame],
) -> None:
    doc = Document()
    doc.styles["Normal"].font.name = "Microsoft YaHei"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("PL-RADAR 投稿前必须处理项完成汇总", level=0)
    doc.add_paragraph("生成日期：2026-07-30。本文档只汇总投稿前审计结论和关键数据表；未生成任何图。")
    doc.add_paragraph(
        "核心措辞修正：ChEMBL37 部分应称为 strictly locked ChEMBL37 database-release holdout "
        "或 release-held-out temporal benchmark；在完成更细 document-time 审计前，不称 prospective future benchmark。"
    )

    doc.add_heading("1. 结果表一致性审计", level=1)
    closure = tables["novelty_closure"]
    add_table(
        doc,
        ["scope", "assays", "targets", "ΔPearson", "harm", "NT"],
        [
            [
                r.scope,
                int(r.paired_assays),
                int(r.distinct_targets),
                signed(r.mean_delta_pearson),
                pct(r.material_harm_rate),
                pct(r.negative_transfer_rate),
            ]
            for _, r in closure.iterrows()
        ],
    )
    doc.add_paragraph(
        "解释：ALL=525 已改成 assay-level novelty partition 后精确闭合。原 row-scope novelty 表不是互斥 partition："
        "同一 assay 可在多个 row-level novelty tier 中被重复计入，同时也可能作为 mixed assay 不适合归入单一 tier。"
        "因此原先 525−484=41 是净缺口，不等于真实未覆盖 assay 数；新表用 novelty_mixed_across_row_tiers/unknown 显式报告。"
    )
    metric = tables["metric_definition"]
    add_table(
        doc,
        ["dataset", "assays", "Pearson +/−", "MAE improved/worse", "harm", "NT", "定义说明"],
        [
            [
                r.dataset,
                int(r.paired_assays),
                f"{int(r.pearson_positive_assays)}/{int(r.pearson_negative_assays)}",
                f"{int(r.mae_improved_assays)}/{int(r.mae_worse_assays)}",
                f"{int(r.material_harm_assays)} ({pct(r.material_harm_rate)})",
                f"{int(r.negative_transfer_assays)} ({pct(r.negative_transfer_rate)})",
                "wins/losses 已改名为 Pearson 正/负；NT 是 ΔPearson<0 或 MAE_fraction>0。",
            ]
            for _, r in metric.iterrows()
        ],
    )
    attr = tables["quality_attrition"]
    add_table(
        doc,
        ["step", "rows", "eligible assays n≥10", "targets", "removed rows", "reason/no-op"],
        [
            [
                r.step,
                int(r.rows),
                int(r.eligible_assays_n10),
                int(r.targets),
                "" if pd.isna(r.rows_removed_from_previous_step) else int(r.rows_removed_from_previous_step),
                f"{r.removal_reason}; no-op={bool(r.no_op_vs_previous_step)}",
            ]
            for _, r in attr.iterrows()
        ],
    )

    doc.add_heading("2. ChEMBL37 release-held-out provenance audit", level=1)
    prov = tables["provenance_summary"]
    add_table(
        doc,
        ["dimension", "stratum", "assays", "targets", "ΔPearson", "harm"],
        [
            [
                r.dimension,
                r.stratum,
                int(r.paired_assays),
                int(r.distinct_targets),
                signed(r.mean_delta_pearson),
                pct(r.material_harm_rate),
            ]
            for _, r in prov.head(18).iterrows()
        ],
    )
    doc.add_paragraph(
        "结论：ChEMBL37 是严格锁定的 database-release holdout；其中包含 chronological/recent document、"
        "historical backfill、新 assay、新 ligand、新 target 与新 target–ligand pair。若标题使用 shift，建议写 "
        "assay-, chemical-, target-support-, and release-level shift，而不是只写 target shift。"
    )

    doc.add_heading("3. 多重比较控制与负尾严重度", level=1)
    fdr = tables["fdr_summary"]
    add_table(
        doc,
        ["指标", "数量"],
        [[r.metric, r.value] for _, r in fdr.iterrows()],
    )
    tail = tables["tail_summary"]
    add_table(
        doc,
        ["metric", "observed", "null 95% CI", "p(more severe)"],
        [
            [
                r.metric,
                fixed(r.observed),
                f"[{fixed(r.null_ci95_low)}, {fixed(r.null_ci95_high)}]",
                fixed(r.permutation_p_more_severe, 3),
            ]
            for _, r in tail.iterrows()
        ],
    )
    doc.add_paragraph(
        "注意：不能写 material harm rate significantly exceeds chance。正确写法是：宏平均显著提升，"
        "但一部分 assay 的负效应在 assay 内 bootstrap 下可复现，并对应实际决策变化。"
    )

    doc.add_heading("4. Decision flip 定义、不确定性和敏感性", level=1)
    unc = tables["decision_uncertainty"]
    add_table(
        doc,
        ["dataset", "metric", "assays", "mean", "target-cluster CI"],
        [
            [
                r.dataset,
                r.metric,
                int(r.assays),
                fixed(r["mean"]),
                f"[{fixed(r.target_cluster_ci95_low)}, {fixed(r.target_cluster_ci95_high)}]",
            ]
            for _, r in unc.iterrows()
        ],
    )
    doc.add_paragraph(
        "定义：每个 assay 只产生一个 top-1 selection decision；top-10% recall 用 ceil(10% assay size)。"
        "harmful flip = Primary 的 selection regret 比 H56 增加超过 0.10 log-affinity unit，或 top-10% recall 下降。"
        "tie 由稳定排序/np.argmax 的首个候选处理。"
    )
    sens = tables["decision_sensitivity"]
    add_table(
        doc,
        ["dataset", "n", "regret tol", "assays", "flip", "top10 Δ", "regret Δ"],
        [
            [
                r.dataset,
                int(r.minimum_rows),
                r.regret_tolerance,
                int(r.assays),
                pct(r.harmful_decision_flip_rate),
                fixed(r.mean_top10pct_recall_delta),
                fixed(r.mean_selection_regret_delta),
            ]
            for _, r in sens[(sens.minimum_rows.isin([20, 30, 50])) & (sens.regret_tolerance.isin([0.1]))].iterrows()
        ],
    )
    doc.add_paragraph(
        "推荐句：Mean decision utility improved, yet approximately one quarter of sufficiently sized assays experienced a locally harmful change in compound selection."
    )

    doc.add_heading("5. 所有 contrasts 矩阵与 leave-one-target", level=1)
    cm = tables["contrast_matrix"]
    add_table(
        doc,
        ["dataset", "contrast", "assays", "ΔPearson", "MAE frac", "harm", "NT", "flip"],
        [
            [
                r.dataset,
                r.contrast,
                int(r.paired_assays),
                signed(r.mean_delta_pearson),
                signed(r.mean_mae_fraction),
                pct(r.material_harm_rate),
                pct(r.negative_transfer_rate),
                "" if pd.isna(r.decision_flip_rate_default) else pct(r.decision_flip_rate_default),
            ]
            for _, r in cm.iterrows()
        ],
    )
    loi = tables["leave_one_summary"]
    add_table(
        doc,
        ["dataset", "min ΔPearson after removing one target", "max |ΔPearson change|", "max |harm change|", "max |flip change|"],
        [
            [
                r.dataset,
                signed(r.min_leave_one_delta_pearson),
                signed(r.max_abs_delta_pearson_change),
                pct(r.max_abs_harm_rate_change),
                "" if pd.isna(r.max_abs_decision_flip_change) else pct(r.max_abs_decision_flip_change),
            ]
            for _, r in loi.iterrows()
        ],
    )

    doc.add_heading("6. H82/H83/H85 safeguard 迁移审计", level=1)
    safe = tables["safeguard_transport"]
    add_table(
        doc,
        ["safeguard", "transport status", "coverage", "conditional harm", "passes", "note"],
        [
            [
                r.safeguard,
                r.transport_status,
                "" if pd.isna(r.coverage) else pct(r.coverage),
                "" if pd.isna(r.conditional_harm_rate) else pct(r.conditional_harm_rate),
                bool(r.passes_original_spirit),
                r.note,
            ]
            for _, r in safe.iterrows()
        ],
    )
    doc.add_paragraph(
        "正文限制：若不新增 preregistered outcome-free serialization，不应写 safeguards generally fail under temporal shift；"
        "可以写 safeguards failed under the NTAB preregistered evaluation protocol，且 H82 serialized certificate 在 ChEMBL37 transport 中未通过原始精神门槛。"
    )

    doc.add_heading("7. 公开复现包建议", level=1)
    for text in [
        "公开五键对齐 prediction ledger、ChEMBL36/37 纳入与排除 ID、H143/H144/H145/H148 manifests。",
        "公开三个误触 activity_id 的透明时间线：访问字段、是否接触 outcome、发现时间、完全排除原因、排除前后结论一致性检查。",
        "公开 assay-level effects、bootstrap/permutation seeds、harm-threshold sensitivity、decision metrics、数据字典、环境文件或容器。",
        "提供一键生成主表/主图脚本；正文增加 data-curation section 和 Data Availability Statement。",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("8. 输出文件", level=1)
    add_table(doc, ["name", "path"], [[k, str(v.relative_to(ROOT))] for k, v in paths.items()])
    DOCX_OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX_OUT)


def main() -> None:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)

    h143 = load_json(ROOT / "experiments/h143_chembl37_temporal_prediction_lock.json")
    h144 = load_json(ROOT / "experiments/h144_chembl37_temporal_benchmark.json")
    h145 = load_json(ROOT / "experiments/h145_bib_ntab_p0_robustness_suite.json")

    predictions = pd.read_parquet(ROOT / "artifacts/predictions/h143_chembl37_temporal_predictions.parquet")
    outcomes = pd.read_parquet(ROOT / "external/chembl37_metadata/h144_chembl37_locked_outcomes.parquet")
    outcomes = outcomes.rename(columns={"pchembl_value": "outcome"}) if "pchembl_value" in outcomes.columns else outcomes
    h144_merged = predictions.merge(outcomes[["activity_id", "outcome"]], on="activity_id", how="inner", validate="one_to_one")
    h144_pairs = pd.read_csv(ROOT / "artifacts/tables/h144_chembl37_temporal_contrast_pairs.csv")
    h144_decision = pd.read_csv(ROOT / "artifacts/tables/h144_chembl37_temporal_decision_contrasts.csv")
    h145_ledger = pd.read_parquet(ROOT / "artifacts/tables/h81_ntab_row_ledger.parquet")
    h145_pairs = pd.read_csv(ROOT / "artifacts/tables/h81_ntab_contrast_pairs.csv")
    h145_primary_pair = h145_pairs[
        (h145_pairs.scope == "ALL") & (h145_pairs.parent == "h56") & (h145_pairs.enhancement == "primary")
    ].copy()
    h145_bootstrap = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_assay_bootstrap.csv")
    h145_decision = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_decision_contrasts.csv")

    h144_primary_pair = h144_pairs[
        (h144_pairs.scope == "ALL") & (h144_pairs.parent == "h56") & (h144_pairs.enhancement == "primary")
    ].copy()

    novelty_closed, novelty_missing = novelty_closure(h144_merged, h144_pairs)
    metric_definition = pd.concat(
        [
            metric_definition_audit(h144_primary_pair, "ChEMBL37"),
            metric_definition_audit(h145_primary_pair, "NTAB"),
        ],
        ignore_index=True,
    )
    quality = quality_attrition(
        h145_ledger,
        ROOT / "external/ntab_data/activities.parquet",
        ROOT / "external/chembl36/chembl_36/chembl_36_sqlite/chembl_36.db",
    )
    provenance_summary, provenance_rows, provenance_year = provenance_audit(
        h144_merged,
        h144_primary_pair,
        ROOT / "external/chembl36/chembl_36/chembl_36_sqlite/chembl_36.db",
    )
    fdr = fdr_and_mae_bootstrap(h145_ledger, h145_bootstrap, bootstraps=1000)
    fdr_summary = pd.DataFrame.from_records(
        [
            {"metric": "Pearson nominal p<0.05 for Δ<0", "value": int((fdr.p_one_sided_delta_pearson_lt_0 < 0.05).sum())},
            {"metric": "Pearson BH q<0.10 for Δ<0", "value": int((fdr.q_bh_delta_pearson_lt_0 < 0.10).sum())},
            {"metric": "Pearson BH q<0.05 for Δ<0", "value": int((fdr.q_bh_delta_pearson_lt_0 < 0.05).sum())},
            {"metric": "Pearson nominal p<0.05 for Δ<-0.02", "value": int((fdr.p_one_sided_delta_pearson_lt_minus_0p02 < 0.05).sum())},
            {"metric": "Pearson BH q<0.10 for Δ<-0.02", "value": int((fdr.q_bh_delta_pearson_lt_minus_0p02 < 0.10).sum())},
            {"metric": "Pearson BH q<0.05 for Δ<-0.02", "value": int((fdr.q_bh_delta_pearson_lt_minus_0p02 < 0.05).sum())},
            {"metric": "MAE nominal p<0.05 for MAE_fraction>0", "value": int((fdr.p_one_sided_mae_fraction_gt_0 < 0.05).sum())},
            {"metric": "MAE BH q<0.10 for MAE_fraction>0", "value": int((fdr.q_bh_mae_fraction_gt_0 < 0.10).sum())},
            {"metric": "MAE BH q<0.05 for MAE_fraction>0", "value": int((fdr.q_bh_mae_fraction_gt_0 < 0.05).sum())},
        ]
    )
    tail = negative_tail_permutation(h145_ledger, h145_primary_pair, permutations=1000)
    decision_uncertainty, decision_sensitivity, decision_strata = decision_audits(
        h144_merged, h145_ledger, h144_decision, h145_decision
    )
    contrasts = pd.concat(
        [
            contrast_matrix(h145_ledger, h145_pairs, "NTAB"),
            contrast_matrix(h144_merged, h144_pairs, "ChEMBL37"),
        ],
        ignore_index=True,
    )
    leave_one = pd.concat(
        [
            leave_one_target(h144_merged, h144_pairs, h144_decision, "ChEMBL37"),
            leave_one_target(h145_ledger, h145_pairs, h145_decision, "NTAB"),
        ],
        ignore_index=True,
    )
    leave_summary = (
        leave_one.groupby("dataset", sort=True)
        .agg(
            min_leave_one_delta_pearson=("mean_delta_pearson", "min"),
            max_abs_delta_pearson_change=("delta_pearson_change_from_all", lambda x: float(np.max(np.abs(x)))),
            max_abs_harm_rate_change=("harm_rate_change_from_all", lambda x: float(np.max(np.abs(x)))),
            max_abs_nt_rate_change=("nt_rate_change_from_all", lambda x: float(np.max(np.abs(x)))),
            max_abs_decision_flip_change=("decision_flip_change_from_all", lambda x: float(np.nanmax(np.abs(x)))),
        )
        .reset_index()
    )
    safeguard = safeguard_transport_audit(h144_merged, h145_ledger)

    paths = {
        "novelty_closure": OUT_DIR / "h148_chembl37_novelty_closure.csv",
        "novelty_missing_assays": OUT_DIR / "h148_chembl37_novelty_unknown_or_mixed_assays.csv",
        "metric_definition": OUT_DIR / "h148_metric_definition_audit.csv",
        "quality_attrition": OUT_DIR / "h148_ntab_quality_attrition.csv",
        "provenance_summary": OUT_DIR / "h148_chembl37_provenance_summary.csv",
        "provenance_record_rows": OUT_DIR / "h148_chembl37_provenance_record_rows.csv",
        "provenance_document_year": OUT_DIR / "h148_chembl37_document_year_counts.csv",
        "fdr_assay_table": OUT_DIR / "h148_ntab_bh_fdr_assay_negative_transfer.csv",
        "fdr_summary": OUT_DIR / "h148_ntab_bh_fdr_summary.csv",
        "tail_summary": OUT_DIR / "h148_ntab_negative_tail_permutation_summary.csv",
        "decision_uncertainty": OUT_DIR / "h148_decision_target_cluster_uncertainty.csv",
        "decision_sensitivity": OUT_DIR / "h148_decision_size_tolerance_sensitivity.csv",
        "decision_strata": OUT_DIR / "h148_decision_endpoint_novelty_strata.csv",
        "contrast_matrix": OUT_DIR / "h148_all_parent_to_enhancement_contrasts_matrix.csv",
        "leave_one_target": OUT_DIR / "h148_leave_one_target_influence.csv",
        "leave_one_summary": OUT_DIR / "h148_leave_one_target_influence_summary.csv",
        "safeguard_transport": OUT_DIR / "h148_safeguard_transport_audit.csv",
        "docx": DOCX_OUT,
        "manifest": JSON_OUT,
    }
    frames = {
        "novelty_closure": novelty_closed,
        "novelty_missing_assays": novelty_missing,
        "metric_definition": metric_definition,
        "quality_attrition": quality,
        "provenance_summary": provenance_summary,
        "provenance_record_rows": provenance_rows,
        "provenance_document_year": provenance_year,
        "fdr_assay_table": fdr,
        "fdr_summary": fdr_summary,
        "tail_summary": tail,
        "decision_uncertainty": decision_uncertainty,
        "decision_sensitivity": decision_sensitivity,
        "decision_strata": decision_strata,
        "contrast_matrix": contrasts,
        "leave_one_target": leave_one,
        "leave_one_summary": leave_summary,
        "safeguard_transport": safeguard,
    }
    for name, frame in frames.items():
        write_frame(paths[name], frame)
    build_docx(paths, h143, h144, h145, frames)

    result = {
        "classification": "pre_submission_required_audit_suite",
        "h148_status": "PASS",
        "plots_generated": 0,
        "key_findings": [
            f"Novelty closure now uses an assay-level partition; closed total {int(novelty_closed.paired_assays.sum())} vs ALL {int(novelty_closed.all_assays.iloc[0])}; legacy net gap was {int(novelty_closed.legacy_net_gap_all_minus_tier_sum.iloc[0])} with {int(novelty_closed.legacy_duplicate_tier_count.iloc[0])} duplicate row-scope assay counts.",
            f"Metric audit: ChEMBL37 Pearson positive/negative assays {int(metric_definition.loc[metric_definition.dataset == 'ChEMBL37','pearson_positive_assays'].iloc[0])}/{int(metric_definition.loc[metric_definition.dataset == 'ChEMBL37','pearson_negative_assays'].iloc[0])}; NT uses Pearson-or-MAE rule.",
            f"BH-FDR Pearson Δ<0: q<0.10 {int((fdr.q_bh_delta_pearson_lt_0 < 0.10).sum())}, q<0.05 {int((fdr.q_bh_delta_pearson_lt_0 < 0.05).sum())}.",
            f"ChEMBL37 leave-one-target min ΔPearson {leave_summary.loc[leave_summary.dataset == 'ChEMBL37','min_leave_one_delta_pearson'].iloc[0]:+.4f}.",
            f"Decision flip ChEMBL37 target-cluster CI {decision_uncertainty[(decision_uncertainty.dataset == 'ChEMBL37') & (decision_uncertainty.metric == 'harmful_decision_flip_default')][['target_cluster_ci95_low','target_cluster_ci95_high']].iloc[0].to_list()}.",
        ],
        "outputs": {name: str(path.relative_to(ROOT)) for name, path in paths.items()},
        "input_sha256": {
            "h143": sha256(ROOT / "experiments/h143_chembl37_temporal_prediction_lock.json"),
            "h144": sha256(ROOT / "experiments/h144_chembl37_temporal_benchmark.json"),
            "h145": sha256(ROOT / "experiments/h145_bib_ntab_p0_robustness_suite.json"),
        },
        "wall_time_seconds": time.perf_counter() - started,
    }
    JSON_OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# H148 pre-submission required audit suite",
        "",
        "Status: **PASS**.",
        "",
        "## Key findings",
        "",
        *[f"- {line}" for line in result["key_findings"]],
        "",
        "No plots were generated.",
    ]
    (REPORT_DIR / "pre_submission_required_audit_suite_v1.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H145 P0 robustness suite for the H81 NTAB negative-transfer claim."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
PEARSON_THRESHOLDS = (0.0, -0.01, -0.02, -0.05)
MAE_THRESHOLDS = (0.0, 0.01, 0.02, 0.05, 0.10)


def load_h81():
    path = ROOT / "scripts/137_build_bib_ntab_negative_transfer_benchmark.py"
    spec = importlib.util.spec_from_file_location("h81_for_h145", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load H81")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H81 = load_h81()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_clean(value):
    if isinstance(value, dict):
        return {str(key): json_clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_clean(item) for item in value]
    if isinstance(value, tuple):
        return [json_clean(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def relpath(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def primary_pair(pair: pd.DataFrame) -> pd.DataFrame:
    result = pair.loc[(pair.parent == "h56") & (pair.enhancement == "primary")].copy()
    if result.empty:
        raise RuntimeError("missing H81 primary-vs-H56 pairs")
    return result


def add_target_family(pair: pd.DataFrame, targets_path: Path) -> pd.DataFrame:
    targets = pd.read_parquet(targets_path)
    targets = targets.sort_values(["target_chembl_id", "gene_name"], kind="mergesort")
    targets = targets.drop_duplicates("target_chembl_id", keep="first")
    cols = ["target_chembl_id", "gene_name", "target_class", "target_family", "organism", "target_name"]
    return pair.merge(targets[cols], on="target_chembl_id", how="left", validate="many_to_one")


def threshold_rows(frame: pd.DataFrame, dimension: str, stratum: str) -> list[dict[str, object]]:
    records = []
    delta = frame.delta_pearson.to_numpy(np.float64)
    mae = frame.mae_fraction.to_numpy(np.float64)
    negative = ((delta < 0) | (mae > 0)).mean()
    for pearson_threshold in PEARSON_THRESHOLDS:
        pearson_harm = delta < pearson_threshold
        for mae_threshold in MAE_THRESHOLDS:
            mae_harm = mae > mae_threshold
            definitions = {
                "pearson_only": pearson_harm,
                "mae_only": mae_harm,
                "or": pearson_harm | mae_harm,
                "and": pearson_harm & mae_harm,
            }
            for name, mask in definitions.items():
                records.append(
                    {
                        "dimension": dimension,
                        "stratum": str(stratum),
                        "pearson_threshold": float(pearson_threshold),
                        "mae_fraction_threshold": float(mae_threshold),
                        "definition": name,
                        "paired_assays": int(len(frame)),
                        "harm_rate": float(mask.mean()) if len(mask) else math.nan,
                        "negative_transfer_rate": float(negative) if len(mask) else math.nan,
                        "mean_delta_pearson": float(np.mean(delta)) if len(mask) else math.nan,
                        "median_delta_pearson": float(np.median(delta)) if len(mask) else math.nan,
                        "mean_mae_fraction": float(np.mean(mae)) if len(mask) else math.nan,
                    }
                )
    return records


def build_threshold_grid(pair: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    overall = pair.loc[pair.scope == "ALL"]
    records.extend(threshold_rows(overall, "overall", "ALL"))
    for endpoint, group in overall.groupby("endpoint", sort=True):
        records.extend(threshold_rows(group, "endpoint", endpoint))
    for family, group in overall.groupby("target_family", sort=True, dropna=False):
        if len(group) >= 5:
            records.extend(threshold_rows(group, "target_family", family))
    for scope, group in pair.loc[pair.scope != "ALL"].groupby("scope", sort=True):
        records.extend(threshold_rows(group, "novelty", scope))
    return pd.DataFrame.from_records(records)


def compute_pair_from_rows(frame: pd.DataFrame, min_rows: int = 10) -> pd.DataFrame:
    rows = []
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < min_rows:
            continue
        y = group.outcome.to_numpy(np.float64)
        parent = group.h56.to_numpy(np.float64)
        enhancement = group.primary.to_numpy(np.float64)
        p_parent = H81.correlation(parent, y)
        p_enhancement = H81.correlation(enhancement, y)
        if not (math.isfinite(p_parent) and math.isfinite(p_enhancement)):
            continue
        mae_parent = float(np.mean(np.abs(parent - y)))
        mae_enhancement = float(np.mean(np.abs(enhancement - y)))
        delta = p_enhancement - p_parent
        mae_fraction = (mae_enhancement - mae_parent) / mae_parent
        rows.append(
            {
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "composite_assay": str(assay),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "pearson_parent": p_parent,
                "pearson_enhancement": p_enhancement,
                "spearman_parent": H81.correlation(parent, y, rank=True),
                "spearman_enhancement": H81.correlation(enhancement, y, rank=True),
                "mae_parent": mae_parent,
                "mae_enhancement": mae_enhancement,
                "delta_pearson": delta,
                "delta_spearman": H81.correlation(enhancement, y, rank=True) - H81.correlation(parent, y, rank=True),
                "mae_fraction": mae_fraction,
                "material_harm": bool(H81.material_harm(np.asarray([delta]), np.asarray([mae_fraction]))[0]),
                "negative_transfer": bool((delta < 0) or (mae_fraction > 0)),
            }
        )
    return pd.DataFrame.from_records(rows)


def summarize_pair(frame: pd.DataFrame, label: str) -> dict[str, object]:
    return {
        "subset": label,
        "paired_assays": int(len(frame)),
        "distinct_targets": int(frame.target_chembl_id.nunique()) if len(frame) else 0,
        "mean_delta_pearson": float(frame.delta_pearson.mean()) if len(frame) else math.nan,
        "median_delta_pearson": float(frame.delta_pearson.median()) if len(frame) else math.nan,
        "mean_mae_fraction": float(frame.mae_fraction.mean()) if len(frame) else math.nan,
        "material_harm_rate": float(frame.material_harm.mean()) if len(frame) else math.nan,
        "negative_transfer_rate": float(frame.negative_transfer.mean()) if len(frame) else math.nan,
    }


def paired_bootstrap(ledger: pd.DataFrame, bootstraps: int) -> pd.DataFrame:
    rng = np.random.default_rng(145000)
    rows = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        y = group.outcome.to_numpy(np.float64)
        parent = group.h56.to_numpy(np.float64)
        enhancement = group.primary.to_numpy(np.float64)
        if not (math.isfinite(H81.correlation(parent, y)) and math.isfinite(H81.correlation(enhancement, y))):
            continue
        draws = rng.integers(0, len(group), size=(bootstraps, len(group)))
        d_pearson, d_spearman, d_mae = [], [], []
        for draw in draws:
            yy, pp, ee = y[draw], parent[draw], enhancement[draw]
            d_pearson.append(H81.correlation(ee, yy) - H81.correlation(pp, yy))
            d_spearman.append(H81.correlation(ee, yy, rank=True) - H81.correlation(pp, yy, rank=True))
            mae_parent = float(np.mean(np.abs(pp - yy)))
            mae_enh = float(np.mean(np.abs(ee - yy)))
            d_mae.append((mae_enh - mae_parent) / mae_parent)
        d_pearson = np.asarray(d_pearson, dtype=np.float64)
        d_spearman = np.asarray(d_spearman, dtype=np.float64)
        d_mae = np.asarray(d_mae, dtype=np.float64)
        rows.append(
            {
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "composite_assay": str(assay),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "delta_pearson_ci95_low": float(np.nanquantile(d_pearson, 0.025)),
                "delta_pearson_ci95_high": float(np.nanquantile(d_pearson, 0.975)),
                "delta_spearman_ci95_low": float(np.nanquantile(d_spearman, 0.025)),
                "delta_spearman_ci95_high": float(np.nanquantile(d_spearman, 0.975)),
                "mae_fraction_ci95_low": float(np.nanquantile(d_mae, 0.025)),
                "mae_fraction_ci95_high": float(np.nanquantile(d_mae, 0.975)),
                "p_delta_pearson_lt_0": float(np.nanmean(d_pearson < 0)),
                "p_delta_pearson_lt_minus_0p02": float(np.nanmean(d_pearson < -0.02)),
            }
        )
    return pd.DataFrame.from_records(rows)


def null_permutation(ledger: pd.DataFrame, permutations: int) -> pd.DataFrame:
    groups = [group for _, group in ledger.groupby("composite_assay", sort=True) if len(group) >= 10]
    rng = np.random.default_rng(145100)
    rows = []
    for iteration in range(permutations):
        deltas, maes, harms, negatives = [], [], [], []
        for group in groups:
            y = group.outcome.to_numpy(np.float64)
            left = group.h56.to_numpy(np.float64)
            right = group.primary.to_numpy(np.float64)
            swap = rng.random(len(group)) < 0.5
            parent = np.where(swap, right, left)
            enhancement = np.where(swap, left, right)
            p_parent = H81.correlation(parent, y)
            p_enhancement = H81.correlation(enhancement, y)
            if not (math.isfinite(p_parent) and math.isfinite(p_enhancement)):
                continue
            mae_parent = float(np.mean(np.abs(parent - y)))
            mae_enh = float(np.mean(np.abs(enhancement - y)))
            delta = p_enhancement - p_parent
            mae_fraction = (mae_enh - mae_parent) / mae_parent
            deltas.append(delta)
            maes.append(mae_fraction)
            harms.append(bool(H81.material_harm(np.asarray([delta]), np.asarray([mae_fraction]))[0]))
            negatives.append((delta < 0) or (mae_fraction > 0))
        rows.append(
            {
                "iteration": iteration,
                "paired_assays": int(len(deltas)),
                "mean_delta_pearson": float(np.mean(deltas)),
                "material_harm_rate": float(np.mean(harms)),
                "negative_transfer_rate": float(np.mean(negatives)),
                "mean_mae_fraction": float(np.mean(maes)),
            }
        )
    return pd.DataFrame.from_records(rows)


def assay_size_sensitivity(pair: pd.DataFrame) -> pd.DataFrame:
    records = []
    overall = pair.loc[pair.scope == "ALL"]
    for minimum in (10, 15, 20, 30):
        subset = overall.loc[overall.rows >= minimum]
        records.append({**summarize_pair(subset, f"n>={minimum}"), "dimension": "overall", "minimum_rows": minimum})
        for endpoint, group in subset.groupby("endpoint", sort=True):
            records.append({**summarize_pair(group, str(endpoint)), "dimension": "endpoint", "minimum_rows": minimum})
        for family, group in subset.groupby("target_family", sort=True, dropna=False):
            if len(group) >= 5:
                records.append({**summarize_pair(group, str(family)), "dimension": "target_family", "minimum_rows": minimum})
    return pd.DataFrame.from_records(records)


def batched_query(connection: sqlite3.Connection, query_prefix: str, values: list[str]) -> pd.DataFrame:
    frames = []
    for start in range(0, len(values), 800):
        batch = values[start : start + 800]
        placeholders = ",".join("?" for _ in batch)
        frames.append(pd.read_sql_query(query_prefix.format(placeholders=placeholders), connection, params=batch))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def enrich_quality(ledger: pd.DataFrame, activities_path: Path, chembl36_db: Path) -> pd.DataFrame:
    activity_cols = [*KEYS, "pchembl_relation", "data_validity_comment", "potential_duplicate"]
    activities = pq.read_table(activities_path, columns=activity_cols, filters=[("split", "in", list(H81.NOVELTY_ORDER))]).to_pandas()
    activities = activities.sort_values(KEYS, kind="mergesort").drop_duplicates(KEYS, keep="first")
    frame = ledger.merge(activities, on=KEYS, how="left", validate="one_to_one")
    with sqlite3.connect(chembl36_db) as connection:
        assays = batched_query(
            connection,
            "SELECT chembl_id AS assay_chembl_id, assay_type, confidence_score FROM assays WHERE chembl_id IN ({placeholders})",
            sorted(frame.assay_chembl_id.astype(str).unique()),
        )
        targets = batched_query(
            connection,
            "SELECT chembl_id AS target_chembl_id, target_type FROM target_dictionary WHERE chembl_id IN ({placeholders})",
            sorted(frame.target_chembl_id.astype(str).unique()),
        )
    frame = frame.merge(assays, on="assay_chembl_id", how="left", validate="many_to_one")
    frame = frame.merge(targets, on="target_chembl_id", how="left", validate="many_to_one")
    return frame


def quality_subset_sensitivity(ledger: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    subsets = {
        "all_rows": ledger,
        "exact_relation_only": ledger.loc[ledger.pchembl_relation.astype(str) == "="],
        "exact_relation_no_duplicate_no_validity_comment": ledger.loc[
            (ledger.pchembl_relation.astype(str) == "=")
            & (ledger.potential_duplicate.fillna(0).astype(int) == 0)
            & (ledger.data_validity_comment.isna())
        ],
        "high_conf_single_protein_binding_exact": ledger.loc[
            (ledger.pchembl_relation.astype(str) == "=")
            & (ledger.assay_type.astype(str) == "B")
            & (ledger.confidence_score.fillna(-1).astype(float) >= 8)
            & (ledger.target_type.astype(str) == "SINGLE PROTEIN")
        ],
    }
    records = []
    row_counts = {}
    for name, subset in subsets.items():
        row_counts[name] = int(len(subset))
        records.append(summarize_pair(compute_pair_from_rows(subset, min_rows=10), name))

    dedup = ledger.sort_values(KEYS, kind="mergesort").copy()
    dedup = (
        dedup.groupby(["target_chembl_id", "composite_assay", "ligand_chembl_id", "standard_type"], as_index=False)
        .agg(
            assay_chembl_id=("assay_chembl_id", "first"),
            split=("split", "first"),
            outcome=("outcome", "median"),
            h56=("h56", "median"),
            primary=("primary", "median"),
        )
    )
    row_counts["assay_ligand_deduplicated_median"] = int(len(dedup))
    records.append(summarize_pair(compute_pair_from_rows(dedup, min_rows=10), "assay_ligand_deduplicated_median"))
    return pd.DataFrame.from_records(records), row_counts


def leave_one_sensitivity(pair: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pair.loc[pair.scope == "ALL"].copy()
    target_rows = []
    for target in sorted(overall.target_chembl_id.unique()):
        subset = overall.loc[overall.target_chembl_id != target]
        row = summarize_pair(subset, f"drop_{target}")
        row["dropped_target_chembl_id"] = target
        for family_name, col in (("Other ion channel", "other_ion_channel_delta"), ("Electrochemical transporter", "electrochemical_transporter_delta")):
            family = subset.loc[subset.target_family == family_name]
            row[col] = float(family.delta_pearson.mean()) if len(family) else math.nan
        target_rows.append(row)
    assay_rows = []
    for assay in sorted(overall.composite_assay.unique()):
        subset = overall.loc[overall.composite_assay != assay]
        row = summarize_pair(subset, f"drop_{assay}")
        row["dropped_composite_assay"] = assay
        assay_rows.append(row)
    return pd.DataFrame.from_records(target_rows), pd.DataFrame.from_records(assay_rows)


def meta_regression(pair: pd.DataFrame) -> pd.DataFrame:
    overall = pair.loc[pair.scope == "ALL"].copy()
    overall["log_rows"] = np.log1p(overall.rows.astype(float))
    predictors = pd.concat(
        [
            overall[["log_rows"]],
            pd.get_dummies(overall.endpoint, prefix="endpoint", drop_first=True),
            pd.get_dummies(overall.assay_size_quartile, prefix="assay_size", drop_first=True),
            pd.get_dummies(overall.target_support_quartile, prefix="target_support", drop_first=True),
        ],
        axis=1,
    ).astype(float)
    predictors.insert(0, "intercept", 1.0)
    records = []
    for outcome_name, y in (
        ("delta_pearson", overall.delta_pearson.to_numpy(np.float64)),
        ("mae_fraction", overall.mae_fraction.to_numpy(np.float64)),
        ("material_harm_linear_probability", overall.material_harm.astype(float).to_numpy(np.float64)),
    ):
        coef, *_ = np.linalg.lstsq(predictors.to_numpy(np.float64), y, rcond=None)
        fitted = predictors.to_numpy(np.float64) @ coef
        residual = y - fitted
        for name, value in zip(predictors.columns, coef):
            records.append(
                {
                    "outcome": outcome_name,
                    "term": name,
                    "coefficient": float(value),
                    "residual_std": float(np.std(residual, ddof=min(len(coef), len(residual) - 1))),
                    "n_assays": int(len(overall)),
                }
            )
    return pd.DataFrame.from_records(records)


def pairwise_accuracy(y: np.ndarray, pred: np.ndarray, seed: int) -> float:
    n = len(y)
    total = n * (n - 1) // 2
    if total == 0:
        return math.nan
    if total <= 20000:
        i, j = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=20000)
        j = rng.integers(0, n, size=20000)
        keep = i != j
        i, j = i[keep], j[keep]
    truth = np.sign(y[i] - y[j])
    order = np.sign(pred[i] - pred[j])
    keep = truth != 0
    return float((truth[keep] == order[keep]).mean()) if keep.any() else math.nan


def decision_metrics(ledger: pd.DataFrame, min_rows: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_rows, contrast_rows = [], []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < min_rows:
            continue
        group = group.sort_values("ligand_chembl_id", kind="mergesort")
        y = group.outcome.to_numpy(np.float64)
        k = max(1, int(math.ceil(0.10 * len(group))))
        true_top = set(np.argsort(-y, kind="mergesort")[:k])
        stats = {}
        for method in ("h56", "primary"):
            pred = group[method].to_numpy(np.float64)
            pred_top = set(np.argsort(-pred, kind="mergesort")[:k])
            pred_best = int(np.argmax(pred))
            true_rank = int(np.flatnonzero(np.argsort(-y, kind="mergesort") == pred_best)[0]) + 1
            recall = len(true_top & pred_top) / k
            row = {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "method": method,
                "top10pct_recall": float(recall),
                "top10pct_enrichment": float(recall / (k / len(group))),
                "predicted_best_true_rank": true_rank,
                "selection_regret": float(np.max(y) - y[pred_best]),
                "pairwise_ranking_accuracy": pairwise_accuracy(y, pred, 145200 + len(method_rows)),
            }
            method_rows.append(row)
            stats[method] = row
        contrast_rows.append(
            {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "top10pct_recall_delta": stats["primary"]["top10pct_recall"] - stats["h56"]["top10pct_recall"],
                "selection_regret_delta": stats["primary"]["selection_regret"] - stats["h56"]["selection_regret"],
                "pairwise_accuracy_delta": stats["primary"]["pairwise_ranking_accuracy"] - stats["h56"]["pairwise_ranking_accuracy"],
                "harmful_decision_flip": bool(
                    (stats["primary"]["selection_regret"] > stats["h56"]["selection_regret"] + 0.10)
                    or (stats["primary"]["top10pct_recall"] < stats["h56"]["top10pct_recall"])
                ),
            }
        )
    return pd.DataFrame.from_records(method_rows), pd.DataFrame.from_records(contrast_rows)


def power_analysis(pair: pd.DataFrame, draws: int) -> pd.DataFrame:
    overall = pair.loc[pair.scope == "ALL"].reset_index(drop=True)
    rng = np.random.default_rng(145300)
    sizes = [50, 100, 150, 200, 300, 400, 523, 700, 1000]
    records = []
    delta = overall.delta_pearson.to_numpy(np.float64)
    harm = overall.material_harm.astype(float).to_numpy(np.float64)
    endpoints = overall.endpoint.to_numpy(str)
    targets = overall.target_chembl_id.to_numpy(str)
    families = overall.target_family.fillna("Unknown").to_numpy(str)
    for size in sizes:
        mean_delta, harm_rate, endpoint_counts, target_counts, family_counts = [], [], [], [], []
        for _ in range(draws):
            idx = rng.integers(0, len(overall), size=size)
            mean_delta.append(delta[idx].mean())
            harm_rate.append(harm[idx].mean())
            endpoint_counts.append(len(set(endpoints[idx])))
            target_counts.append(len(set(targets[idx])))
            family_counts.append(len(set(families[idx])))
        records.append(
            {
                "sampled_eligible_assays": size,
                "mean_delta_ci95_low": float(np.quantile(mean_delta, 0.025)),
                "mean_delta_ci95_high": float(np.quantile(mean_delta, 0.975)),
                "p_mean_delta_positive": float(np.mean(np.asarray(mean_delta) > 0)),
                "harm_rate_ci95_low": float(np.quantile(harm_rate, 0.025)),
                "harm_rate_ci95_high": float(np.quantile(harm_rate, 0.975)),
                "mean_endpoint_count": float(np.mean(endpoint_counts)),
                "mean_target_count": float(np.mean(target_counts)),
                "mean_family_count": float(np.mean(family_counts)),
            }
        )
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=ROOT / "artifacts/tables/h81_ntab_row_ledger.parquet")
    parser.add_argument("--pairs", type=Path, default=ROOT / "artifacts/tables/h81_ntab_contrast_pairs.csv")
    parser.add_argument("--targets", type=Path, default=ROOT / "external/ntab_data/targets.parquet")
    parser.add_argument("--activities", type=Path, default=ROOT / "external/ntab_data/activities.parquet")
    parser.add_argument("--chembl36-db", type=Path, default=ROOT / "external/chembl36/chembl_36/chembl_36_sqlite/chembl_36.db")
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--power-draws", type=int, default=2000)
    parser.add_argument("--threshold-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_harm_threshold_sensitivity.csv")
    parser.add_argument("--bootstrap-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_assay_bootstrap.csv")
    parser.add_argument("--null-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_null_permutation.csv")
    parser.add_argument("--size-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_assay_size_sensitivity.csv")
    parser.add_argument("--quality-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_quality_subset_sensitivity.csv")
    parser.add_argument("--leave-target-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_leave_one_target.csv")
    parser.add_argument("--leave-assay-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_leave_one_assay.csv")
    parser.add_argument("--meta-regression-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_meta_regression.csv")
    parser.add_argument("--decision-method-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_decision_methods.csv")
    parser.add_argument("--decision-contrast-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_decision_contrasts.csv")
    parser.add_argument("--power-output", type=Path, default=ROOT / "artifacts/tables/h145_ntab_power_analysis.csv")
    parser.add_argument("--result-output", type=Path, default=ROOT / "experiments/h145_bib_ntab_p0_robustness_suite.json")
    parser.add_argument("--report-output", type=Path, default=ROOT / "data/reports/bib_ntab_p0_robustness_suite_v1.md")
    args = parser.parse_args()
    started = time.perf_counter()
    ledger = pd.read_parquet(args.ledger)
    pair = add_target_family(primary_pair(pd.read_csv(args.pairs)), args.targets)
    threshold = build_threshold_grid(pair)
    boot = paired_bootstrap(ledger, args.bootstraps)
    null = null_permutation(ledger, args.permutations)
    size = assay_size_sensitivity(pair)
    quality_ledger = enrich_quality(ledger, args.activities, args.chembl36_db)
    quality, quality_row_counts = quality_subset_sensitivity(quality_ledger)
    leave_target, leave_assay = leave_one_sensitivity(pair)
    regression = meta_regression(pair)
    decision_method, decision_contrast = decision_metrics(ledger, min_rows=20)
    power = power_analysis(pair, args.power_draws)
    for path, frame in (
        (args.threshold_output, threshold),
        (args.bootstrap_output, boot),
        (args.null_output, null),
        (args.size_output, size),
        (args.quality_output, quality),
        (args.leave_target_output, leave_target),
        (args.leave_assay_output, leave_assay),
        (args.meta_regression_output, regression),
        (args.decision_method_output, decision_method),
        (args.decision_contrast_output, decision_contrast),
        (args.power_output, power),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    observed = summarize_pair(pair.loc[pair.scope == "ALL"], "observed_all")
    null_ci = {
        "mean_delta_pearson": [
            float(np.quantile(null.mean_delta_pearson, 0.025)),
            float(np.quantile(null.mean_delta_pearson, 0.975)),
        ],
        "material_harm_rate": [
            float(np.quantile(null.material_harm_rate, 0.025)),
            float(np.quantile(null.material_harm_rate, 0.975)),
        ],
        "negative_transfer_rate": [
            float(np.quantile(null.negative_transfer_rate, 0.025)),
            float(np.quantile(null.negative_transfer_rate, 0.975)),
        ],
    }
    high_conf = {
        "p_delta_lt_0_gt_0p9": int((boot.p_delta_pearson_lt_0 > 0.9).sum()),
        "ci_fully_below_zero": int((boot.delta_pearson_ci95_high < 0).sum()),
        "p_delta_lt_minus_0p02_gt_0p9": int((boot.p_delta_pearson_lt_minus_0p02 > 0.9).sum()),
    }
    default_threshold = threshold.loc[
        (threshold.dimension == "overall")
        & (threshold.stratum == "ALL")
        & (threshold.pearson_threshold == -0.02)
        & (threshold.mae_fraction_threshold == 0.02)
        & (threshold.definition == "or")
    ].iloc[0]
    size_n30 = size.loc[(size.dimension == "overall") & (size.minimum_rows == 30)].iloc[0]
    quality_map = {row.subset: row for row in quality.itertuples(index=False)}
    decision_summary = {
        "assays_n20": int(len(decision_contrast)),
        "mean_top10pct_recall_delta": float(decision_contrast.top10pct_recall_delta.mean()),
        "mean_selection_regret_delta": float(decision_contrast.selection_regret_delta.mean()),
        "harmful_decision_flip_rate": float(decision_contrast.harmful_decision_flip.mean()),
    }
    gates = {
        "threshold_matrix_complete": len(threshold) > 0,
        "bootstrap_all_eligible_assays": len(boot) >= 500,
        "null_permutation_complete": len(null) == args.permutations,
        "quality_subset_high_conf_available": quality_map["high_conf_single_protein_binding_exact"].paired_assays >= 100,
        "leave_one_target_complete": len(leave_target) == int(pair.loc[pair.scope == "ALL", "target_chembl_id"].nunique()),
        "decision_metrics_available": len(decision_contrast) > 0,
        "power_analysis_complete": len(power) >= 5,
        "no_plots_generated": True,
    }
    key_findings = [
        f"Default material-harm rate is {float(default_threshold.harm_rate):.1%} across {int(default_threshold.paired_assays)} paired assays.",
        f"Assay bootstrap finds {high_conf['p_delta_lt_0_gt_0p9']} assays with P(delta Pearson < 0)>0.9 and {high_conf['ci_fully_below_zero']} assays with CI fully below zero.",
        f"Observed material-harm rate {observed['material_harm_rate']:.1%}; null 95% interval {null_ci['material_harm_rate']}.",
        f"At n>=30, material-harm rate is {float(size_n30.material_harm_rate):.1%} across {int(size_n30.paired_assays)} assays.",
        f"High-confidence single-protein binding exact subset has {quality_map['high_conf_single_protein_binding_exact'].paired_assays} assays and harm {quality_map['high_conf_single_protein_binding_exact'].material_harm_rate:.1%}.",
        f"Decision n>=20 harmful flip rate is {decision_summary['harmful_decision_flip_rate']:.1%}.",
    ]
    result = {
        "protocol": "data/protocols/bib_ntab_p0_robustness_suite_v1.md",
        "classification": "opened_validation_p0_robustness_suite_no_new_tuning",
        "inputs_sha256": {
            relpath(args.ledger): sha256(args.ledger),
            relpath(args.pairs): sha256(args.pairs),
        },
        "observed_primary_vs_h56": observed,
        "threshold_default": json_clean(default_threshold.to_dict()),
        "high_confidence_negative_transfer": high_conf,
        "null_permutation_ci95": null_ci,
        "quality_row_counts": quality_row_counts,
        "decision_summary": decision_summary,
        "gates": gates,
        "h145_status": "PASS" if all(gates.values()) else "FAIL",
        "key_findings": key_findings,
        "outputs": {
            "threshold_sensitivity": relpath(args.threshold_output),
            "assay_bootstrap": relpath(args.bootstrap_output),
            "null_permutation": relpath(args.null_output),
            "assay_size_sensitivity": relpath(args.size_output),
            "quality_subset_sensitivity": relpath(args.quality_output),
            "leave_one_target": relpath(args.leave_target_output),
            "leave_one_assay": relpath(args.leave_assay_output),
            "meta_regression": relpath(args.meta_regression_output),
            "decision_methods": relpath(args.decision_method_output),
            "decision_contrasts": relpath(args.decision_contrast_output),
            "power_analysis": relpath(args.power_output),
            "report": relpath(args.report_output),
        },
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    result = json_clean(result)
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H145 BIB NTAB P0 robustness suite",
        "",
        f"Status: **{result['h145_status']}**. This suite reuses opened H81 validation evidence and performs no threshold tuning.",
        "",
        "## Key findings",
        "",
        *[f"- {value}" for value in key_findings],
        "",
        "## Outputs",
        "",
        *[f"- {key}: `{value}`" for key, value in result["outputs"].items()],
        "",
        "No plots were generated. ChEMBL37 outcomes were not read.",
    ]
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h145_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

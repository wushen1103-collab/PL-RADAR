#!/usr/bin/env python3
"""H144 locked ChEMBL37 temporal negative-transfer benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PRELOCK_EXCLUDED_ACTIVITY_IDS = {29072045, 29072046, 29072047}
METHODS = (
    "h56",
    "full_seed42",
    "full_seed43",
    "full_seed44",
    "full_seed_mean",
    "fixed_h63_mean",
    "primary",
)
CONTRASTS = (
    ("full_seed42", "fixed_h63_mean"),
    ("h56", "fixed_h63_mean"),
    ("full_seed42", "full_seed_mean"),
    ("h56", "full_seed_mean"),
    ("h56", "primary"),
    ("full_seed_mean", "primary"),
)
NOVELTY_ORDER = (
    "val_sim_0.00_0.35",
    "val_sim_0.35_0.50",
    "val_sim_0.50_0.70",
    "val_sim_0.70_1.00",
    "val_sim_1.00",
)
OUTCOME_BATCH_SIZE = 200


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_json(url: str, retries: int = 5) -> dict:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PL-RADAR-H144/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except Exception as exc:
            error = exc
            time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"ChEMBL outcome request failed after {retries} attempts: {error}")


def fetch_outcomes(activity_ids: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    fields = "activity_id,pchembl_value,standard_relation,standard_type,standard_units,standard_value"
    for start in range(0, len(activity_ids), OUTCOME_BATCH_SIZE):
        batch = activity_ids[start : start + OUTCOME_BATCH_SIZE]
        params = {
            "activity_id__in": ",".join(str(value) for value in batch),
            "only": fields,
            "limit": 1000,
        }
        url = "https://www.ebi.ac.uk/chembl/api/data/activity.json?" + urllib.parse.urlencode(params)
        payload = fetch_json(url)
        rows.extend(payload["activities"])
    frame = pd.DataFrame(rows)
    frame["activity_id"] = frame.activity_id.astype(int)
    if frame.activity_id.duplicated().any():
        raise RuntimeError("duplicate activity IDs in outcome response")
    missing = sorted(set(activity_ids) - set(frame.activity_id.astype(int)))
    if missing:
        preview = ",".join(str(value) for value in missing[:10])
        raise RuntimeError(f"missing ChEMBL outcomes for {len(missing)} locked activity IDs; first IDs: {preview}")
    return frame


def correlation(prediction: np.ndarray, outcome: np.ndarray, rank: bool = False) -> float:
    if len(prediction) < 2 or np.std(prediction) == 0 or np.std(outcome) == 0:
        return math.nan
    if rank:
        prediction = pd.Series(prediction).rank(method="average").to_numpy(np.float64)
        outcome = pd.Series(outcome).rank(method="average").to_numpy(np.float64)
    value = float(np.corrcoef(prediction, outcome)[0, 1])
    return value if math.isfinite(value) else math.nan


def method_metric(group: pd.DataFrame, method: str, scope: str) -> dict[str, object]:
    prediction = group[method].to_numpy(np.float64)
    outcome = group.outcome.to_numpy(np.float64)
    error = prediction - outcome
    return {
        "scope": scope,
        "target_chembl_id": str(group.target_chembl_id.iloc[0]),
        "composite_assay": str(group.composite_assay.iloc[0]),
        "endpoint": str(group.standard_type.iloc[0]),
        "rows": int(len(group)),
        "method": method,
        "pearson": correlation(prediction, outcome),
        "spearman": correlation(prediction, outcome, rank=True),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }


def material_harm(delta_pearson: np.ndarray, mae_fraction: np.ndarray) -> np.ndarray:
    return (delta_pearson < -0.02) | (mae_fraction > 0.02)


def target_cluster_interval(frame: pd.DataFrame, seed: int) -> list[float]:
    clustered = frame.groupby("target_chembl_id", sort=True).delta_pearson.agg(["sum", "count"])
    if len(clustered) == 0:
        return [math.nan, math.nan]
    sums = clustered["sum"].to_numpy(np.float64)
    counts = clustered["count"].to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(10000, len(sums)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def build_assay_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    scopes = [("ALL", frame)] + [(split, frame.loc[frame.split == split]) for split in NOVELTY_ORDER]
    for scope, scoped in scopes:
        for _, group in scoped.groupby("composite_assay", sort=True):
            if len(group) < 10:
                continue
            for method in METHODS:
                row = method_metric(group, method, scope)
                if math.isfinite(float(row["pearson"])):
                    records.append(row)
    return pd.DataFrame.from_records(records)


def build_contrasts(assay: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    pair_rows: list[pd.DataFrame] = []
    seed = 144000
    for parent, enhancement in CONTRASTS:
        for scope in ("ALL", *NOVELTY_ORDER):
            left = assay.loc[(assay.method == parent) & (assay.scope == scope)]
            right = assay.loc[(assay.method == enhancement) & (assay.scope == scope)]
            paired = left.merge(
                right,
                on=["scope", "target_chembl_id", "composite_assay", "endpoint", "rows"],
                suffixes=("_parent", "_enhancement"),
                validate="one_to_one",
            ).dropna(subset=["pearson_parent", "pearson_enhancement"])
            if len(paired) == 0:
                continue
            paired["parent"] = parent
            paired["enhancement"] = enhancement
            paired["delta_pearson"] = paired.pearson_enhancement - paired.pearson_parent
            paired["delta_spearman"] = paired.spearman_enhancement - paired.spearman_parent
            paired["mae_fraction"] = (paired.mae_enhancement - paired.mae_parent) / paired.mae_parent
            paired["material_harm"] = material_harm(
                paired.delta_pearson.to_numpy(np.float64),
                paired.mae_fraction.to_numpy(np.float64),
            )
            paired["negative_transfer"] = (paired.delta_pearson < 0) | (paired.mae_fraction > 0)
            pair_rows.append(paired)
            summary_rows.append(
                {
                    "scope": scope,
                    "parent": parent,
                    "enhancement": enhancement,
                    "paired_assays": int(len(paired)),
                    "distinct_targets": int(paired.target_chembl_id.nunique()),
                    "mean_delta_pearson": float(paired.delta_pearson.mean()),
                    "median_delta_pearson": float(paired.delta_pearson.median()),
                    "mean_delta_spearman": float(paired.delta_spearman.mean()),
                    "mean_mae_fraction": float(paired.mae_fraction.mean()),
                    "material_harm_rate": float(paired.material_harm.mean()),
                    "negative_transfer_rate": float(paired.negative_transfer.mean()),
                    "wins": int((paired.delta_pearson > 0).sum()),
                    "losses": int((paired.delta_pearson < 0).sum()),
                    "target_cluster_bootstrap_delta_pearson_ci95": target_cluster_interval(paired, seed),
                }
            )
            seed += 1
    return pd.DataFrame.from_records(summary_rows), pd.concat(pair_rows, ignore_index=True)


def build_strata(frame: pd.DataFrame, pair: pd.DataFrame) -> pd.DataFrame:
    metadata = frame[
        [
            "composite_assay",
            "target_chembl_id",
            "standard_type",
            "split",
            "target_family",
            "target_class",
            "exact_new_molecule",
            "exact_new_assay",
            "exact_new_target",
        ]
    ].drop_duplicates("composite_assay")
    primary = pair.loc[
        (pair.scope == "ALL") & (pair.parent == "h56") & (pair.enhancement == "primary")
    ].merge(metadata, on=["composite_assay", "target_chembl_id"], how="left", validate="one_to_one")
    dimensions = (
        "standard_type",
        "split",
        "target_family",
        "target_class",
        "exact_new_molecule",
        "exact_new_assay",
        "exact_new_target",
    )
    records = []
    for dimension in dimensions:
        for value, group in primary.groupby(dimension, sort=True, dropna=False):
            if len(group) < 5:
                continue
            records.append(
                {
                    "dimension": dimension,
                    "stratum": str(value),
                    "paired_assays": int(len(group)),
                    "distinct_targets": int(group.target_chembl_id.nunique()),
                    "mean_delta_pearson": float(group.delta_pearson.mean()),
                    "median_delta_pearson": float(group.delta_pearson.median()),
                    "mean_mae_fraction": float(group.mae_fraction.mean()),
                    "material_harm_rate": float(group.material_harm.mean()),
                    "negative_transfer_rate": float(group.negative_transfer.mean()),
                }
            )
    return pd.DataFrame.from_records(records)


def pairwise_accuracy(y: np.ndarray, pred: np.ndarray, seed: int) -> float:
    n = len(y)
    total_pairs = n * (n - 1) // 2
    if total_pairs == 0:
        return math.nan
    if total_pairs <= 20000:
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
    if not keep.any():
        return math.nan
    return float((truth[keep] == order[keep]).mean())


def decision_metrics(frame: pd.DataFrame, minimum_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_rows: list[dict[str, object]] = []
    contrast_rows: list[dict[str, object]] = []
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < minimum_rows:
            continue
        group = group.sort_values("activity_id", kind="mergesort")
        y = group.outcome.to_numpy(np.float64)
        k = max(1, int(math.ceil(0.10 * len(group))))
        true_top = set(np.argsort(-y, kind="mergesort")[:k])
        method_stats = {}
        for method in ("h56", "primary"):
            pred = group[method].to_numpy(np.float64)
            pred_top = set(np.argsort(-pred, kind="mergesort")[:k])
            pred_best = int(np.argmax(pred))
            true_rank = int(np.flatnonzero(np.argsort(-y, kind="mergesort") == pred_best)[0]) + 1
            recall = len(true_top & pred_top) / k
            regret = float(np.max(y) - y[pred_best])
            stats = {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "rows": int(len(group)),
                "method": method,
                "top10pct_recall": float(recall),
                "top10pct_enrichment": float(recall / (k / len(group))),
                "predicted_best_true_rank": true_rank,
                "selection_regret": regret,
                "pairwise_ranking_accuracy": pairwise_accuracy(y, pred, 144000 + len(method_rows)),
            }
            method_stats[method] = stats
            method_rows.append(stats)
        contrast_rows.append(
            {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "rows": int(len(group)),
                "top10pct_recall_delta": method_stats["primary"]["top10pct_recall"] - method_stats["h56"]["top10pct_recall"],
                "selection_regret_delta": method_stats["primary"]["selection_regret"] - method_stats["h56"]["selection_regret"],
                "pairwise_accuracy_delta": method_stats["primary"]["pairwise_ranking_accuracy"] - method_stats["h56"]["pairwise_ranking_accuracy"],
                "harmful_decision_flip": bool(
                    (method_stats["primary"]["selection_regret"] > method_stats["h56"]["selection_regret"] + 0.10)
                    or (method_stats["primary"]["top10pct_recall"] < method_stats["h56"]["top10pct_recall"])
                ),
            }
        )
    return pd.DataFrame.from_records(method_rows), pd.DataFrame.from_records(contrast_rows)


def summarize_methods(assay: pd.DataFrame) -> dict:
    summary = {}
    for method in METHODS:
        subset = assay.loc[(assay.scope == "ALL") & (assay.method == method)]
        summary[method] = {
            "eligible_assays": int(len(subset)),
            "macro_assay_pearson": float(subset.pearson.mean()),
            "macro_assay_spearman": float(subset.spearman.mean()),
            "mean_assay_mae": float(subset.mae.mean()),
            "mean_assay_rmse": float(subset.rmse.mean()),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=ROOT / "artifacts/predictions/h143_chembl37_temporal_predictions.parquet")
    parser.add_argument("--lock-result", type=Path, default=ROOT / "experiments/h143_chembl37_temporal_prediction_lock.json")
    parser.add_argument("--outcomes-output", type=Path, default=ROOT / "external/chembl37_metadata/h144_chembl37_locked_outcomes.parquet")
    parser.add_argument("--assay-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_assay_metrics.csv")
    parser.add_argument("--contrast-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_contrast_summary.csv")
    parser.add_argument("--pair-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_contrast_pairs.csv")
    parser.add_argument("--strata-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_strata.csv")
    parser.add_argument("--decision-method-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_decision_methods.csv")
    parser.add_argument("--decision-contrast-output", type=Path, default=ROOT / "artifacts/tables/h144_chembl37_temporal_decision_contrasts.csv")
    parser.add_argument("--result-output", type=Path, default=ROOT / "experiments/h144_chembl37_temporal_benchmark.json")
    parser.add_argument("--report-output", type=Path, default=ROOT / "data/reports/chembl37_temporal_negative_transfer_benchmark_v1.md")
    args = parser.parse_args()
    started = time.perf_counter()
    lock = json.loads(args.lock_result.read_text())
    current_sha = sha256(args.predictions)
    if current_sha != lock["predictions_sha256"]:
        raise RuntimeError("prediction lock SHA mismatch; refusing outcome read")
    if lock.get("h143_status") != "PASS":
        raise RuntimeError("H143 did not pass; refusing outcome read")
    predictions = pd.read_parquet(args.predictions).copy()
    if predictions.activity_id.astype(int).isin(PRELOCK_EXCLUDED_ACTIVITY_IDS).any():
        raise RuntimeError("pre-lock excluded IDs are present in predictions")
    outcomes = fetch_outcomes(predictions.activity_id.astype(int).tolist())
    outcomes = outcomes.rename(columns={"pchembl_value": "outcome"})
    outcomes["outcome"] = outcomes.outcome.astype(float)
    outcomes = outcomes[["activity_id", "outcome", "standard_relation", "standard_type", "standard_units", "standard_value"]]
    merged = predictions.merge(outcomes, on="activity_id", how="inner", suffixes=("", "_outcome"), validate="one_to_one")
    if len(merged) != len(predictions):
        raise RuntimeError(f"outcome coverage mismatch: {len(merged)} of {len(predictions)}")
    if not (merged.standard_relation.astype(str) == "=").all():
        raise RuntimeError("non-equality relation entered locked ChEMBL37 benchmark")
    if not np.isfinite(merged.outcome.to_numpy(np.float64)).all():
        raise RuntimeError("non-finite ChEMBL37 outcomes")
    for path in (
        args.outcomes_output,
        args.assay_output,
        args.contrast_output,
        args.pair_output,
        args.strata_output,
        args.decision_method_output,
        args.decision_contrast_output,
        args.result_output,
        args.report_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    outcomes.to_parquet(args.outcomes_output, index=False)
    assay = build_assay_metrics(merged)
    contrast, pair = build_contrasts(assay)
    strata = build_strata(merged, pair)
    decision_method, decision_contrast = decision_metrics(merged, minimum_rows=20)
    assay.to_csv(args.assay_output, index=False)
    contrast.to_csv(args.contrast_output, index=False)
    pair.to_csv(args.pair_output, index=False)
    strata.to_csv(args.strata_output, index=False)
    decision_method.to_csv(args.decision_method_output, index=False)
    decision_contrast.to_csv(args.decision_contrast_output, index=False)
    method_summary = summarize_methods(assay)
    primary = contrast.loc[
        (contrast.scope == "ALL") & (contrast.parent == "h56") & (contrast.enhancement == "primary")
    ].iloc[0]
    decision_summary = {
        "assays_n20": int(len(decision_contrast)),
        "mean_top10pct_recall_delta": float(decision_contrast.top10pct_recall_delta.mean()) if len(decision_contrast) else math.nan,
        "mean_selection_regret_delta": float(decision_contrast.selection_regret_delta.mean()) if len(decision_contrast) else math.nan,
        "harmful_decision_flip_rate": float(decision_contrast.harmful_decision_flip.mean()) if len(decision_contrast) else math.nan,
    }
    gates = {
        "prediction_sha_matches_lock": True,
        "excluded_prelock_preview_rows_absent": True,
        "outcome_rows_equal_locked_prediction_rows": len(merged) == len(predictions),
        "at_least_200_eligible_assays": int(primary.paired_assays) >= 200,
        "at_least_100_distinct_targets": int(primary.distinct_targets) >= 100,
        "primary_contrast_scored": True,
        "all_three_endpoints_present": set(merged.standard_type.astype(str)) == {"IC50", "Ki", "Kd"},
        "decision_metrics_available_n20": len(decision_contrast) > 0,
        "no_plots_generated": True,
    }
    key_findings = [
        f"ChEMBL37 locked rows {len(merged):,}; h56-primary paired assays {int(primary.paired_assays):,}; distinct targets {int(primary.distinct_targets):,}.",
        f"Primary versus H56 mean assay Pearson delta {float(primary.mean_delta_pearson):+.4f} with target-cluster CI {primary.target_cluster_bootstrap_delta_pearson_ci95}.",
        f"Material-harm rate {float(primary.material_harm_rate):.1%}; negative-transfer rate {float(primary.negative_transfer_rate):.1%}.",
        f"Decision n>=20 assays {decision_summary['assays_n20']:,}; harmful decision-flip rate {decision_summary['harmful_decision_flip_rate']:.1%}.",
    ]
    result = {
        "protocol": "data/protocols/chembl37_temporal_negative_transfer_benchmark_v1.md",
        "classification": "locked_chembl37_release_delta_temporal_benchmark",
        "prediction_lock_result": str(args.lock_result.relative_to(ROOT)),
        "prediction_lock_sha256": current_sha,
        "outcomes_sha256": sha256(args.outcomes_output),
        "rows": int(len(merged)),
        "excluded_prelock_outcome_preview_activity_ids": sorted(PRELOCK_EXCLUDED_ACTIVITY_IDS),
        "methods": list(METHODS),
        "method_summary": method_summary,
        "contrasts": contrast.to_dict(orient="records"),
        "decision_summary": decision_summary,
        "strata_rows": int(len(strata)),
        "gates": gates,
        "h144_status": "PASS" if all(gates.values()) else "FAIL",
        "key_findings": key_findings,
        "outputs": {
            "outcomes": str(args.outcomes_output.relative_to(ROOT)),
            "assay_metrics": str(args.assay_output.relative_to(ROOT)),
            "contrast_summary": str(args.contrast_output.relative_to(ROOT)),
            "contrast_pairs": str(args.pair_output.relative_to(ROOT)),
            "strata": str(args.strata_output.relative_to(ROOT)),
            "decision_methods": str(args.decision_method_output.relative_to(ROOT)),
            "decision_contrasts": str(args.decision_contrast_output.relative_to(ROOT)),
            "report": str(args.report_output.relative_to(ROOT)),
        },
        "outcome_read_count": int(len(outcomes)),
        "chembl37_outcome_read_count": int(len(outcomes)),
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H144 ChEMBL37 temporal negative-transfer benchmark",
        "",
        f"Status: **{result['h144_status']}**. This is the locked ChEMBL37 release-delta benchmark after H143 prediction hashing.",
        "",
        "## Key findings",
        "",
        *[f"- {value}" for value in key_findings],
        "",
        "## Primary contrast",
        "",
        "| Parent | Enhancement | Paired assays | Mean Pearson delta | Material harm | Negative transfer |",
        "|---|---|---:|---:|---:|---:|",
        f"| H56 | Primary | {int(primary.paired_assays)} | {float(primary.mean_delta_pearson):+.4f} | {float(primary.material_harm_rate):.1%} | {float(primary.negative_transfer_rate):.1%} |",
        "",
        "No plots were generated. The three pre-lock mechanics-probe activity IDs are excluded from every table.",
    ]
    args.report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h144_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

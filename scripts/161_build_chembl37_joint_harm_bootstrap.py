#!/usr/bin/env python3
"""Post-prediction joint material-harm bootstrap for locked ChEMBL37 data.

This script never trains, selects, or refits a predictor.  It joins the
already locked prediction file with the archived outcome file, estimates
within-assay joint harm probabilities for the prespecified parent-to-primary
contrast, and summarizes the results with target-cluster bootstrap intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "artifacts/predictions/h143_chembl37_temporal_predictions.parquet"
OUTCOMES = ROOT / "external/chembl37_metadata/h144_chembl37_locked_outcomes.parquet"
ASSAY_OUTPUT = ROOT / "artifacts/tables/h161_chembl37_joint_bootstrap_harm.csv"
SUMMARY_OUTPUT = ROOT / "artifacts/tables/h161_chembl37_joint_bootstrap_summary.csv"
RESULT_OUTPUT = ROOT / "experiments/h161_chembl37_joint_harm_bootstrap.json"
KEY = "activity_id"
SIZE_FLOORS = (10, 15, 20, 30)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else math.nan


def bootstrap_assay(group: pd.DataFrame, draws: int, rng: np.random.Generator) -> dict[str, object]:
    outcome = group.outcome.to_numpy(float)
    parent = group.h56.to_numpy(float)
    primary = group.primary.to_numpy(float)
    sampled = rng.integers(0, len(group), size=(draws, len(group)))
    outcome_draw = outcome[sampled]
    parent_draw = parent[sampled]
    primary_draw = primary[sampled]
    outcome_centered = outcome_draw - outcome_draw.mean(axis=1, keepdims=True)
    parent_centered = parent_draw - parent_draw.mean(axis=1, keepdims=True)
    primary_centered = primary_draw - primary_draw.mean(axis=1, keepdims=True)
    parent_corr = (parent_centered * outcome_centered).sum(axis=1) / np.sqrt(
        np.maximum((parent_centered**2).sum(axis=1) * (outcome_centered**2).sum(axis=1), 1e-12)
    )
    primary_corr = (primary_centered * outcome_centered).sum(axis=1) / np.sqrt(
        np.maximum((primary_centered**2).sum(axis=1) * (outcome_centered**2).sum(axis=1), 1e-12)
    )
    delta = primary_corr - parent_corr
    parent_mae = np.abs(parent_draw - outcome_draw).mean(axis=1)
    mae_fraction = (np.abs(primary_draw - outcome_draw).mean(axis=1) - parent_mae) / np.maximum(parent_mae, 1e-12)
    p_delta = float(np.mean(delta < -0.02))
    p_mae = float(np.mean(mae_fraction > 0.02))
    p_joint = float(np.mean((delta < -0.02) | (mae_fraction > 0.02)))
    evidence = "high-confidence harm" if p_joint >= 0.90 else "potential harm" if p_joint >= 0.50 else "low-evidence harm"
    observed_parent_mae = float(np.abs(parent - outcome).mean())
    observed_primary_mae = float(np.abs(primary - outcome).mean())
    observed_delta = correlation(primary, outcome) - correlation(parent, outcome)
    observed_mae_fraction = (observed_primary_mae - observed_parent_mae) / observed_parent_mae
    return {
        "target_chembl_id": str(group.target_chembl_id.iloc[0]),
        "composite_assay": str(group.composite_assay.iloc[0]),
        "endpoint": str(group.standard_type.iloc[0]),
        "rows": int(len(group)),
        "delta_pearson": observed_delta,
        "mae_fraction": observed_mae_fraction,
        "observed_material_harm": bool((observed_delta < -0.02) or (observed_mae_fraction > 0.02)),
        "p_delta_pearson_lt_minus_0p02": p_delta,
        "p_mae_fraction_gt_0p02": p_mae,
        "p_joint_material_harm": p_joint,
        "harm_evidence_class": evidence,
        "delta_pearson_ci95_low": float(np.quantile(delta, 0.025)),
        "delta_pearson_ci95_high": float(np.quantile(delta, 0.975)),
        "mae_fraction_ci95_low": float(np.quantile(mae_fraction, 0.025)),
        "mae_fraction_ci95_high": float(np.quantile(mae_fraction, 0.975)),
    }


def target_cluster_interval(frame: pd.DataFrame, column: str, draws: int, seed: int) -> tuple[float, float]:
    clustered = frame.groupby("target_chembl_id", sort=True)[column].agg(["sum", "count"])
    sums = clustered["sum"].to_numpy(float)
    counts = clustered["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(clustered), size=(draws, len(clustered)))
    values = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize(frame: pd.DataFrame, cluster_draws: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for offset, floor in enumerate(SIZE_FLOORS):
        subset = frame.loc[frame.rows >= floor].copy()
        if subset.empty:
            continue
        subset["high_confidence_harm"] = (subset.harm_evidence_class == "high-confidence harm").astype(float)
        subset["potential_harm"] = (subset.harm_evidence_class == "potential harm").astype(float)
        subset["low_evidence_harm"] = (subset.harm_evidence_class == "low-evidence harm").astype(float)
        summary: dict[str, object] = {
            "minimum_rows": floor,
            "assays": int(len(subset)),
            "targets": int(subset.target_chembl_id.nunique()),
            "mean_delta_pearson": float(subset.delta_pearson.mean()),
            "mean_mae_fraction": float(subset.mae_fraction.mean()),
            "observed_material_harm_rate": float(subset.observed_material_harm.mean()),
            "mean_joint_harm_probability": float(subset.p_joint_material_harm.mean()),
            "high_confidence_harm_assays": int((subset.harm_evidence_class == "high-confidence harm").sum()),
            "potential_harm_assays": int((subset.harm_evidence_class == "potential harm").sum()),
            "low_evidence_harm_assays": int((subset.harm_evidence_class == "low-evidence harm").sum()),
        }
        for index, column in enumerate(("delta_pearson", "observed_material_harm", "high_confidence_harm", "p_joint_material_harm")):
            low, high = target_cluster_interval(subset, column, cluster_draws, 161000 + 10 * offset + index)
            summary[f"{column}_target_cluster_ci95_low"] = low
            summary[f"{column}_target_cluster_ci95_high"] = high
        rows.append(summary)
    return pd.DataFrame.from_records(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--cluster-draws", type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 500 or args.cluster_draws < 1000:
        raise ValueError("use at least 500 within-assay and 1,000 target-cluster draws")
    if any(path.exists() for path in (ASSAY_OUTPUT, SUMMARY_OUTPUT, RESULT_OUTPUT)):
        raise RuntimeError("H161 outputs already exist; refusing to overwrite")
    started = time.perf_counter()
    predictions = pd.read_parquet(PREDICTIONS)
    outcomes = pd.read_parquet(OUTCOMES)[[KEY, "outcome"]]
    if predictions[KEY].duplicated().any() or outcomes[KEY].duplicated().any():
        raise RuntimeError("locked ChEMBL37 files must have unique activity identifiers")
    ledger = predictions.merge(outcomes, on=KEY, how="inner", validate="one_to_one")
    required = {"target_chembl_id", "composite_assay", "standard_type", "h56", "primary", "outcome"}
    missing = required - set(ledger.columns)
    if missing or len(ledger) != len(predictions) or not np.isfinite(ledger[["h56", "primary", "outcome"]].to_numpy(float)).all():
        raise RuntimeError(f"locked ledger integrity check failed; missing={sorted(missing)}")
    rng = np.random.default_rng(161)
    records = [bootstrap_assay(group, args.draws, rng) for _, group in ledger.groupby("composite_assay", sort=True) if len(group) >= 10]
    assay = pd.DataFrame.from_records(records).sort_values("composite_assay", kind="mergesort").reset_index(drop=True)
    if len(assay) != 525 or assay.composite_assay.duplicated().any():
        raise RuntimeError(f"expected 525 unique eligible assays, found {len(assay)}")
    summary = summarize(assay, args.cluster_draws)
    ASSAY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    assay.to_csv(ASSAY_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)
    result = {
        "classification": "post_prediction_locked_chembl37_joint_material_harm_bootstrap",
        "prediction_file": str(PREDICTIONS.relative_to(ROOT)),
        "prediction_sha256": sha256(PREDICTIONS),
        "outcome_file": str(OUTCOMES.relative_to(ROOT)),
        "outcome_sha256": sha256(OUTCOMES),
        "rows": int(len(ledger)),
        "eligible_assays": int(len(assay)),
        "targets": int(assay.target_chembl_id.nunique()),
        "within_assay_bootstrap_draws": args.draws,
        "target_cluster_bootstrap_draws": args.cluster_draws,
        "harm_rule": "delta Pearson < -0.02 or relative MAE change > 0.02",
        "harm_classes": {str(name): int(value) for name, value in assay.harm_evidence_class.value_counts().items()},
        "summary": summary.to_dict(orient="records"),
        "gates": {"no_training_or_hyperparameter_selection": True, "locked_row_join_complete": len(ledger) == len(predictions), "525_eligible_assays": len(assay) == 525, "no_plots_generated": True},
        "outputs": {"assay_bootstrap": str(ASSAY_OUTPUT.relative_to(ROOT)), "summary": str(SUMMARY_OUTPUT.relative_to(ROOT))},
        "wall_time_seconds": time.perf_counter() - started,
    }
    RESULT_OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

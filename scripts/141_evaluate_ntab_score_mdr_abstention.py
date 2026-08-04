#!/usr/bin/env python3
"""H85 target-disjoint SCoRE-MDR abstention smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
TIERS = ("sim_0.00_0.35", "sim_0.35_0.50", "sim_0.50_0.70", "sim_0.70_1.00", "sim_1.00")
ENDPOINTS = ("IC50", "Ki", "Kd")
ALPHA = 0.10
RISK_SCALE = 3.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_role(target: str) -> str:
    bucket = int(hashlib.sha256(str(target).encode()).hexdigest()[:8], 16) % 10
    if bucket <= 3:
        return "risk_fit"
    if bucket <= 6:
        return "calibration"
    return "pseudo_test"


def normalized_tier(value: str) -> str:
    return str(value).removeprefix("val_").removeprefix("test_")


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    seeds = frame[["full_seed42", "full_seed43", "full_seed44"]].to_numpy(np.float64)
    output = pd.DataFrame(
        {
            "similarity": frame.max_sim_pre_2022.to_numpy(np.float64),
            "log_target_support": np.log1p(frame.target_support.to_numpy(np.float64)),
            "full_seed42": seeds[:, 0],
            "full_seed43": seeds[:, 1],
            "full_seed44": seeds[:, 2],
            "full_seed_mean": frame.full_seed_mean.to_numpy(np.float64),
            "seed_std": np.std(seeds, axis=1),
            "h56": frame.h56.to_numpy(np.float64),
            "primary": frame.primary.to_numpy(np.float64),
            "full_mean_h56_disagreement": np.abs(frame.full_seed_mean - frame.h56).to_numpy(np.float64),
            "primary_h56_disagreement": np.abs(frame.primary - frame.h56).to_numpy(np.float64),
        }
    )
    tier = frame.split.map(normalized_tier)
    for value in TIERS:
        output[f"tier_{value}"] = (tier == value).astype(np.float64)
    for value in ENDPOINTS:
        output[f"endpoint_{value}"] = (frame.standard_type == value).astype(np.float64)
    if not np.isfinite(output.to_numpy(np.float64)).all():
        raise RuntimeError("H85 contains non-finite outcome-free features")
    return output


def score_mdr(
    calibration_score: np.ndarray,
    calibration_risk: np.ndarray,
    test_score: np.ndarray,
    calibration_weight: np.ndarray | None = None,
    test_weight: np.ndarray | None = None,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    calibration_score = np.asarray(calibration_score, dtype=np.float64)
    calibration_risk = np.asarray(calibration_risk, dtype=np.float64)
    test_score = np.asarray(test_score, dtype=np.float64)
    if calibration_weight is None:
        calibration_weight = np.ones(len(calibration_score), dtype=np.float64)
    if test_weight is None:
        test_weight = np.ones(len(test_score), dtype=np.float64)
    calibration_weight = np.asarray(calibration_weight, dtype=np.float64)
    test_weight = np.asarray(test_weight, dtype=np.float64)
    order = np.argsort(calibration_score, kind="mergesort")
    sorted_score = calibration_score[order]
    cumulative = np.cumsum(calibration_weight[order] * calibration_risk[order])
    positions = np.searchsorted(sorted_score, test_score, side="right")
    prior_risk = np.where(positions > 0, cumulative[np.maximum(positions - 1, 0)], 0.0)
    ratio = (test_weight + prior_risk) / (test_weight + np.sum(calibration_weight))
    return ratio <= alpha, ratio


def add_outcomes(metadata: pd.DataFrame, outcome_table: pd.DataFrame) -> pd.DataFrame:
    output = metadata.merge(outcome_table, on=KEYS, how="left", validate="one_to_one")
    if len(output) != len(metadata) or output.outcome.isna().any():
        raise RuntimeError("H85 outcome join changed row coverage")
    output["absolute_error"] = np.abs(output.primary - output.outcome)
    output["risk"] = np.minimum(output.absolute_error / RISK_SCALE, 1.0)
    return output


def arm_metrics(frame: pd.DataFrame, decision: str, weight: str | None = None) -> dict[str, object]:
    selected = frame[decision].to_numpy(bool)
    if not selected.any():
        return {
            "selected_rows": 0,
            "coverage": 0.0,
            "realized_mdr": 0.0,
            "weighted_realized_mdr": 0.0,
            "selected_mae": None,
            "all_rows_mae": float(frame.absolute_error.mean()),
            "selected_mae_reduction": None,
            "selected_novelty_tiers": [],
            "selected_endpoints": [],
        }
    weights = np.ones(len(frame), dtype=np.float64) if weight is None else frame[weight].to_numpy(np.float64)
    selected_mae = float(frame.loc[selected, "absolute_error"].mean())
    all_mae = float(frame.absolute_error.mean())
    return {
        "selected_rows": int(selected.sum()),
        "coverage": float(selected.mean()),
        "realized_mdr": float(np.mean(frame.risk.to_numpy(np.float64) * selected)),
        "weighted_realized_mdr": float(np.sum(weights * frame.risk.to_numpy(np.float64) * selected) / np.sum(weights)),
        "selected_mean_normalized_risk": float(frame.loc[selected, "risk"].mean()),
        "selected_mae": selected_mae,
        "all_rows_mae": all_mae,
        "selected_mae_reduction": 1.0 - selected_mae / all_mae,
        "selected_novelty_tiers": sorted(set(frame.loc[selected, "split"].map(normalized_tier))),
        "selected_endpoints": sorted(set(frame.loc[selected, "standard_type"].astype(str))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-ledger", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    metadata_columns = KEYS + [
        "max_sim_pre_2022",
        "target_support",
        "full_seed42",
        "full_seed43",
        "full_seed44",
        "h56",
        "full_seed_mean",
        "primary",
    ]
    metadata = pd.read_parquet(args.validation_ledger, columns=metadata_columns)
    if len(metadata) != 22302 or metadata.duplicated(KEYS).any():
        raise RuntimeError("H85 requires exact unique H81 validation rows")
    metadata["role"] = metadata.target_chembl_id.map(target_role)
    capacity = {}
    for role, group in metadata.groupby("role", sort=True):
        capacity[role] = {
            "targets": int(group.target_chembl_id.nunique()),
            "rows": int(len(group)),
            "novelty_tiers": sorted(set(group.split.map(normalized_tier))),
            "endpoints": sorted(set(group.standard_type.astype(str))),
        }
    capacity_pass = all(
        capacity[role]["targets"] >= 60
        and capacity[role]["rows"] >= 4000
        and set(capacity[role]["novelty_tiers"]) == set(TIERS)
        and len(capacity[role]["endpoints"]) >= 2
        for role in ("risk_fit", "calibration", "pseudo_test")
    )
    if not capacity_pass:
        raise RuntimeError(f"H85 target-role capacity failed before outcome access: {capacity}")

    features = feature_frame(metadata)
    non_test_targets = metadata.loc[metadata.role != "pseudo_test", "target_chembl_id"].astype(str).unique().tolist()
    outcome_train = pq.read_table(
        args.validation_ledger,
        columns=KEYS + ["outcome"],
        filters=[("target_chembl_id", "in", non_test_targets)],
    ).to_pandas()
    training = add_outcomes(metadata.loc[metadata.role != "pseudo_test"].copy(), outcome_train)
    fit_indices = metadata.index[metadata.role == "risk_fit"].to_numpy(np.int64)
    calibration_indices = metadata.index[metadata.role == "calibration"].to_numpy(np.int64)
    test_indices = metadata.index[metadata.role == "pseudo_test"].to_numpy(np.int64)
    fit_rows = training.loc[training.role == "risk_fit"]
    calibration_rows = training.loc[training.role == "calibration"]

    risk_model = ExtraTreesRegressor(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=20,
        max_features=0.8,
        random_state=20260719,
        n_jobs=64,
    )
    risk_model.fit(features.iloc[fit_indices], fit_rows.risk.to_numpy(np.float64))
    score = np.clip(risk_model.predict(features), 0.0, 1.0)

    shift_indices = np.concatenate([calibration_indices, test_indices])
    shift_label = np.concatenate([np.zeros(len(calibration_indices)), np.ones(len(test_indices))])
    shift_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=20260719),
    )
    shift_model.fit(features.iloc[shift_indices], shift_label)
    probability = np.clip(shift_model.predict_proba(features.iloc[shift_indices])[:, 1], 1e-5, 1 - 1e-5)
    prior_correction = len(calibration_indices) / len(test_indices)
    weights = np.clip(probability / (1.0 - probability) * prior_correction, 0.1, 10.0)
    calibration_weight = weights[: len(calibration_indices)]
    test_weight = weights[len(calibration_indices) :]
    normalization = float(np.mean(calibration_weight))
    calibration_weight /= normalization
    test_weight /= normalization

    unweighted, unweighted_ratio = score_mdr(
        score[calibration_indices],
        calibration_rows.risk.to_numpy(np.float64),
        score[test_indices],
    )
    weighted, weighted_ratio = score_mdr(
        score[calibration_indices],
        calibration_rows.risk.to_numpy(np.float64),
        score[test_indices],
        calibration_weight,
        test_weight,
    )
    naive = np.zeros(len(test_indices), dtype=bool)
    matched = int(weighted.sum())
    if matched:
        naive[np.argsort(score[test_indices], kind="mergesort")[:matched]] = True
    selection = metadata.iloc[test_indices][KEYS + ["role"]].copy()
    selection["risk_score"] = score[test_indices]
    selection["covariate_weight"] = test_weight
    selection["score_mdr_unweighted_ratio"] = unweighted_ratio
    selection["score_mdr_weighted_ratio"] = weighted_ratio
    selection["deploy_unweighted"] = unweighted
    selection["deploy_weighted"] = weighted
    selection["deploy_naive_matched"] = naive
    args.selection_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    selection.to_parquet(args.selection_output, index=False)
    selection_hash = sha256(args.selection_output)

    # Pseudo-test outcomes are projected only after all decisions are materialized and hashed.
    test_targets = metadata.loc[metadata.role == "pseudo_test", "target_chembl_id"].astype(str).unique().tolist()
    outcome_test = pq.read_table(
        args.validation_ledger,
        columns=KEYS + ["outcome"],
        filters=[("target_chembl_id", "in", test_targets)],
    ).to_pandas()
    scored = add_outcomes(metadata.iloc[test_indices].copy(), outcome_test)
    for column in (
        "risk_score",
        "covariate_weight",
        "score_mdr_unweighted_ratio",
        "score_mdr_weighted_ratio",
        "deploy_unweighted",
        "deploy_weighted",
        "deploy_naive_matched",
    ):
        scored[column] = selection[column].to_numpy()
    arms = {
        "score_mdr_unweighted": arm_metrics(scored, "deploy_unweighted"),
        "score_mdr_weighted_plugin": arm_metrics(scored, "deploy_weighted", "covariate_weight"),
        "naive_lowest_score_matched": arm_metrics(scored, "deploy_naive_matched"),
    }
    weighted_metrics = arms["score_mdr_weighted_plugin"]
    score_spearman = float(pd.Series(scored.risk_score).rank().corr(pd.Series(scored.absolute_error).rank()))
    gates = {
        "weighted_coverage_at_least_20pct": weighted_metrics["coverage"] >= 0.20,
        "weighted_realized_mdr_at_most_alpha": weighted_metrics["realized_mdr"] <= ALPHA,
        "weighted_selected_mae_reduction_at_least_20pct": weighted_metrics["selected_mae_reduction"] is not None and weighted_metrics["selected_mae_reduction"] >= 0.20,
        "weighted_retains_five_novelty_tiers": set(weighted_metrics["selected_novelty_tiers"]) == set(TIERS),
        "weighted_retains_at_least_two_endpoints": len(weighted_metrics["selected_endpoints"]) >= 2,
    }
    result = {
        "protocol": "data/protocols/bib_ntab_score_mdr_abstention_v1.md",
        "classification": "opened_validation_target_disjoint_score_mdr_smoke",
        "alpha": ALPHA,
        "risk": "min(abs(primary-outcome)/3,1)",
        "capacity": capacity,
        "capacity_pass_before_outcome_access": capacity_pass,
        "feature_columns": list(features.columns),
        "arms": arms,
        "risk_score_pseudo_test_spearman_absolute_error": score_spearman,
        "covariate_weight_summary": {
            "calibration_min": float(np.min(calibration_weight)),
            "calibration_median": float(np.median(calibration_weight)),
            "calibration_max": float(np.max(calibration_weight)),
            "pseudo_test_min": float(np.min(test_weight)),
            "pseudo_test_median": float(np.median(test_weight)),
            "pseudo_test_max": float(np.max(test_weight)),
        },
        "selection_output": str(args.selection_output),
        "selection_sha256_before_pseudo_test_outcome_read": selection_hash,
        "pseudo_test_outcome_read_after_selection_materialization": True,
        "gates": gates,
        "h85_status": "PASS" if all(gates.values()) else "FAIL",
        "opened_temporal_test_transport_authorized": bool(all(gates.values())),
        "opened_test_outcome_read_count": 0,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "key_findings": [
            f"Weighted SCoRE-MDR deploys {weighted_metrics['coverage']:.1%} of target-disjoint pseudo-test rows.",
            f"Realized MDR is {weighted_metrics['realized_mdr']:.4f} at alpha {ALPHA:.2f}.",
            f"Selected MAE is {weighted_metrics['selected_mae']:.4f} versus {weighted_metrics['all_rows_mae']:.4f} on all pseudo-test rows.",
            f"Risk-score Spearman with absolute error is {score_spearman:.4f} (diagnostic).",
        ],
        "suggested_next_experiments": [
            "If every gate passes, preregister one unchanged temporal NTAB test transport with no score/alpha/weight tuning.",
            "If any gate fails, retain SCoRE as a methodological control and close individual-risk abstention.",
        ],
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H85 BIB SCoRE-MDR abstention smoke",
        "",
        f"Status: **{result['h85_status']}**. Temporal opened-test transport authorized: **{result['opened_temporal_test_transport_authorized']}**.",
        "",
        "## Key findings",
        "",
        *[f"- {value}" for value in result["key_findings"]],
        "",
        "## Gates",
        "",
        *[f"- {name}: {value}" for name, value in gates.items()],
        "",
        "## Suggested next experiments",
        "",
        *[f"- {value}" for value in result["suggested_next_experiments"]],
        "",
        "The plug-in weighted arm is empirical/asymptotic evidence, not an exact finite-sample guarantee. No plots were generated; opened temporal-test and ChEMBL37 outcomes were not read.",
    ]
    args.report_output.write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h85_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

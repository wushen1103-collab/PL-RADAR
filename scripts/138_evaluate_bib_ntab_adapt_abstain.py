#!/usr/bin/env python3
"""H82 target-disjoint adapt-or-abstain certificate and opened-test smoke."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


KEYS = [
    "target_chembl_id",
    "assay_chembl_id",
    "ligand_chembl_id",
    "standard_type",
    "split",
]
ACTIONS = ("full_seed_mean", "primary")
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50)
TIERS = ("sim_0.00_0.35", "sim_0.35_0.50", "sim_0.50_0.70", "sim_0.70_1.00", "sim_1.00")
ENDPOINTS = ("IC50", "Ki", "Kd")
HARD = "sim_0.00_0.35"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_tier(value: str) -> str:
    value = str(value)
    return value.removeprefix("val_").removeprefix("test_")


def corr(prediction: np.ndarray, outcome: np.ndarray) -> float:
    if len(prediction) < 2 or np.std(prediction) == 0 or np.std(outcome) == 0:
        return math.nan
    value = float(np.corrcoef(prediction, outcome)[0, 1])
    return value if math.isfinite(value) else math.nan


def safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    value = corr(left, right)
    return value if math.isfinite(value) else 0.0


def assay_features(ledger: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        seeds = group[["full_seed42", "full_seed43", "full_seed44"]].to_numpy(np.float64)
        similarity = group.similarity.to_numpy(np.float64)
        h56 = group.h56.to_numpy(np.float64)
        full_mean = group.full_seed_mean.to_numpy(np.float64)
        primary = group.primary.to_numpy(np.float64)
        tiers = group.split.map(normalized_tier)
        endpoint = str(group.standard_type.iloc[0])
        record: dict[str, object] = {
            "target_chembl_id": str(group.target_chembl_id.iloc[0]),
            "composite_assay": str(assay),
            "endpoint": endpoint,
            "rows": int(len(group)),
            "log_assay_size": float(np.log1p(len(group))),
            "similarity_mean": float(np.mean(similarity)),
            "similarity_min": float(np.min(similarity)),
            "similarity_std": float(np.std(similarity)),
            "h56_prediction_std": float(np.std(h56)),
            "full_seed_uncertainty_mean": float(np.mean(np.std(seeds, axis=1))),
            "full_seed_uncertainty_max": float(np.max(np.std(seeds, axis=1))),
            "seed_corr_42_43": safe_corr(seeds[:, 0], seeds[:, 1]),
            "seed_corr_42_44": safe_corr(seeds[:, 0], seeds[:, 2]),
            "seed_corr_43_44": safe_corr(seeds[:, 1], seeds[:, 2]),
            "full_mean_h56_disagreement_mean": float(np.mean(np.abs(full_mean - h56))),
            "full_mean_h56_disagreement_max": float(np.max(np.abs(full_mean - h56))),
            "primary_h56_disagreement_mean": float(np.mean(np.abs(primary - h56))),
            "full_mean_prediction_std": float(np.std(full_mean)),
            "primary_prediction_std": float(np.std(primary)),
        }
        for tier in TIERS:
            record[f"tier_fraction_{tier}"] = float(np.mean(tiers == tier))
        for name in ENDPOINTS:
            record[f"endpoint_{name}"] = float(endpoint == name)
        records.append(record)
    return pd.DataFrame.from_records(records)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"target_chembl_id", "composite_assay", "endpoint", "rows"}
    return [column for column in frame.columns if column not in excluded]


def assay_performance(ledger: pd.DataFrame) -> pd.DataFrame:
    records = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        outcome = group.outcome.to_numpy(np.float64)
        record: dict[str, object] = {
            "target_chembl_id": str(group.target_chembl_id.iloc[0]),
            "composite_assay": str(assay),
            "rows": int(len(group)),
        }
        for method in ("h56", *ACTIONS):
            prediction = group[method].to_numpy(np.float64)
            record[f"pearson_{method}"] = corr(prediction, outcome)
            record[f"mae_{method}"] = float(np.mean(np.abs(prediction - outcome)))
        records.append(record)
    return pd.DataFrame.from_records(records).dropna()


def add_action_labels(performance: pd.DataFrame) -> pd.DataFrame:
    output = performance.copy()
    for action in ACTIONS:
        output[f"delta_pearson_{action}"] = output[f"pearson_{action}"] - output.pearson_h56
        output[f"mae_fraction_{action}"] = (output[f"mae_{action}"] - output.mae_h56) / output.mae_h56
        output[f"harm_{action}"] = (
            (output[f"delta_pearson_{action}"] < -0.02) | (output[f"mae_fraction_{action}"] > 0.02)
        )
        output[f"benefit_{action}"] = (
            (output[f"delta_pearson_{action}"] > 0.02) & (output[f"mae_fraction_{action}"] <= 0.02)
        )
    return output


class ConstantProbability:
    def __init__(self, value: float):
        self.value = float(value)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        value = np.full(len(features), self.value, dtype=np.float64)
        return np.column_stack([1.0 - value, value])


def fit_model(features: np.ndarray, labels: np.ndarray):
    if len(np.unique(labels)) < 2:
        return ConstantProbability(float(np.mean(labels)))
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=20260719),
    )
    model.fit(features, labels)
    return model


def oof_probabilities(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    probabilities = np.full(len(labels), np.nan, dtype=np.float64)
    splitter = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    for train, heldout in splitter.split(features, labels, groups):
        model = fit_model(features[train], labels[train])
        probabilities[heldout] = model.predict_proba(features[heldout])[:, 1]
    if not np.isfinite(probabilities).all():
        raise RuntimeError("H82 inner target-disjoint probabilities are incomplete")
    return probabilities


def choose_threshold(probability: np.ndarray, performance: pd.DataFrame, action: str) -> tuple[float | None, list[dict]]:
    baseline_harm = float(performance[f"harm_{action}"].mean())
    candidates = []
    for threshold in THRESHOLDS:
        eligible = probability < threshold
        coverage = float(np.mean(eligible))
        conditional_harm = float(performance.loc[eligible, f"harm_{action}"].mean()) if eligible.any() else None
        relative_harm_reduction = 1.0 - conditional_harm / baseline_harm if baseline_harm > 0 and conditional_harm is not None else None
        pearson = np.where(eligible, performance[f"pearson_{action}"], performance.pearson_h56)
        mae = np.where(eligible, performance[f"mae_{action}"], performance.mae_h56)
        qualifies = coverage >= 0.20 and relative_harm_reduction is not None and relative_harm_reduction >= 0.20
        candidates.append(
            {
                "threshold": threshold,
                "coverage": coverage,
                "conditional_harm_rate": conditional_harm,
                "relative_harm_reduction": relative_harm_reduction,
                "routed_macro_assay_pearson": float(np.mean(pearson)),
                "routed_mean_assay_mae": float(np.mean(mae)),
                "qualifies": bool(qualifies),
            }
        )
    qualified = [row for row in candidates if row["qualifies"]]
    if not qualified:
        return None, candidates
    selected = sorted(
        qualified,
        key=lambda row: (-row["routed_macro_assay_pearson"], row["routed_mean_assay_mae"], row["threshold"]),
    )[0]
    return float(selected["threshold"]), candidates


def select_actions(probabilities: dict[str, np.ndarray], thresholds: dict[str, float | None]) -> np.ndarray:
    output = np.full(len(next(iter(probabilities.values()))), "h56", dtype=object)
    for index in range(len(output)):
        eligible = [
            action for action in ACTIONS
            if thresholds[action] is not None and probabilities[action][index] < float(thresholds[action])
        ]
        if eligible:
            output[index] = sorted(eligible, key=lambda action: (probabilities[action][index], action != "primary"))[0]
    return output


def crossfit_certificate(features: pd.DataFrame, performance: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    merged = features.merge(performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    columns = feature_columns(features)
    matrix = merged[columns].to_numpy(np.float64)
    groups = merged.target_chembl_id.to_numpy(str)
    splitter = GroupKFold(n_splits=5)
    all_probabilities = {action: np.full(len(merged), np.nan) for action in ACTIONS}
    all_actions = np.full(len(merged), "", dtype=object)
    fold_records = []
    for fold, (train, heldout) in enumerate(splitter.split(matrix, groups=groups)):
        fold_probabilities = {}
        thresholds = {}
        searches = {}
        for action in ACTIONS:
            labels = merged[f"harm_{action}"].to_numpy(bool)
            inner = oof_probabilities(matrix[train], labels[train], groups[train])
            threshold, search = choose_threshold(inner, merged.iloc[train].reset_index(drop=True), action)
            model = fit_model(matrix[train], labels[train])
            fold_probabilities[action] = model.predict_proba(matrix[heldout])[:, 1]
            all_probabilities[action][heldout] = fold_probabilities[action]
            thresholds[action] = threshold
            searches[action] = search
        all_actions[heldout] = select_actions(fold_probabilities, thresholds)
        fold_records.append(
            {
                "fold": fold,
                "training_targets": int(len(np.unique(groups[train]))),
                "heldout_targets": int(len(np.unique(groups[heldout]))),
                "training_assays": int(len(train)),
                "heldout_assays": int(len(heldout)),
                "thresholds": thresholds,
                "searches": searches,
            }
        )
    if any(not np.isfinite(value).all() for value in all_probabilities.values()) or np.any(all_actions == ""):
        raise RuntimeError("H82 outer target-disjoint certificate is incomplete")
    output = merged[["target_chembl_id", "composite_assay", "rows"]].copy()
    for action in ACTIONS:
        output[f"harm_probability_{action}"] = all_probabilities[action]
    output["selected_action"] = all_actions
    return output, fold_records


def fit_full_certificate(features: pd.DataFrame, performance: pd.DataFrame):
    merged = features.merge(performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    columns = feature_columns(features)
    matrix = merged[columns].to_numpy(np.float64)
    groups = merged.target_chembl_id.to_numpy(str)
    models, thresholds, searches = {}, {}, {}
    for action in ACTIONS:
        labels = merged[f"harm_{action}"].to_numpy(bool)
        inner = oof_probabilities(matrix, labels, groups)
        thresholds[action], searches[action] = choose_threshold(inner, merged, action)
        models[action] = fit_model(matrix, labels)
    return columns, models, thresholds, searches


def assign_row_predictions(ledger: pd.DataFrame, action_frame: pd.DataFrame) -> pd.DataFrame:
    output = ledger.merge(
        action_frame[["composite_assay", "selected_action", *[f"harm_probability_{action}" for action in ACTIONS]]],
        on="composite_assay",
        how="inner",
        validate="many_to_one",
    )
    if len(output) != len(ledger):
        raise RuntimeError("H82 action assignment changed row coverage")
    output["routed"] = output.h56.to_numpy(np.float64)
    for action in ACTIONS:
        mask = output.selected_action == action
        output.loc[mask, "routed"] = output.loc[mask, action]
    return output


def metric_bundle(frame: pd.DataFrame, method: str) -> dict[str, float | int | dict]:
    def macro(rows: pd.DataFrame) -> tuple[float, int]:
        values = []
        for _, group in rows.groupby("composite_assay", sort=True):
            if len(group) < 10:
                continue
            value = corr(group[method].to_numpy(np.float64), group.outcome.to_numpy(np.float64))
            if math.isfinite(value):
                values.append(value)
        return float(np.mean(values)), len(values)

    overall, eligible = macro(frame)
    by_tier = {}
    for tier in TIERS:
        subset = frame.loc[frame.split.map(normalized_tier) == tier]
        value, count = macro(subset)
        by_tier[tier] = {"macro_assay_pearson": value, "eligible_assays": count, "rows": int(len(subset))}
    return {
        "macro_assay_pearson": overall,
        "eligible_assays": eligible,
        "rows": int(len(frame)),
        "micro_mae": float(np.mean(np.abs(frame[method] - frame.outcome))),
        "by_novelty": by_tier,
    }


def routed_harm(action_frame: pd.DataFrame, performance: pd.DataFrame) -> dict[str, float | int]:
    merged = action_frame.merge(performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    enhanced = merged.selected_action != "h56"
    selected_harm = np.zeros(len(merged), dtype=bool)
    for action in ACTIONS:
        mask = merged.selected_action == action
        selected_harm[mask] = merged.loc[mask, f"harm_{action}"].to_numpy(bool)
    primary_rate = float(merged.harm_primary.mean())
    conditional = float(selected_harm[enhanced].mean()) if enhanced.any() else math.nan
    return {
        "assays": int(len(merged)),
        "enhanced_assays": int(enhanced.sum()),
        "enhancement_coverage": float(enhanced.mean()),
        "conditional_material_harm_rate": conditional,
        "always_primary_material_harm_rate": primary_rate,
        "relative_harm_reduction_vs_always_primary": 1.0 - conditional / primary_rate if primary_rate > 0 else math.nan,
    }


def target_bootstrap_delta(action_frame: pd.DataFrame, performance: pd.DataFrame) -> list[float]:
    merged = action_frame.merge(performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    routed = merged.pearson_h56.to_numpy(np.float64).copy()
    for action in ACTIONS:
        mask = merged.selected_action == action
        routed[mask] = merged.loc[mask, f"pearson_{action}"]
    merged["delta"] = routed - merged.pearson_h56
    clustered = merged.groupby("target_chembl_id").delta.agg(["sum", "count"])
    sums, counts = clustered["sum"].to_numpy(), clustered["count"].to_numpy()
    rng = np.random.default_rng(20260719)
    draws = rng.integers(0, len(sums), size=(10000, len(sums)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def model_record(model, columns: list[str]) -> dict:
    if isinstance(model, ConstantProbability):
        return {"type": "constant", "harm_probability": model.value}
    logistic = model.named_steps["logisticregression"]
    scaler = model.named_steps["standardscaler"]
    return {
        "type": "standardized_class_balanced_logistic",
        "features": columns,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficient": logistic.coef_[0].tolist(),
        "intercept": logistic.intercept_.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-ledger", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--test-similarity", type=Path, required=True)
    parser.add_argument("--test-outcomes", type=Path, required=True)
    parser.add_argument("--validation-crossfit-output", type=Path, required=True)
    parser.add_argument("--test-predictions-output", type=Path, required=True)
    parser.add_argument("--certificate-output", type=Path, required=True)
    parser.add_argument("--test-assay-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    validation = pd.read_parquet(args.validation_ledger).rename(columns={"max_sim_pre_2022": "similarity"})
    required = [*KEYS, "composite_assay", "outcome", "similarity", "h56", "full_seed42", "full_seed43", "full_seed44", *ACTIONS]
    if len(validation) != 22302 or not set(required).issubset(validation):
        raise RuntimeError("H82 validation ledger is incomplete")
    validation_features = assay_features(validation)
    validation_performance = add_action_labels(assay_performance(validation))
    crossfit, outer_folds = crossfit_certificate(validation_features, validation_performance)
    validation_actions = crossfit[["target_chembl_id", "composite_assay", "rows", "selected_action", *[f"harm_probability_{a}" for a in ACTIONS]]]
    validation_routed = assign_row_predictions(validation, validation_actions)
    validation_harm = routed_harm(validation_actions, validation_performance)
    validation_metrics = {method: metric_bundle(validation_routed, method) for method in ("h56", *ACTIONS, "routed")}

    columns, models, thresholds, inner_searches = fit_full_certificate(validation_features, validation_performance)
    test = pq.read_table(args.test_predictions).to_pandas().rename(
        columns={
            "pred_h56": "h56",
            "pred_full_seed42": "full_seed42",
            "pred_full_seed43": "full_seed43",
            "pred_full_seed44": "full_seed44",
            "pred_full_seed_mean": "full_seed_mean",
            "pred_primary": "primary",
        }
    )
    similarity = pq.read_table(args.test_similarity, columns=KEYS + ["max_sim_pre_2023"]).to_pandas()
    similarity = similarity.rename(columns={"max_sim_pre_2023": "similarity"})
    test = test.merge(similarity, on=KEYS, how="left", validate="one_to_one")
    if len(test) != 21107 or test.similarity.isna().any():
        raise RuntimeError("H82 test predictions/similarity failed alignment")
    test_features = assay_features(test)
    if feature_columns(test_features) != columns:
        raise RuntimeError("H82 validation/test feature columns differ")
    test_matrix = test_features[columns].to_numpy(np.float64)
    test_probabilities = {action: models[action].predict_proba(test_matrix)[:, 1] for action in ACTIONS}
    test_actions = test_features[["target_chembl_id", "composite_assay", "rows"]].copy()
    for action in ACTIONS:
        test_actions[f"harm_probability_{action}"] = test_probabilities[action]
    test_actions["selected_action"] = select_actions(test_probabilities, thresholds)
    test_routed = assign_row_predictions(test, test_actions)

    for path in (
        args.validation_crossfit_output,
        args.test_predictions_output,
        args.certificate_output,
        args.test_assay_output,
        args.result_output,
        args.report_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    crossfit.to_parquet(args.validation_crossfit_output, index=False)
    prediction_columns = KEYS + ["composite_assay", "h56", *ACTIONS, "routed", "selected_action", *[f"harm_probability_{a}" for a in ACTIONS]]
    test_routed[prediction_columns].to_parquet(args.test_predictions_output, index=False)
    certificate = {
        "protocol": "data/protocols/bib_ntab_adapt_abstain_certificate_v1.md",
        "validation_ledger_sha256": sha256(args.validation_ledger),
        "test_predictions_input_sha256": sha256(args.test_predictions),
        "feature_columns": columns,
        "thresholds": thresholds,
        "inner_searches": inner_searches,
        "models": {action: model_record(models[action], columns) for action in ACTIONS},
        "test_action_counts": {str(k): int(v) for k, v in test_actions.selected_action.value_counts().sort_index().items()},
        "test_predictions_sha256": sha256(args.test_predictions_output),
        "materialized_before_test_outcome_read": True,
        "chembl37_outcome_read_count": 0,
    }
    args.certificate_output.write_text(json.dumps(certificate, indent=2, sort_keys=True) + "\n")

    # Test outcomes are deliberately opened only after routed predictions and certificate are on disk.
    outcomes = pd.read_csv(args.test_outcomes).rename(
        columns={"assay_id": "assay_chembl_id", "ligand_name": "ligand_chembl_id", "pchembl_value": "outcome"}
    )
    ordered = test_routed.assign(_row=np.arange(len(test_routed), dtype=np.int64)).merge(
        outcomes[["assay_chembl_id", "ligand_chembl_id", "standard_type", "split", "outcome"]],
        on=["assay_chembl_id", "ligand_chembl_id", "standard_type", "split"],
        how="left",
        validate="one_to_one",
    ).sort_values("_row", kind="mergesort")
    if len(ordered) != len(test_routed) or ordered.outcome.isna().any():
        raise RuntimeError("H82 test outcome join failed")
    test_performance = add_action_labels(assay_performance(ordered))
    test_harm = routed_harm(test_actions, test_performance)
    test_metrics = {method: metric_bundle(ordered, method) for method in ("h56", *ACTIONS, "routed")}
    test_assay = test_actions.merge(test_performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    test_assay.to_csv(args.test_assay_output, index=False)

    gates = {
        "enhancement_coverage_at_least_20pct": test_harm["enhancement_coverage"] >= 0.20,
        "material_harm_reduction_at_least_25pct": test_harm["relative_harm_reduction_vs_always_primary"] >= 0.25,
        "macro_pearson_h56_plus_0.005": test_metrics["routed"]["macro_assay_pearson"] >= test_metrics["h56"]["macro_assay_pearson"] + 0.005,
        "micro_mae_no_more_than_1pct_worse_than_h56": test_metrics["routed"]["micro_mae"] <= test_metrics["h56"]["micro_mae"] * 1.01,
        "hardest_macro_pearson_noninferior_minus_0.005": test_metrics["routed"]["by_novelty"][HARD]["macro_assay_pearson"] >= test_metrics["h56"]["by_novelty"][HARD]["macro_assay_pearson"] - 0.005,
    }
    interval = target_bootstrap_delta(test_actions, test_performance)
    result = {
        "protocol": "data/protocols/bib_ntab_adapt_abstain_certificate_v1.md",
        "classification": "opened_validation_and_test_target_disjoint_certificate_development",
        "validation": {"metrics": validation_metrics, "harm": validation_harm, "outer_folds": outer_folds},
        "frozen_certificate": certificate,
        "test": {"metrics": test_metrics, "harm": test_harm, "routed_minus_h56_target_bootstrap_ci95": interval},
        "gates": gates,
        "h82_status": "PASS" if all(gates.values()) else "FAIL",
        "chembl37_prediction_lock_authorized": bool(all(gates.values())),
        "outcome_read_after_prediction_materialization": True,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "outputs": {
            "validation_crossfit": str(args.validation_crossfit_output),
            "test_predictions": str(args.test_predictions_output),
            "certificate": str(args.certificate_output),
            "test_assay_table": str(args.test_assay_output),
            "report": str(args.report_output),
        },
        "key_findings": [
            f"Opened-test enhancement coverage is {test_harm['enhancement_coverage']:.1%}.",
            f"Conditional material-harm rate is {test_harm['conditional_material_harm_rate']:.1%} versus {test_harm['always_primary_material_harm_rate']:.1%} for always-primary.",
            f"Routed macro assay Pearson is {test_metrics['routed']['macro_assay_pearson']:.5f} versus H56 {test_metrics['h56']['macro_assay_pearson']:.5f}.",
            f"Routed hardest-tier Pearson is {test_metrics['routed']['by_novelty'][HARD]['macro_assay_pearson']:.5f} versus H56 {test_metrics['h56']['by_novelty'][HARD]['macro_assay_pearson']:.5f}.",
        ],
        "suggested_next_experiments": [
            "If every gate passes, lock ChEMBL37 routed predictions before any release-delta outcome evaluation.",
            "If any gate fails, stop this exact certificate and audit feature-label transport rather than tuning thresholds on test.",
        ],
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H82 BIB adapt-or-abstain certificate",
        "",
        f"Status: **{result['h82_status']}**. ChEMBL37 prediction lock authorized: **{result['chembl37_prediction_lock_authorized']}**.",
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
        "No plots were generated. ChEMBL37 outcomes were not read.",
    ]
    args.report_output.write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h82_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

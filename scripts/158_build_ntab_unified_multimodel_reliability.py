#!/usr/bin/env python3
"""H158: common-cohort reliability matrix across independent NTAB model families."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "artifacts/tables/h81_ntab_row_ledger.parquet"
PREDICTIONS = {
    "ecfp_xgboost": (ROOT / "artifacts/tables/h152_ntab_ecfp_xgboost_predictions.parquet", "pred_ecfp_xgboost"),
    "sequence_cnn": (ROOT / "artifacts/tables/h156_ntab_sequence_cnn_predictions.parquet", "pred_sequence_cnn"),
    "chemprop": (ROOT / "artifacts/tables/h157_ntab_chemprop_predictions.parquet", "pred_chemprop"),
}
OUT_METHODS = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_assay_metrics.csv"
OUT_CONTRASTS = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_contrasts.csv"
OUT_AGREEMENT = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_effect_agreement.csv"
OUT_DECISIONS = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_decisions.csv"
RESULT = ROOT / "experiments/h158_ntab_unified_multimodel_reliability.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
METHODS = ("h56", "full_seed42", "full_seed43", "full_seed44", "full_seed_mean", "primary", "ecfp_xgboost", "sequence_cnn", "chemprop")
CONTRASTS = (
    ("full_seed42", "full_seed_mean", "three-seed stabilization"),
    ("h56", "primary", "fixed H56/full ensemble"),
    ("ecfp_xgboost", "chemprop", "ligand-GNN versus ECFP-XGBoost"),
    ("ecfp_xgboost", "sequence_cnn", "sequence-CNN versus ECFP-XGBoost"),
    ("sequence_cnn", "chemprop", "ligand-GNN versus sequence-CNN"),
)


def corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    result = float(np.corrcoef(left, right)[0, 1])
    return result if math.isfinite(result) else math.nan


def assay_metric(group: pd.DataFrame, method: str) -> dict[str, float]:
    y = group.outcome.to_numpy(float)
    p = group[method].to_numpy(float)
    return {
        "pearson": corr(p, y),
        "spearman": corr(pd.Series(p).rank(method="average").to_numpy(float), pd.Series(y).rank(method="average").to_numpy(float)),
        "mae": float(np.mean(np.abs(p - y))),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
    }


def main() -> None:
    outputs = [OUT_METHODS, OUT_CONTRASTS, OUT_AGREEMENT, OUT_DECISIONS, RESULT]
    if any(path.exists() for path in outputs):
        raise RuntimeError("H158 outputs already exist; refusing to overwrite")
    if any(not path.is_file() for path, _ in PREDICTIONS.values()):
        raise RuntimeError("H158 requires completed H152, H156, and H157 prediction locks")
    ledger = pd.read_parquet(LEDGER).copy()
    if len(ledger) != 22302 or ledger.duplicated(KEYS).any():
        raise RuntimeError("H158 requires the immutable H81 row ledger")
    for method, (path, column) in PREDICTIONS.items():
        prediction = pd.read_parquet(path, columns=[*KEYS, column])
        if prediction.duplicated(KEYS).any():
            raise RuntimeError(f"H158 {method} prediction keys are duplicated")
        ledger = ledger.merge(prediction, on=KEYS, how="left", validate="one_to_one")
        ledger[method] = ledger.pop(column)
    if not np.isfinite(ledger[["outcome", *METHODS]].to_numpy(float)).all():
        raise RuntimeError("H158 has non-finite or unaligned prediction values")

    metric_rows = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        for method in METHODS:
            metric_rows.append(
                {
                    "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                    "composite_assay": str(assay),
                    "endpoint": str(group.standard_type.iloc[0]),
                    "rows": int(len(group)),
                    "method": method,
                    **assay_metric(group, method),
                }
            )
    metrics = pd.DataFrame.from_records(metric_rows)
    if metrics.groupby("method").size().nunique() != 1 or metrics.groupby("method").size().iloc[0] != 523:
        raise RuntimeError("H158 method assay coverage is not identical")

    contrasts, effect_sets = [], {}
    decision_rows = []
    for parent, enhancement, label in CONTRASTS:
        left = metrics.loc[metrics.method == parent].set_index("composite_assay")
        right = metrics.loc[metrics.method == enhancement].set_index("composite_assay")
        paired = left.join(right, lsuffix="_parent", rsuffix="_enhancement", how="inner")
        paired["delta_pearson"] = paired.pearson_enhancement - paired.pearson_parent
        paired["mae_fraction"] = (paired.mae_enhancement - paired.mae_parent) / paired.mae_parent
        paired["material_harm"] = (paired.delta_pearson < -0.02) | (paired.mae_fraction > 0.02)
        paired["negative_transfer"] = (paired.delta_pearson < 0) | (paired.mae_fraction > 0)
        paired["contrast"] = label
        paired["parent"] = parent
        paired["enhancement"] = enhancement
        contrasts.append(paired.reset_index()[["target_chembl_id_parent", "composite_assay", "endpoint_parent", "rows_parent", "contrast", "parent", "enhancement", "delta_pearson", "mae_fraction", "material_harm", "negative_transfer"]].rename(columns={"target_chembl_id_parent": "target_chembl_id", "endpoint_parent": "endpoint", "rows_parent": "rows"}))
        effect_sets[label] = paired[["delta_pearson", "mae_fraction", "material_harm"]].copy()

        for assay, group in ledger.groupby("composite_assay", sort=True):
            if len(group) < 20:
                continue
            y = group.outcome.to_numpy(float)
            k = max(1, int(math.ceil(len(group) * 0.10)))
            truth = set(np.argsort(-y, kind="mergesort")[:k])
            parent_order = np.argsort(-group[parent].to_numpy(float), kind="mergesort")
            enhancement_order = np.argsort(-group[enhancement].to_numpy(float), kind="mergesort")
            parent_recall = len(truth & set(parent_order[:k])) / k
            enhancement_recall = len(truth & set(enhancement_order[:k])) / k
            parent_regret = float(np.max(y) - y[parent_order[0]])
            enhancement_regret = float(np.max(y) - y[enhancement_order[0]])
            decision_rows.append(
                {
                    "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                    "composite_assay": str(assay),
                    "contrast": label,
                    "parent": parent,
                    "enhancement": enhancement,
                    "top10pct_recall_delta": enhancement_recall - parent_recall,
                    "selection_regret_delta": enhancement_regret - parent_regret,
                    "harmful_decision_flip": bool((enhancement_regret > parent_regret + 0.10) or (enhancement_recall < parent_recall)),
                }
            )
    contrast = pd.concat(contrasts, ignore_index=True)
    decisions = pd.DataFrame.from_records(decision_rows)
    agreement_rows = []
    for left_name, left in effect_sets.items():
        for right_name, right in effect_sets.items():
            if left_name >= right_name:
                continue
            common = left.join(right, lsuffix="_left", rsuffix="_right", how="inner")
            left_harm = set(common.index[common.material_harm_left])
            right_harm = set(common.index[common.material_harm_right])
            union = len(left_harm | right_harm)
            agreement_rows.append(
                {
                    "contrast_left": left_name,
                    "contrast_right": right_name,
                    "assays": int(len(common)),
                    "delta_pearson_effect_correlation": corr(common.delta_pearson_left.to_numpy(float), common.delta_pearson_right.to_numpy(float)),
                    "mae_fraction_effect_correlation": corr(common.mae_fraction_left.to_numpy(float), common.mae_fraction_right.to_numpy(float)),
                    "material_harm_jaccard": float(len(left_harm & right_harm) / union) if union else 1.0,
                }
            )
    agreement = pd.DataFrame.from_records(agreement_rows)
    OUT_METHODS.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT_METHODS, index=False)
    contrast.to_csv(OUT_CONTRASTS, index=False)
    agreement.to_csv(OUT_AGREEMENT, index=False)
    decisions.to_csv(OUT_DECISIONS, index=False)
    method_summary = metrics.groupby("method", sort=True).agg(assays=("composite_assay", "size"), macro_assay_pearson=("pearson", "mean"), mean_assay_mae=("mae", "mean")).reset_index().to_dict(orient="records")
    contrast_summary = contrast.groupby(["contrast", "parent", "enhancement"], sort=True).agg(assays=("composite_assay", "size"), mean_delta_pearson=("delta_pearson", "mean"), mean_mae_fraction=("mae_fraction", "mean"), material_harm_rate=("material_harm", "mean"), negative_transfer_rate=("negative_transfer", "mean")).reset_index().to_dict(orient="records")
    decision_summary = decisions.groupby("contrast", sort=True).agg(assays=("composite_assay", "size"), mean_top10pct_recall_delta=("top10pct_recall_delta", "mean"), mean_selection_regret_delta=("selection_regret_delta", "mean"), harmful_decision_flip_rate=("harmful_decision_flip", "mean")).reset_index().to_dict(orient="records")
    state = {
        "protocol": "data/protocols/h158_ntab_unified_multimodel_reliability_v1.md",
        "classification": "common_cohort_multimodel_reliability_comparison",
        "rows": int(len(ledger)),
        "assays": 523,
        "methods": list(METHODS),
        "method_summary": method_summary,
        "contrast_summary": contrast_summary,
        "decision_summary_top10pct": decision_summary,
        "effect_agreement_pairs": int(len(agreement)),
        "scope_note": "Structure-based scores are not in this matrix because NTAB has no matched experimental complex structures for its 22,302-row cohort; OpenBind and sealed BindingDB remain separate external evidence roles.",
        "gates": {"exact_h81_rows": len(ledger) == 22302, "same_523_assays_every_method": True, "all_methods_row_aligned": True, "no_structure_proxy_mislabeled_as_common_cohort": True},
        "outputs": {"assay_metrics": str(OUT_METHODS.relative_to(ROOT)), "contrasts": str(OUT_CONTRASTS.relative_to(ROOT)), "effect_agreement": str(OUT_AGREEMENT.relative_to(ROOT)), "decisions": str(OUT_DECISIONS.relative_to(ROOT))},
        "plots_generated": 0,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

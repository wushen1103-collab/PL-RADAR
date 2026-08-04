#!/usr/bin/env python3
"""H83 target-disjoint validation-only hidden-geometry ablation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_h82():
    path = ROOT / "scripts/138_evaluate_bib_ntab_adapt_abstain.py"
    spec = importlib.util.spec_from_file_location("h82_h83", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load H82 helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arm_summary(h82, ledger: pd.DataFrame, features: pd.DataFrame, performance: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    crossfit, folds = h82.crossfit_certificate(features, performance)
    actions = crossfit[["target_chembl_id", "composite_assay", "rows", "selected_action", *[f"harm_probability_{a}" for a in h82.ACTIONS]]]
    routed = h82.assign_row_predictions(ledger, actions)
    metrics = {method: h82.metric_bundle(routed, method) for method in ("h56", *h82.ACTIONS, "routed")}
    harm = h82.routed_harm(actions, performance)
    paired = actions.merge(performance, on=["target_chembl_id", "composite_assay", "rows"], validate="one_to_one")
    routed_mae = paired.mae_h56.to_numpy(np.float64).copy()
    for action in h82.ACTIONS:
        mask = paired.selected_action == action
        routed_mae[mask] = paired.loc[mask, f"mae_{action}"]
    summary = {
        "metrics": metrics,
        "harm": harm,
        "mean_assay_mae": float(np.mean(routed_mae)),
        "outer_folds": folds,
        "action_counts": {str(k): int(v) for k, v in actions.selected_action.value_counts().sort_index().items()},
    }
    return summary, crossfit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-ledger", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--crossfit-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    h82 = load_h82()
    ledger = pd.read_parquet(args.validation_ledger).rename(columns={"max_sim_pre_2022": "similarity"})
    geometry = pd.read_parquet(args.geometry)
    if len(geometry) != 523 or not np.isfinite(geometry.drop(columns=["target_chembl_id", "composite_assay"]).to_numpy(np.float64)).all():
        raise RuntimeError("H83 geometry table failed capacity/finite gates")
    base = h82.assay_features(ledger)
    performance = h82.add_action_labels(h82.assay_performance(ledger))
    identifiers = ["target_chembl_id", "composite_assay", "rows"]
    geometry_only = geometry.copy()
    combined = base.merge(geometry.drop(columns=["target_chembl_id", "rows"]), on="composite_assay", validate="one_to_one")
    if not np.array_equal(combined.target_chembl_id.astype(str), base.target_chembl_id.astype(str)):
        raise RuntimeError("H83 combined features changed target order")

    arms, outputs = {}, []
    for name, features in (
        ("metadata_output", base),
        ("geometry_only", geometry_only),
        ("combined", combined),
    ):
        arms[name], crossfit = arm_summary(h82, ledger, features, performance)
        crossfit["arm"] = name
        outputs.append(crossfit)
    combined_summary = arms["combined"]
    base_summary = arms["metadata_output"]
    combined_harm = combined_summary["harm"]
    base_harm = base_summary["harm"]
    combined_pearson = combined_summary["metrics"]["routed"]["macro_assay_pearson"]
    base_pearson = base_summary["metrics"]["routed"]["macro_assay_pearson"]
    h56_pearson = combined_summary["metrics"]["h56"]["macro_assay_pearson"]
    h56_mean_assay_mae = float(performance.mae_h56.mean())
    combined_hard = combined_summary["metrics"]["routed"]["by_novelty"][h82.HARD]["macro_assay_pearson"]
    h56_hard = combined_summary["metrics"]["h56"]["by_novelty"][h82.HARD]["macro_assay_pearson"]
    conditional_improvement = (
        base_harm["conditional_material_harm_rate"] - combined_harm["conditional_material_harm_rate"]
        if math.isfinite(base_harm["conditional_material_harm_rate"]) and math.isfinite(combined_harm["conditional_material_harm_rate"])
        else -math.inf
    )
    ablation_win = (
        combined_harm["enhancement_coverage"] >= base_harm["enhancement_coverage"]
        and (conditional_improvement >= 0.10 or combined_pearson - base_pearson >= 0.005)
    )
    gates = {
        "combined_coverage_at_least_20pct": combined_harm["enhancement_coverage"] >= 0.20,
        "combined_harm_reduction_at_least_20pct": combined_harm["relative_harm_reduction_vs_always_primary"] >= 0.20,
        "combined_macro_pearson_h56_plus_0.015": combined_pearson >= h56_pearson + 0.015,
        "combined_mean_assay_mae_no_worse_than_h56": combined_summary["mean_assay_mae"] <= h56_mean_assay_mae,
        "combined_hardest_noninferior_minus_0.005": combined_hard >= h56_hard - 0.005,
        "combined_ablation_win_at_no_lower_coverage": bool(ablation_win),
    }
    args.crossfit_output.parent.mkdir(parents=True, exist_ok=True)
    args.result_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(outputs, ignore_index=True).to_parquet(args.crossfit_output, index=False)
    key_findings = [
        f"Metadata/output arm: coverage {base_harm['enhancement_coverage']:.1%}, conditional harm {base_harm['conditional_material_harm_rate']:.1%}, routed Pearson {base_pearson:.5f}.",
        f"Geometry-only arm: coverage {arms['geometry_only']['harm']['enhancement_coverage']:.1%}, conditional harm {arms['geometry_only']['harm']['conditional_material_harm_rate']:.1%}, routed Pearson {arms['geometry_only']['metrics']['routed']['macro_assay_pearson']:.5f}.",
        f"Combined arm: coverage {combined_harm['enhancement_coverage']:.1%}, conditional harm {combined_harm['conditional_material_harm_rate']:.1%}, routed Pearson {combined_pearson:.5f}.",
    ]
    result = {
        "protocol": "data/protocols/bib_ntab_hidden_geometry_certificate_v1.md",
        "classification": "opened_validation_target_disjoint_hidden_geometry_ablation",
        "arms": arms,
        "gates": gates,
        "h83_status": "PASS" if all(gates.values()) else "FAIL",
        "opened_test_evaluation_authorized": bool(all(gates.values())),
        "key_findings": key_findings,
        "suggested_next_experiments": [
            "If every gate passes, preregister one unchanged H84 opened-test transport.",
            "If any gate fails, close hidden-geometry routing and move to risk-controlled abstention without test tuning.",
        ],
        "validation_rows": int(len(ledger)),
        "validation_assays": int(len(geometry)),
        "opened_test_outcome_read_count": 0,
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "outputs": {"crossfit": str(args.crossfit_output), "report": str(args.report_output)},
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H83 BIB hidden-geometry safety certificate",
        "",
        f"Status: **{result['h83_status']}**. Opened-test evaluation authorized: **{result['opened_test_evaluation_authorized']}**.",
        "",
        "## Key findings",
        "",
        *[f"- {value}" for value in key_findings],
        "",
        "## Gates",
        "",
        *[f"- {name}: {value}" for name, value in gates.items()],
        "",
        "## Suggested next experiments",
        "",
        *[f"- {value}" for value in result["suggested_next_experiments"]],
        "",
        "No plots were generated. Opened-test and ChEMBL37 outcomes were not read.",
    ]
    args.report_output.write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h83_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

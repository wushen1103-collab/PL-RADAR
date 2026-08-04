#!/usr/bin/env python3
"""Evaluate H56 routed ensemble mean and raw seed standard deviation."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BASE = load_module("h50_base_h56", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
RISK = load_module("h55_risk_h56", ROOT / "scripts/103_evaluate_ntab_three_axis_risk.py")
REFERENCE = ROOT / "external/ntab_cache/h53_validation_predictions.parquet"
OUTPUT = ROOT / "experiments/h56_ntab_seed_uncertainty.json"
SEEDS = [20260718, 20260719, 20260720]


def main() -> None:
    frame = pd.read_parquet(REFERENCE).copy()
    hard = frame["max_sim_pre_2022"].to_numpy(float) < 0.35
    frame["pred_h54"] = np.where(hard, frame["pred_target_embedding"], frame["pred_target_embedding_s2"])
    key_columns = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
    routed = []
    replay = {}
    for seed in SEEDS:
        small = pd.read_parquet(ROOT / f"external/ntab_cache/h56_s1_seed{seed}.parquet")
        large = pd.read_parquet(ROOT / f"external/ntab_cache/h56_s2_seed{seed}.parquet")
        if not frame[key_columns].equals(small[key_columns]) or not frame[key_columns].equals(large[key_columns]):
            raise RuntimeError(f"H56 member key/order mismatch for seed {seed}")
        small_prediction = small[f"pred_s1_seed{seed}"].to_numpy(float)
        large_prediction = large[f"pred_s2_seed{seed}"].to_numpy(float)
        routed.append(np.where(hard, small_prediction, large_prediction))
        if seed == 20260718:
            replay = {
                "h52_max_abs_delta": float(np.max(np.abs(small_prediction - frame["pred_target_embedding"].to_numpy(float)))),
                "h53_max_abs_delta": float(np.max(np.abs(large_prediction - frame["pred_target_embedding_s2"].to_numpy(float)))),
            }
    routed_matrix = np.stack(routed, axis=1)
    frame["pred_h56_mean"] = routed_matrix.mean(axis=1)
    frame["risk_h56_std"] = routed_matrix.std(axis=1, ddof=0)

    baseline = BASE.metrics(frame, "pred_h54")
    ensemble = BASE.metrics(frame, "pred_h56_mean")
    by_novelty = {}
    for split, group in frame.groupby("split", sort=True):
        by_novelty[str(split)] = {
            "h54": BASE.metrics(group, "pred_h54"),
            "h56_mean": BASE.metrics(group, "pred_h56_mean"),
        }
    lowest = sorted(by_novelty)[0]
    point_delta = ensemble["macro_assay_pearson"] - baseline["macro_assay_pearson"]
    hard_delta = (
        by_novelty[lowest]["h56_mean"]["macro_assay_pearson"]
        - by_novelty[lowest]["h54"]["macro_assay_pearson"]
    )
    point_gates = {
        "macro_noninferior_minus0.005": point_delta >= -0.005,
        "hard_noninferior_minus0.005": hard_delta >= -0.005,
    }

    error = np.abs(frame["pchembl_value"].to_numpy(float) - frame["pred_h56_mean"].to_numpy(float))
    risk = frame["risk_h56_std"].to_numpy(float)
    primary_risk = RISK.risk_metrics(error, risk)
    group_indices = [group.index.to_numpy(np.int64) for _, group in frame.groupby("composite_assay", sort=True)]
    rng = np.random.default_rng(20260718)
    bootstrap = []
    for _ in range(2000):
        sampled = rng.integers(0, len(group_indices), size=len(group_indices))
        indices = np.concatenate([group_indices[index] for index in sampled])
        bootstrap.append(RISK.risk_metrics(error[indices], risk[indices])["aurc_gain_fraction"])
    interval = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    risk_gates = {
        "spearman_at_least_0.20": primary_risk["error_spearman"] >= 0.20,
        "aurc_gain_at_least_0.05": primary_risk["aurc_gain_fraction"] >= 0.05,
        "low_half_gain_at_least_0.10": primary_risk["low_risk_half_gain_fraction"] >= 0.10,
        "bootstrap_lower_positive": interval[0] > 0,
        "risk_nonconstant": np.unique(risk).size > 1,
    }
    full_pass = all(point_gates.values()) and all(risk_gates.values())
    state = {
        "protocol": "data/protocols/ntab_seed_uncertainty_confirmation_v1.md",
        "outcome_firewall": {"ntab_test_outcomes_read": [], "validation_only": True},
        "seeds": SEEDS,
        "seed18_replay": replay,
        "point": {
            "h54": baseline,
            "h56_mean": ensemble,
            "macro_delta": float(point_delta),
            "lowest_novelty_split": lowest,
            "lowest_novelty_delta": float(hard_delta),
            "by_novelty": by_novelty,
            "gates": point_gates,
        },
        "risk": {
            "primary": primary_risk,
            "assay_bootstrap_aurc_gain_ci95": interval,
            "gates": risk_gates,
        },
        "h56_status": "PASS" if full_pass else "FAIL",
        "test_ensemble_lock_authorized": bool(all(point_gates.values())),
        "test_risk_lock_authorized": bool(full_pass),
        "plots_generated": 0,
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

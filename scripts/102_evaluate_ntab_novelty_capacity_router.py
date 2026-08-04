#!/usr/bin/env python3
"""Evaluate the frozen H54 0.35 novelty-capacity route on validation only."""

from __future__ import annotations

import importlib.util
import json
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


BASE = load_module("h50_base_h54", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
H51 = load_module("h51_eval_h54", ROOT / "scripts/100_run_ntab_assay_balanced_ranking.py")
INPUT = ROOT / "external/ntab_cache/h53_validation_predictions.parquet"
OUTPUT = ROOT / "experiments/h54_ntab_novelty_capacity_router.json"


def main() -> None:
    frame = pd.read_parquet(INPUT)
    required = {"max_sim_pre_2022", "pred_target_embedding", "pred_target_embedding_s2"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"missing routed prediction inputs: {required - set(frame.columns)}")
    use_small = frame["max_sim_pre_2022"].to_numpy(float) < 0.35
    hard_split = frame["split"].astype(str).eq("val_sim_0.00_0.35").to_numpy()
    if not np.array_equal(use_small, hard_split):
        raise RuntimeError("numeric novelty boundary does not exactly reproduce official validation tier")
    frame = frame.copy()
    frame["pred_novelty_capacity_router"] = np.where(
        use_small, frame["pred_target_embedding"], frame["pred_target_embedding_s2"]
    )
    evaluation = H51.evaluate_delta(
        frame, "pred_novelty_capacity_router", baseline="pred_target_embedding", minimum_delta=0.02
    )
    # Tighten the generic hardest-tier tolerance to the frozen numerical-identity rule.
    evaluation["qualifies"] = bool(
        evaluation["macro_delta"] >= 0.02
        and evaluation["paired_assay_bootstrap_delta_ci95"][0] > 0
        and evaluation["lowest_novelty_delta"] >= -0.001
    )
    by_endpoint = {}
    for endpoint, group in frame.groupby("standard_type", sort=True):
        by_endpoint[str(endpoint)] = {
            "h52": BASE.metrics(group, "pred_target_embedding"),
            "router": BASE.metrics(group, "pred_novelty_capacity_router"),
        }
    state = {
        "protocol": "data/protocols/ntab_novelty_capacity_router_v1.md",
        "outcome_firewall": {"ntab_test_outcomes_read": [], "validation_only": True},
        "routing": {
            "threshold": 0.35,
            "h52_rows": int(use_small.sum()),
            "h53_rows": int((~use_small).sum()),
            "threshold_matches_official_hard_tier": True,
        },
        "evaluation": evaluation,
        "by_endpoint": by_endpoint,
        "h54_status": "PASS" if evaluation["qualifies"] else "FAIL",
        "test_prediction_lock_authorized": bool(evaluation["qualifies"]),
        "plots_generated": 0,
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

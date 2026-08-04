#!/usr/bin/env python3
"""Perform the single H57 sealed NTAB outcome read and frozen comparison."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
PREDICTIONS = ROOT / "artifacts/predictions/h57_ntab_test_predictions.parquet"
BASELINES = ROOT / "external/ntab_baselines"
OUTPUT = ROOT / "experiments/h57_ntab_sealed_test.json"
EXPECTED_MD5 = {
    "chemprop": ("predictions_chemprop.csv", "87759274a2fdd00d68fda55d89a44409"),
    "fp_and_moldesc": ("predictions_fp_and_moldesc.csv", "36b815442ac1f61f10bc2edcbb0921d0"),
    "moldesc": ("predictions_moldesc.csv", "ddb1100684f37fe30d204c059be3bd01"),
}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def assay_correlations(frame: pd.DataFrame, prediction: str, outcome: str) -> pd.Series:
    values = {}
    for key, group in frame.groupby("composite_assay", sort=True):
        if len(group) >= 10:
            value = correlation(group[outcome].to_numpy(float), group[prediction].to_numpy(float))
            if math.isfinite(value):
                values[key] = value
    return pd.Series(values, dtype=float)


def metrics(frame: pd.DataFrame, prediction: str, outcome: str) -> dict:
    correlations = assay_correlations(frame, prediction, outcome)
    y = frame[outcome].to_numpy(float)
    pred = frame[prediction].to_numpy(float)
    return {
        "rows": int(len(frame)),
        "eligible_assays": int(len(correlations)),
        "macro_assay_pearson": float(correlations.mean()),
        "micro_pearson": correlation(y, pred),
        "micro_mae": float(np.mean(np.abs(y - pred))),
    }


def main() -> None:
    own = pd.read_parquet(PREDICTIONS)
    outcome_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type",
        "split", "pchembl_value_filled",
    ]
    outcomes = pq.read_table(ACTIVITIES, columns=outcome_columns).to_pandas()
    outcomes = outcomes[outcomes["split"].astype(str).str.startswith("test_")].copy()
    keys = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
    frame = own.merge(outcomes, on=keys, how="inner", validate="one_to_one")
    if len(frame) != 21107:
        raise RuntimeError(f"H57 own prediction/outcome intersection is {len(frame)}")
    frame["composite_assay"] = frame["assay_chembl_id"].astype(str) + "|" + frame["standard_type"].astype(str)

    comparators = {}
    comparator_frames = {}
    for name, (filename, expected) in EXPECTED_MD5.items():
        path = BASELINES / filename
        if md5(path) != expected:
            raise RuntimeError(f"comparator MD5 mismatch: {name}")
        baseline = pd.read_csv(path)
        baseline["composite_assay"] = baseline["assay_id"].astype(str) + "|" + baseline["standard_type"].astype(str)
        if len(baseline) != 21107:
            raise RuntimeError(f"unexpected comparator rows for {name}: {len(baseline)}")
        comparator_frames[name] = baseline
        comparators[name] = {
            "overall": metrics(baseline, "pred_pchembl", "pchembl_value"),
            "by_novelty": {
                str(split): metrics(group, "pred_pchembl", "pchembl_value")
                for split, group in baseline.groupby("split", sort=True)
            },
            "by_endpoint": {
                str(endpoint): metrics(group, "pred_pchembl", "pchembl_value")
                for endpoint, group in baseline.groupby("standard_type", sort=True)
            },
        }
    own_results = {
        "overall": metrics(frame, "pred_pchembl", "pchembl_value_filled"),
        "by_novelty": {
            str(split): metrics(group, "pred_pchembl", "pchembl_value_filled")
            for split, group in frame.groupby("split", sort=True)
        },
        "by_endpoint": {
            str(endpoint): metrics(group, "pred_pchembl", "pchembl_value_filled")
            for endpoint, group in frame.groupby("standard_type", sort=True)
        },
    }
    hard_split = "test_sim_0.00_0.35"
    best_overall = max(comparators, key=lambda name: comparators[name]["overall"]["macro_assay_pearson"])
    best_hard = max(comparators, key=lambda name: comparators[name]["by_novelty"][hard_split]["macro_assay_pearson"])
    own_corr = assay_correlations(frame, "pred_pchembl", "pchembl_value_filled")
    baseline_corr = assay_correlations(comparator_frames[best_overall], "pred_pchembl", "pchembl_value")
    paired = pd.concat([own_corr.rename("own"), baseline_corr.rename("baseline")], axis=1).dropna()
    differences = (paired["own"] - paired["baseline"]).to_numpy()
    rng = np.random.default_rng(20260718)
    draws = rng.integers(0, len(differences), size=(10000, len(differences)))
    bootstrap = differences[draws].mean(axis=1)
    interval = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    gates = {
        "overall_at_least_0.25": own_results["overall"]["macro_assay_pearson"] >= 0.25,
        "hardest_at_least_0.14": own_results["by_novelty"][hard_split]["macro_assay_pearson"] >= 0.14,
        "beats_best_released_overall": own_results["overall"]["macro_assay_pearson"] > comparators[best_overall]["overall"]["macro_assay_pearson"],
        "beats_best_released_hardest": own_results["by_novelty"][hard_split]["macro_assay_pearson"] > comparators[best_hard]["by_novelty"][hard_split]["macro_assay_pearson"],
        "overall_gain_bootstrap_lower_positive": interval[0] > 0,
    }
    state = {
        "protocol": "data/protocols/ntab_sealed_test_v1.md",
        "classification": "one_shot_sealed_test_evaluation",
        "prediction_lock_commit": "143622fbc23d232dd4ac077c4f17b2d147eebfd7",
        "outcome_read_count": int(len(outcomes)),
        "own": own_results,
        "released_comparators": comparators,
        "strongest_released_overall": best_overall,
        "strongest_released_hardest": best_hard,
        "overall_paired_assay_delta_ci95": interval,
        "overall_macro_delta_vs_best_released": own_results["overall"]["macro_assay_pearson"] - comparators[best_overall]["overall"]["macro_assay_pearson"],
        "hardest_macro_delta_vs_best_released": own_results["by_novelty"][hard_split]["macro_assay_pearson"] - comparators[best_hard]["by_novelty"][hard_split]["macro_assay_pearson"],
        "gates": gates,
        "h57_status": "PASS" if all(gates.values()) else "FAIL",
        "plots_generated": 0,
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

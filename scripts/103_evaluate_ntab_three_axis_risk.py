#!/usr/bin/env python3
"""Evaluate the frozen H55 three-axis risk score on NTAB validation."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BASE = load_module("h50_base_h55", ROOT / "scripts/99_run_ntab_validation_multismoke.py")
TARGET_MODEL = load_module("h52_target_h55", ROOT / "scripts/101_run_ntab_target_embedding_smoke.py")
ACTIVITIES = ROOT / "external/ntab_data/activities.parquet"
TARGETS = ROOT / "external/ntab_data/targets.parquet"
INPUT = ROOT / "external/ntab_cache/h53_validation_predictions.parquet"
OUTPUT = ROOT / "experiments/h55_ntab_three_axis_risk.json"


def risk_metrics(error: np.ndarray, risk: np.ndarray) -> dict:
    order = np.argsort(risk, kind="mergesort")
    coverages = np.linspace(0.1, 1.0, 19)
    retained = []
    for coverage in coverages:
        count = max(1, int(math.ceil(coverage * len(error))))
        retained.append(float(error[order[:count]].mean()))
    aurc = float(np.mean(retained))
    random_aurc = float(error.mean())
    half = max(1, int(math.ceil(0.5 * len(error))))
    low_half = float(error[order[:half]].mean())
    return {
        "error_spearman": float(spearmanr(risk, error).statistic),
        "aurc": aurc,
        "random_order_aurc": random_aurc,
        "aurc_gain_fraction": (random_aurc - aurc) / random_aurc,
        "low_risk_half_mae": low_half,
        "low_risk_half_gain_fraction": (random_aurc - low_half) / random_aurc,
        "coverage": {f"{coverage:.2f}": value for coverage, value in zip(coverages, retained)},
    }


def main() -> None:
    frame = pd.read_parquet(INPUT).copy()
    hard = frame["max_sim_pre_2022"].to_numpy(float) < 0.35
    frame["pred_router"] = np.where(hard, frame["pred_target_embedding"], frame["pred_target_embedding_s2"])
    metadata_columns = [
        "target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split",
    ]
    pool = pq.ParquetFile(ACTIVITIES).read_row_group(0, columns=metadata_columns).to_pandas()
    small_train = BASE.select_complete_assays(pool, 256000)
    large_train = BASE.select_complete_assays(pool, 768000)
    targets = pq.read_table(TARGETS).to_pandas()
    _, small_oov, small_ids = TARGET_MODEL.target_mapping(small_train, frame, targets)
    _, large_oov, large_ids = TARGET_MODEL.target_mapping(large_train, frame, targets)
    small_set, large_set = set(small_ids), set(large_ids)

    target_deficit = []
    for use_small, target in zip(hard, frame["target_chembl_id"]):
        if use_small:
            target_deficit.append(0.0 if target in small_set else 1.0 - small_oov[target]["cosine"])
        else:
            target_deficit.append(0.0 if target in large_set else 1.0 - large_oov[target]["cosine"])
    frame["axis_ligand_novelty"] = 1.0 - frame["max_sim_pre_2022"].to_numpy(float)
    frame["axis_capacity_disagreement"] = np.abs(
        frame["pred_target_embedding"].to_numpy(float) - frame["pred_target_embedding_s2"].to_numpy(float)
    )
    frame["axis_target_support"] = np.asarray(target_deficit)
    axis_columns = ["axis_ligand_novelty", "axis_capacity_disagreement", "axis_target_support"]
    rank_columns = []
    for column in axis_columns:
        rank_column = f"rank_{column}"
        frame[rank_column] = frame[column].rank(method="average", pct=True)
        rank_columns.append(rank_column)
    frame["risk"] = frame[rank_columns].mean(axis=1)
    error = np.abs(frame["pchembl_value"].to_numpy(float) - frame["pred_router"].to_numpy(float))
    risk = frame["risk"].to_numpy(float)
    primary = risk_metrics(error, risk)

    group_indices = [group.index.to_numpy(np.int64) for _, group in frame.groupby("composite_assay", sort=True)]
    rng = np.random.default_rng(20260718)
    bootstrap = []
    for _ in range(2000):
        sampled = rng.integers(0, len(group_indices), size=len(group_indices))
        indices = np.concatenate([group_indices[index] for index in sampled])
        bootstrap.append(risk_metrics(error[indices], risk[indices])["aurc_gain_fraction"])
    interval = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    axis_diagnostics = {
        column: risk_metrics(error, frame[column].to_numpy(float)) for column in axis_columns
    }
    gates = {
        "spearman_at_least_0.20": primary["error_spearman"] >= 0.20,
        "aurc_gain_at_least_0.05": primary["aurc_gain_fraction"] >= 0.05,
        "low_half_gain_at_least_0.10": primary["low_risk_half_gain_fraction"] >= 0.10,
        "bootstrap_lower_positive": interval[0] > 0,
        "all_axes_active": all(frame[column].nunique() > 1 for column in axis_columns),
    }
    state = {
        "protocol": "data/protocols/ntab_three_axis_risk_v1.md",
        "outcome_firewall": {"ntab_test_outcomes_read": [], "validation_only": True},
        "rows": int(len(frame)),
        "assays": int(frame["composite_assay"].nunique()),
        "primary": primary,
        "assay_bootstrap_aurc_gain_ci95": interval,
        "axis_diagnostics": axis_diagnostics,
        "gates": gates,
        "h55_status": "PASS" if all(gates.values()) else "FAIL",
        "test_risk_lock_authorized": bool(all(gates.values())),
        "plots_generated": 0,
    }
    OUTPUT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

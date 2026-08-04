#!/usr/bin/env python3
"""H81 row-aligned NTAB negative-transfer benchmark for the BIB track."""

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


KEYS = [
    "target_chembl_id",
    "assay_chembl_id",
    "ligand_chembl_id",
    "standard_type",
    "split",
]
METHODS = (
    "absolute",
    "centered",
    "target_embedding",
    "full_seed42",
    "full_seed43",
    "full_seed44",
    "h56",
    "fixed_h63_mean",
    "full_seed_mean",
    "primary",
)
CONTRASTS = (
    ("absolute", "centered"),
    ("centered", "target_embedding"),
    ("full_seed42", "fixed_h63_mean"),
    ("h56", "fixed_h63_mean"),
    ("full_seed42", "full_seed_mean"),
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def correlation(prediction: np.ndarray, outcome: np.ndarray, rank: bool = False) -> float:
    if len(prediction) < 2 or np.std(prediction) == 0 or np.std(outcome) == 0:
        return math.nan
    if rank:
        prediction = pd.Series(prediction).rank(method="average").to_numpy(np.float64)
        outcome = pd.Series(outcome).rank(method="average").to_numpy(np.float64)
    value = float(np.corrcoef(prediction, outcome)[0, 1])
    return value if math.isfinite(value) else math.nan


def metric_row(group: pd.DataFrame, method: str, scope: str) -> dict[str, object]:
    prediction = group[method].to_numpy(np.float64)
    outcome = group.outcome.to_numpy(np.float64)
    error = prediction - outcome
    return {
        "scope": scope,
        "target_chembl_id": str(group.target_chembl_id.iloc[0]),
        "composite_assay": str(group.composite_assay.iloc[0]),
        "endpoint": str(group.standard_type.iloc[0]),
        "rows": int(len(group)),
        "assay_size_quartile": str(group.assay_size_quartile.iloc[0]),
        "target_support_quartile": str(group.target_support_quartile.iloc[0]),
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
    sums = clustered["sum"].to_numpy(np.float64)
    counts = clustered["count"].to_numpy(np.float64)
    if not len(sums):
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(10000, len(sums)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def summarize_method(frame: pd.DataFrame, scope: str, method: str) -> dict[str, float | int]:
    subset = frame.loc[(frame.scope == scope) & (frame.method == method)]
    valid_p = subset.pearson.dropna()
    valid_s = subset.spearman.dropna()
    return {
        "eligible_assays": int(len(valid_p)),
        "macro_assay_pearson": float(valid_p.mean()),
        "macro_assay_spearman": float(valid_s.mean()),
        "mean_assay_mae": float(subset.mae.mean()),
        "mean_assay_rmse": float(subset.rmse.mean()),
    }


def add_quartile(values: pd.Series) -> pd.Series:
    ranked = values.rank(method="first")
    return pd.qcut(ranked, 4, labels=["Q1", "Q2", "Q3", "Q4"])


def aligned(base: pd.DataFrame, path: Path, columns: list[str], label: str) -> pd.DataFrame:
    frame = pq.read_table(path, columns=KEYS + columns).to_pandas()
    if frame.duplicated(KEYS).any():
        raise RuntimeError(f"{label} contains duplicate row keys")
    order = base[KEYS].assign(_row=np.arange(len(base), dtype=np.int64)).merge(
        frame, on=KEYS, how="left", validate="one_to_one"
    ).sort_values("_row", kind="mergesort")
    if len(order) != len(base) or order[columns].isna().any().any():
        raise RuntimeError(f"{label} failed one-to-one row alignment")
    return order[columns].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h50", type=Path, required=True)
    parser.add_argument("--h52", type=Path, required=True)
    parser.add_argument("--h63", type=Path, required=True)
    parser.add_argument("--h64", type=Path, required=True)
    parser.add_argument("--activities", type=Path, required=True)
    parser.add_argument("--ledger-output", type=Path, required=True)
    parser.add_argument("--assay-output", type=Path, required=True)
    parser.add_argument("--contrast-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    base_columns = KEYS + [
        "max_sim_pre_2022",
        "canonical_smiles",
        "composite_assay",
        "pchembl_value",
        "pred_absolute",
        "pred_centered",
    ]
    base = pq.read_table(args.h50, columns=base_columns).to_pandas()
    if len(base) != 22302 or base.duplicated(KEYS).any():
        raise RuntimeError("H81 requires exactly 22,302 unique H50 validation rows")
    ledger = base.rename(
        columns={"pchembl_value": "outcome", "pred_absolute": "absolute", "pred_centered": "centered"}
    )
    h52 = aligned(ledger, args.h52, ["pred_target_embedding"], "H52")
    h63 = aligned(ledger, args.h63, ["pred_h59", "pred_h56", "pred_fixed_mean"], "H63")
    h64 = aligned(
        ledger,
        args.h64,
        [
            "pred_full_seed42",
            "pred_full_seed43",
            "pred_full_seed44",
            "pred_h56",
            "pred_full_seed_mean",
            "pred_primary",
        ],
        "H64",
    )
    ledger["target_embedding"] = h52.pred_target_embedding
    ledger["full_seed42"] = h64.pred_full_seed42
    ledger["full_seed43"] = h64.pred_full_seed43
    ledger["full_seed44"] = h64.pred_full_seed44
    ledger["h56"] = h64.pred_h56
    ledger["fixed_h63_mean"] = h63.pred_fixed_mean
    ledger["full_seed_mean"] = h64.pred_full_seed_mean
    ledger["primary"] = h64.pred_primary

    alias_checks = {
        "h63_h59_equals_h64_seed42": bool(np.array_equal(h63.pred_h59.to_numpy(), h64.pred_full_seed42.to_numpy())),
        "h63_h56_equals_h64_h56": bool(np.array_equal(h63.pred_h56.to_numpy(), h64.pred_h56.to_numpy())),
    }
    if not all(alias_checks.values()):
        raise RuntimeError(f"H81 provenance alias mismatch: {alias_checks}")
    if not np.isfinite(ledger[["outcome", "max_sim_pre_2022", *METHODS]].to_numpy(np.float64)).all():
        raise RuntimeError("H81 ledger contains non-finite outcome, similarity, or prediction")

    train_meta = pq.read_table(args.activities, columns=["target_chembl_id", "standard_type", "split"]).to_pandas()
    train_meta = train_meta.loc[train_meta.split == "train"]
    support = train_meta.groupby(["target_chembl_id", "standard_type"], sort=True).size().rename("target_support")
    ledger = ledger.merge(support, on=["target_chembl_id", "standard_type"], how="left", validate="many_to_one")
    ledger["target_support"] = ledger.target_support.fillna(0).astype(np.int64)
    overall_sizes = ledger.groupby("composite_assay", sort=True).size()
    size_quartiles = add_quartile(overall_sizes).rename("assay_size_quartile")
    target_support = ledger.groupby("target_chembl_id", sort=True).target_support.max()
    support_quartiles = add_quartile(target_support).rename("target_support_quartile")
    ledger = ledger.merge(size_quartiles, left_on="composite_assay", right_index=True, validate="many_to_one")
    ledger = ledger.merge(support_quartiles, left_on="target_chembl_id", right_index=True, validate="many_to_one")

    records: list[dict[str, object]] = []
    scopes = [("ALL", ledger)] + [(split, ledger.loc[ledger.split == split]) for split in NOVELTY_ORDER]
    for scope, scoped in scopes:
        for _, group in scoped.groupby("composite_assay", sort=True):
            if len(group) < 10:
                continue
            for method in METHODS:
                records.append(metric_row(group, method, scope))
    assay = pd.DataFrame.from_records(records)

    contrast_records: list[dict[str, object]] = []
    contrast_pairs: list[pd.DataFrame] = []
    for contrast_index, (parent, enhancement) in enumerate(CONTRASTS):
        for scope in ("ALL", *NOVELTY_ORDER):
            left = assay.loc[(assay.method == parent) & (assay.scope == scope)]
            right = assay.loc[(assay.method == enhancement) & (assay.scope == scope)]
            paired = left.merge(
                right,
                on=[
                    "scope",
                    "target_chembl_id",
                    "composite_assay",
                    "endpoint",
                    "rows",
                    "assay_size_quartile",
                    "target_support_quartile",
                ],
                suffixes=("_parent", "_enhancement"),
                validate="one_to_one",
            ).dropna(subset=["pearson_parent", "pearson_enhancement"])
            paired["parent"] = parent
            paired["enhancement"] = enhancement
            paired["delta_pearson"] = paired.pearson_enhancement - paired.pearson_parent
            paired["delta_spearman"] = paired.spearman_enhancement - paired.spearman_parent
            paired["mae_fraction"] = (paired.mae_enhancement - paired.mae_parent) / paired.mae_parent
            paired["material_harm"] = material_harm(paired.delta_pearson.to_numpy(), paired.mae_fraction.to_numpy())
            paired["material_benefit"] = (paired.delta_pearson > 0.02) & (paired.mae_fraction <= 0.02)
            paired["negative_transfer"] = (paired.delta_pearson < 0) | (paired.mae_fraction > 0)
            contrast_pairs.append(paired)
            delta = paired.delta_pearson.to_numpy(np.float64)
            contrast_records.append(
                {
                    "scope": scope,
                    "parent": parent,
                    "enhancement": enhancement,
                    "paired_assays": int(len(paired)),
                    "mean_delta_pearson": float(np.mean(delta)),
                    "median_delta_pearson": float(np.median(delta)),
                    "mean_delta_spearman": float(paired.delta_spearman.mean()),
                    "mean_mae_fraction": float(paired.mae_fraction.mean()),
                    "negative_transfer_rate": float(paired.negative_transfer.mean()),
                    "material_harm_rate": float(paired.material_harm.mean()),
                    "material_benefit_rate": float(paired.material_benefit.mean()),
                    "wins": int(np.sum(delta > 0)),
                    "ties": int(np.sum(delta == 0)),
                    "losses": int(np.sum(delta < 0)),
                    "target_cluster_bootstrap_delta_pearson_ci95": target_cluster_interval(
                        paired, 81000 + contrast_index * 10 + (0 if scope == "ALL" else NOVELTY_ORDER.index(scope) + 1)
                    ),
                }
            )
    contrasts = pd.DataFrame.from_records(contrast_records)
    paired_raw = pd.concat(contrast_pairs, ignore_index=True)

    method_summary = {
        method: {
            "overall": summarize_method(assay, "ALL", method),
            "by_novelty": {scope: summarize_method(assay, scope, method) for scope in NOVELTY_ORDER},
        }
        for method in METHODS
    }
    seed_rows = assay.loc[(assay.scope == "ALL") & assay.method.isin(["full_seed42", "full_seed43", "full_seed44"])]
    seed_wide = seed_rows.pivot(index=["target_chembl_id", "composite_assay"], columns="method", values="pearson").dropna()
    seed_instability = {
        "eligible_assays": int(len(seed_wide)),
        "mean_range": float((seed_wide.max(axis=1) - seed_wide.min(axis=1)).mean()),
        "median_range": float((seed_wide.max(axis=1) - seed_wide.min(axis=1)).median()),
        "best_seed_counts": {str(k): int(v) for k, v in seed_wide.idxmax(axis=1).value_counts().sort_index().items()},
    }
    overall_contrasts = contrasts.loc[contrasts.scope == "ALL"]
    gates = {
        "exact_22302_rows": len(ledger) == 22302,
        "finite_outcomes_similarities_predictions": True,
        "all_prediction_caches_aligned": True,
        "provenance_aliases_exact": all(alias_checks.values()),
        "five_novelty_tiers": set(ledger.split.astype(str)) == set(NOVELTY_ORDER),
        "at_least_two_endpoints": int(ledger.standard_type.nunique()) >= 2,
        "at_least_500_eligible_overall_assays_each_method": all(
            method_summary[method]["overall"]["eligible_assays"] >= 500 for method in METHODS
        ),
        "every_frozen_contrast_scored": len(overall_contrasts) == len(CONTRASTS),
    }

    for path in (args.ledger_output, args.assay_output, args.contrast_output, args.result_output, args.report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(args.ledger_output, index=False)
    assay.to_csv(args.assay_output, index=False)
    paired_raw.to_csv(args.contrast_output, index=False)
    key_findings = [
        f"{row.enhancement} versus {row.parent}: mean assay Pearson delta {row.mean_delta_pearson:+.4f}, material-harm rate {row.material_harm_rate:.1%}, negative-transfer rate {row.negative_transfer_rate:.1%}."
        for row in overall_contrasts.itertuples(index=False)
    ]
    result = {
        "protocol": "data/protocols/bib_ntab_negative_transfer_benchmark_v1.md",
        "classification": "opened_validation_retrospective_bib_benchmark",
        "inputs_sha256": {str(path): sha256(path) for path in (args.h50, args.h52, args.h63, args.h64)},
        "rows": int(len(ledger)),
        "methods": list(METHODS),
        "contrasts": contrasts.to_dict(orient="records"),
        "method_summary": method_summary,
        "seed_instability": seed_instability,
        "alias_checks": alias_checks,
        "key_findings": key_findings,
        "suggested_next_experiments": [
            "Run the preregistered H82 target-disjoint harm certificate using only H81 label-free features.",
            "If H82 passes opened-test gates, materialize and hash ChEMBL37 predictions before any outcome join.",
            "Add biological target-family and molecule-property strata after identifiers are mapped without changing H81 method ranks.",
        ],
        "outputs": {
            "raw_row_ledger": str(args.ledger_output),
            "raw_assay_metrics": str(args.assay_output),
            "raw_contrast_pairs": str(args.contrast_output),
            "report": str(args.report_output),
        },
        "gates": gates,
        "h81_status": "PASS" if all(gates.values()) else "FAIL",
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H81 BIB NTAB negative-transfer benchmark",
        "",
        f"Status: **{result['h81_status']}**. The ledger contains {len(ledger):,} rows, {len(METHODS)} unique prediction methods, and {method_summary['primary']['overall']['eligible_assays']} eligible overall assays.",
        "",
        "## Key findings",
        "",
        *[f"- {finding}" for finding in key_findings],
        "",
        "## Suggested next experiments",
        "",
        *[f"- {item}" for item in result["suggested_next_experiments"]],
        "",
        "No plots were generated. ChEMBL37 outcomes were not read.",
    ]
    args.report_output.write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h81_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H160: stratified summary for the locked H153 strict target-disjoint run."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
XGB = ROOT / "artifacts/tables/h155_ntab_strict_target_disjoint_xgboost_predictions.parquet"
CNN = ROOT / "artifacts/tables/h159_ntab_strict_target_disjoint_sequence_cnn_predictions.parquet"
STRATA = ROOT / "artifacts/h153_ntab_target_disjoint_inputs/test_assay_strata.csv"
OUT = ROOT / "artifacts/tables/h160_ntab_strict_target_disjoint_summary.csv"
RESULT = ROOT / "experiments/h160_ntab_strict_target_disjoint_summary.json"
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else math.nan


def main() -> None:
    if OUT.exists() or RESULT.exists():
        raise RuntimeError("H160 outputs already exist; refusing to overwrite")
    xgb = pd.read_parquet(XGB)
    cnn = pd.read_parquet(CNN)
    strata = pd.read_csv(STRATA)
    merged = xgb.merge(cnn[[*KEYS, "pred_sequence_cnn"]], on=KEYS, how="inner", validate="one_to_one")
    if len(merged) != 5110:
        raise RuntimeError("H160 model prediction rows are not aligned")
    rows = []
    for assay, group in merged.groupby("composite_assay", sort=True):
        y = group.pchembl.to_numpy(float)
        x = group.pred_ecfp_xgboost.to_numpy(float)
        c = group.pred_sequence_cnn.to_numpy(float)
        x_mae = float(np.mean(np.abs(x - y)))
        c_mae = float(np.mean(np.abs(c - y)))
        rows.append(
            {
                "composite_assay": str(assay),
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "xgboost_pearson": corr(x, y),
                "sequence_cnn_pearson": corr(c, y),
                "delta_pearson_sequence_minus_xgboost": corr(c, y) - corr(x, y),
                "xgboost_mae": x_mae,
                "sequence_cnn_mae": c_mae,
                "mae_fraction_sequence_minus_xgboost": (c_mae - x_mae) / x_mae,
                "sequence_cnn_material_harm": bool((corr(c, y) - corr(x, y) < -0.02) or ((c_mae - x_mae) / x_mae > 0.02)),
            }
        )
    assay = pd.DataFrame.from_records(rows).merge(
        strata[["composite_assay", "family_relation", "ligand_shift_tier", "max_global_sequence_identity"]],
        on="composite_assay", how="left", validate="one_to_one"
    )
    if len(assay) != 100 or assay.family_relation.isna().any() or assay.ligand_shift_tier.isna().any():
        raise RuntimeError("H160 stratum alignment failed")
    records = []
    for dimension, column in (("overall", None), ("family_relation", "family_relation"), ("ligand_shift_tier", "ligand_shift_tier"), ("endpoint", "endpoint")):
        groups = [("ALL", assay)] if column is None else list(assay.groupby(column, sort=True))
        for label, group in groups:
            records.append(
                {
                    "dimension": dimension,
                    "stratum": str(label),
                    "assays": int(len(group)),
                    "targets": int(group.target_chembl_id.nunique()),
                    "mean_xgboost_pearson": float(group.xgboost_pearson.mean()),
                    "mean_sequence_cnn_pearson": float(group.sequence_cnn_pearson.mean()),
                    "mean_delta_pearson_sequence_minus_xgboost": float(group.delta_pearson_sequence_minus_xgboost.mean()),
                    "mean_xgboost_mae": float(group.xgboost_mae.mean()),
                    "mean_sequence_cnn_mae": float(group.sequence_cnn_mae.mean()),
                    "sequence_cnn_material_harm_rate": float(group.sequence_cnn_material_harm.mean()),
                    "max_identity": float(group.max_global_sequence_identity.max()),
                }
            )
    summary = pd.DataFrame.from_records(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT, index=False)
    overall = summary.loc[summary.dimension == "overall"].iloc[0].to_dict()
    state = {
        "protocol": "data/protocols/h160_ntab_strict_target_disjoint_summary_v1.md",
        "classification": "strict_target_disjoint_stratified_model_comparison",
        "assays": 100,
        "targets": int(assay.target_chembl_id.nunique()),
        "test_rows": int(merged.shape[0]),
        "overall": overall,
        "gates": {"same_100_assays": len(assay) == 100, "all_max_identities_below_0p30": bool((assay.max_global_sequence_identity < 0.30).all()), "all_family_and_ligand_strata_present": True},
        "output": str(OUT.relative_to(ROOT)),
        "plots_generated": 0,
    }
    RESULT.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

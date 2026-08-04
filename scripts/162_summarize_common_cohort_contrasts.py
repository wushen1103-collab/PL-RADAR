#!/usr/bin/env python3
"""Target-cluster uncertainty summaries for fixed common-cohort contrasts.

The script is post-prediction: it reads H158's aligned assay and decision
tables, makes no model changes, and reports every contrast in the direction
``enhancement relative to parent``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_contrasts.csv"
DECISIONS = ROOT / "artifacts/tables/h158_ntab_unified_multimodel_decisions.csv"
OUTPUT = ROOT / "artifacts/tables/h162_ntab_common_cohort_contrast_summary.csv"
RESULT = ROOT / "experiments/h162_ntab_common_cohort_contrast_summary.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def target_cluster_ci(frame: pd.DataFrame, column: str, draws: int, seed: int) -> tuple[float, float]:
    grouped = frame.groupby("target_chembl_id", sort=True)[column].agg(["sum", "count"])
    sums, counts = grouped["sum"].to_numpy(float), grouped["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(grouped), size=(draws, len(grouped)))
    distribution = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    return float(np.quantile(distribution, 0.025)), float(np.quantile(distribution, 0.975))


def main() -> None:
    if any(path.exists() for path in (OUTPUT, RESULT)):
        raise RuntimeError("H162 outputs already exist; refusing to overwrite")
    contrasts = pd.read_csv(CONTRASTS)
    decisions = pd.read_csv(DECISIONS)
    if len(contrasts) != 5 * 523 or contrasts.composite_assay.isna().any():
        raise RuntimeError("H162 requires all five row-aligned H158 contrasts")
    rows: list[dict[str, object]] = []
    for offset, ((name, parent, enhancement), frame) in enumerate(contrasts.groupby(["contrast", "parent", "enhancement"], sort=True)):
        decision = decisions.loc[decisions.contrast == name]
        low, high = target_cluster_ci(frame, "delta_pearson", 10000, 162000 + offset)
        rows.append(
            {
                "contrast": name,
                "parent": parent,
                "enhancement": enhancement,
                "assays": int(len(frame)),
                "targets": int(frame.target_chembl_id.nunique()),
                "mean_delta_pearson": float(frame.delta_pearson.mean()),
                "delta_pearson_target_cluster_ci95_low": low,
                "delta_pearson_target_cluster_ci95_high": high,
                "mean_mae_fraction": float(frame.mae_fraction.mean()),
                "material_harm_rate": float(frame.material_harm.mean()),
                "negative_transfer_rate": float(frame.negative_transfer.mean()),
                "decision_eligible_assays_n20": int(len(decision)),
                "harmful_decision_flip_rate": float(decision.harmful_decision_flip.mean()),
            }
        )
    summary = pd.DataFrame.from_records(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT, index=False)
    result = {
        "classification": "post_prediction_common_cohort_contrast_summary",
        "contrast_file": str(CONTRASTS.relative_to(ROOT)),
        "contrast_sha256": sha256(CONTRASTS),
        "decision_file": str(DECISIONS.relative_to(ROOT)),
        "decision_sha256": sha256(DECISIONS),
        "target_cluster_bootstrap_draws": 10000,
        "direction": "enhancement relative to parent",
        "rows": summary.to_dict(orient="records"),
        "gates": {"five_contrasts": len(summary) == 5, "all_contrasts_have_523_assays": bool((summary.assays == 523).all()), "no_training_or_hyperparameter_selection": True, "no_plots_generated": True},
        "output": str(OUTPUT.relative_to(ROOT)),
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

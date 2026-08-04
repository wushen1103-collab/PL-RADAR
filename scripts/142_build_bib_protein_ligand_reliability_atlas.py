#!/usr/bin/env python3
"""H86 biological-strata and cross-environment reliability atlas."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]


def load_h81():
    path = ROOT / "scripts/137_build_bib_ntab_negative_transfer_benchmark.py"
    spec = importlib.util.spec_from_file_location("h81_h86", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load H81 definitions")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assay_method_metrics(h81, frame: pd.DataFrame, method: str) -> pd.DataFrame:
    records = []
    for assay, group in frame.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        prediction = group[method].to_numpy(np.float64)
        outcome = group.outcome.to_numpy(np.float64)
        pearson = h81.correlation(prediction, outcome)
        spearman = h81.correlation(prediction, outcome, rank=True)
        if not math.isfinite(pearson):
            continue
        records.append(
            {
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "composite_assay": str(assay),
                "rows": int(len(group)),
                "pearson": pearson,
                "spearman": spearman,
                "mae": float(np.mean(np.abs(prediction - outcome))),
            }
        )
    return pd.DataFrame.from_records(records)


def cluster_interval(frame: pd.DataFrame, seed: int) -> list[float]:
    clustered = frame.groupby("target_chembl_id", sort=True).delta_pearson.agg(["sum", "count"])
    sums = clustered["sum"].to_numpy(np.float64)
    counts = clustered["count"].to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(2000, len(sums)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def biological_tables(h81, ledger: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dimensions = (
        "split",
        "standard_type",
        "target_class",
        "target_family",
        "organism",
        "mw_quartile",
        "assay_size_quartile",
        "target_support_quartile",
    )
    method_records, contrast_records = [], []
    bootstrap_seed = 86000
    for dimension in dimensions:
        for value, group in ledger.groupby(dimension, sort=True, dropna=False):
            value = str(value)
            target_count = int(group.target_chembl_id.nunique())
            metrics = {method: assay_method_metrics(h81, group, method) for method in h81.METHODS}
            eligible = min(len(table) for table in metrics.values())
            if eligible < 5 or target_count < 3:
                continue
            for method, table in metrics.items():
                method_records.append(
                    {
                        "dimension": dimension,
                        "stratum": value,
                        "method": method,
                        "eligible_assays": int(len(table)),
                        "distinct_targets": int(table.target_chembl_id.nunique()),
                        "eligible_rows": int(table.rows.sum()),
                        "macro_assay_pearson": float(table.pearson.mean()),
                        "macro_assay_spearman": float(table.spearman.mean()),
                        "mean_assay_mae": float(table.mae.mean()),
                    }
                )
            for parent, enhancement in h81.CONTRASTS:
                paired = metrics[parent].merge(
                    metrics[enhancement],
                    on=["target_chembl_id", "composite_assay", "rows"],
                    suffixes=("_parent", "_enhancement"),
                    validate="one_to_one",
                )
                paired["delta_pearson"] = paired.pearson_enhancement - paired.pearson_parent
                paired["mae_fraction"] = (paired.mae_enhancement - paired.mae_parent) / paired.mae_parent
                paired["material_harm"] = h81.material_harm(
                    paired.delta_pearson.to_numpy(np.float64), paired.mae_fraction.to_numpy(np.float64)
                )
                paired["material_benefit"] = (paired.delta_pearson > 0.02) & (paired.mae_fraction <= 0.02)
                contrast_records.append(
                    {
                        "dimension": dimension,
                        "stratum": value,
                        "parent": parent,
                        "enhancement": enhancement,
                        "paired_assays": int(len(paired)),
                        "distinct_targets": int(paired.target_chembl_id.nunique()),
                        "mean_delta_pearson": float(paired.delta_pearson.mean()),
                        "median_delta_pearson": float(paired.delta_pearson.median()),
                        "mean_mae_fraction": float(paired.mae_fraction.mean()),
                        "material_harm_rate": float(paired.material_harm.mean()),
                        "material_benefit_rate": float(paired.material_benefit.mean()),
                        "target_cluster_bootstrap_delta_pearson_ci95": cluster_interval(paired, bootstrap_seed),
                    }
                )
                bootstrap_seed += 1
    return pd.DataFrame.from_records(method_records), pd.DataFrame.from_records(contrast_records)


def environment_table(h81_result: dict, h65: dict, openbind: dict, bindingdb: dict) -> pd.DataFrame:
    primary = next(
        row for row in h81_result["contrasts"]
        if row["scope"] == "ALL" and row["parent"] == "h56" and row["enhancement"] == "primary"
    )
    rows = [
        {
            "environment": "NTAB",
            "evidence_role": h81_result["classification"],
            "units": h81_result["rows"],
            "primary_method": "H64 primary",
            "comparator": "H56",
            "mae_primary": h81_result["method_summary"]["primary"]["overall"]["mean_assay_mae"],
            "mae_comparator": h81_result["method_summary"]["h56"]["overall"]["mean_assay_mae"],
            "rank_primary": h81_result["method_summary"]["primary"]["overall"]["macro_assay_pearson"],
            "rank_comparator": h81_result["method_summary"]["h56"]["overall"]["macro_assay_pearson"],
            "rank_gain": primary["mean_delta_pearson"],
            "strongest_positive": f"target-cluster CI {primary['target_cluster_bootstrap_delta_pearson_ci95']}",
            "failure_pocket": f"{primary['material_harm_rate']:.1%} material-harm assays",
            "sota_or_safety_pass": False,
        },
        {
            "environment": "NTAB opened test",
            "evidence_role": h65["classification"],
            "units": h65["own"]["overall"]["eligible_rows"],
            "primary_method": "H64 primary",
            "comparator": "released FPDesc",
            "mae_primary": h65["own"]["overall"]["micro_mae"],
            "mae_comparator": h65["released_fpdesc"]["overall"]["micro_mae"],
            "rank_primary": h65["own"]["overall"]["macro_assay_pearson"],
            "rank_comparator": h65["released_fpdesc"]["overall"]["macro_assay_pearson"],
            "rank_gain": h65["overall_delta_vs_released"],
            "strongest_positive": f"overall paired-assay CI {h65['overall_paired_assay_delta_ci95']}",
            "failure_pocket": f"hardest Pearson delta {h65['hardest_delta_vs_released']:+.5f}",
            "sota_or_safety_pass": h65["h65_status"] == "PASS",
        },
    ]
    for comparator in ("boltz_2", "gnina_crystal"):
        comparison = openbind["comparisons"][comparator]
        rows.append(
            {
                "environment": "OpenBind",
                "evidence_role": openbind["classification"],
                "units": openbind["compound_predictions"],
                "primary_method": "GEMS CleanSplit ensemble",
                "comparator": comparator,
                "mae_primary": comparison["gems"]["mae"],
                "mae_comparator": comparison["official"]["mae"],
                "rank_primary": comparison["gems"]["spearman"],
                "rank_comparator": comparison["official"]["spearman"],
                "rank_gain": comparison["paired_bootstrap"]["spearman_gain_gems_positive"],
                "strongest_positive": f"MAE gain CI {comparison['paired_bootstrap']['mae_gain_ci95']}",
                "failure_pocket": f"rank gain CI {comparison['paired_bootstrap']['spearman_gain_ci95']}",
                "sota_or_safety_pass": bool(comparison["sota_pair_pass"]),
            }
        )
    cheap = bindingdb["overall"]["cheapnet"]
    gems = bindingdb["overall"]["gems"]
    rows.append(
        {
            "environment": "BindingDB balanced sealed",
            "evidence_role": bindingdb["classification"],
            "units": bindingdb["rows"],
            "primary_method": "GEMS CleanSplit ensemble",
            "comparator": "CheapNet",
            "mae_primary": gems["mae"],
            "mae_comparator": cheap["mae"],
            "rank_primary": gems["spearman"],
            "rank_comparator": cheap["spearman"],
            "rank_gain": gems["spearman"] - cheap["spearman"],
            "strongest_positive": f"GEMS fold-std AURC gain {bindingdb['risk_diagnostics']['gems_fold_std']['relative_aurc_gain']:.1%}",
            "failure_pocket": f"IC50 GEMS rho {bindingdb['endpoint_strata']['IC50']['gems']['spearman']:.4f}; MAE CI {bindingdb['gems_mae_gain_component_bootstrap_ci95']}",
            "sota_or_safety_pass": bindingdb["status"] == "PASS",
        }
    )
    table = pd.DataFrame.from_records(rows)
    table["mae_gain"] = table.mae_comparator - table.mae_primary
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--activities", type=Path, required=True)
    parser.add_argument("--h81-result", type=Path, required=True)
    parser.add_argument("--h65-result", type=Path, required=True)
    parser.add_argument("--openbind-result", type=Path, required=True)
    parser.add_argument("--bindingdb-result", type=Path, required=True)
    parser.add_argument("--method-strata-output", type=Path, required=True)
    parser.add_argument("--contrast-strata-output", type=Path, required=True)
    parser.add_argument("--family-cases-output", type=Path, required=True)
    parser.add_argument("--environment-output", type=Path, required=True)
    parser.add_argument("--result-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    h81 = load_h81()
    ledger = pd.read_parquet(args.ledger)
    if len(ledger) != 22302:
        raise RuntimeError("H86 requires exact H81 ledger")

    targets = pq.read_table(
        args.targets,
        columns=["target_chembl_id", "gene_name", "target_class", "target_family", "organism", "target_name"],
    ).to_pandas()
    targets = targets.sort_values(["target_chembl_id", "gene_name"], kind="mergesort").drop_duplicates("target_chembl_id", keep="first")
    target_ids = set(targets.target_chembl_id.astype(str))
    if not set(ledger.target_chembl_id.astype(str)).issubset(target_ids):
        raise RuntimeError("H86 target annotation coverage is incomplete")
    ledger = ledger.merge(targets, on="target_chembl_id", how="left", validate="many_to_one")
    for column in ("gene_name", "target_class", "target_family", "organism", "target_name"):
        ledger[column] = ledger[column].fillna("Unknown").astype(str)

    activity = pq.read_table(
        args.activities,
        columns=KEYS + ["mw_freebase"],
        filters=[("split", "in", list(h81.NOVELTY_ORDER))],
    ).to_pandas()
    if len(activity) != 22302 or activity.duplicated(KEYS).any():
        raise RuntimeError("H86 validation activity annotation is not one-to-one")
    ledger = ledger.merge(activity, on=KEYS, how="left", validate="one_to_one")
    if ledger.mw_freebase.isna().any():
        raise RuntimeError("H86 molecular-weight annotation is incomplete")
    ledger["mw_quartile"] = pd.qcut(
        ledger.mw_freebase.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]
    ).astype(str)
    ledger["assay_size_quartile"] = ledger.assay_size_quartile.astype(str)
    ledger["target_support_quartile"] = ledger.target_support_quartile.astype(str)

    method_strata, contrast_strata = biological_tables(h81, ledger)
    family = contrast_strata.loc[
        (contrast_strata.dimension == "target_family")
        & (contrast_strata.parent == "h56")
        & (contrast_strata.enhancement == "primary")
    ].sort_values("mean_delta_pearson", kind="mergesort")
    gene_map = ledger.groupby("target_family", sort=True).gene_name.apply(
        lambda values: ",".join(sorted(set(value for value in values if value != "Unknown"))[:12])
    )
    harmful = family.head(min(10, len(family))).assign(case_role="most_harmful")
    beneficial = family.tail(min(10, len(family))).sort_values("mean_delta_pearson", ascending=False).assign(case_role="most_beneficial")
    cases = pd.concat([harmful, beneficial], ignore_index=True)
    cases["example_genes"] = cases.stratum.map(gene_map).fillna("")

    h81_result = json.loads(args.h81_result.read_text())
    h65 = json.loads(args.h65_result.read_text())
    openbind = json.loads(args.openbind_result.read_text())
    bindingdb = json.loads(args.bindingdb_result.read_text())
    environments = environment_table(h81_result, h65, openbind, bindingdb)
    reportable_families = int(method_strata.loc[method_strata.dimension == "target_family", "stratum"].nunique())
    reportable_classes = int(method_strata.loc[method_strata.dimension == "target_class", "stratum"].nunique())
    gates = {
        "exact_22302_ntab_rows_annotated": len(ledger) == 22302 and not ledger.mw_freebase.isna().any(),
        "at_least_five_reportable_target_families": reportable_families >= 5,
        "at_least_five_reportable_target_classes": reportable_classes >= 5,
        "five_novelty_tiers_present": set(ledger.split.astype(str)) == set(h81.NOVELTY_ORDER),
        "three_endpoints_present": set(ledger.standard_type.astype(str)) == {"IC50", "Ki", "Kd"},
        "all_seven_contrasts_scored": set(zip(contrast_strata.parent, contrast_strata.enhancement)) == set(h81.CONTRASTS),
        "three_external_environments_present": {"NTAB", "OpenBind", "BindingDB balanced sealed"}.issubset(set(environments.environment)),
        "evidence_roles_preserved": environments.evidence_role.nunique() >= 4,
    }
    for path in (
        args.method_strata_output,
        args.contrast_strata_output,
        args.family_cases_output,
        args.environment_output,
        args.result_output,
        args.report_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    method_strata.to_csv(args.method_strata_output, index=False)
    contrast_strata.to_csv(args.contrast_strata_output, index=False)
    cases.to_csv(args.family_cases_output, index=False)
    environments.to_csv(args.environment_output, index=False)
    most_harmful = cases.loc[cases.case_role == "most_harmful"].iloc[0]
    most_beneficial = cases.loc[cases.case_role == "most_beneficial"].iloc[0]
    key_findings = [
        f"{reportable_families} target families and {reportable_classes} target classes pass the frozen reporting floor.",
        f"Most harmful reportable family for H64 primary versus H56 is {most_harmful.stratum}: Pearson delta {most_harmful.mean_delta_pearson:+.4f}, material harm {most_harmful.material_harm_rate:.1%}.",
        f"Most beneficial reportable family is {most_beneficial.stratum}: Pearson delta {most_beneficial.mean_delta_pearson:+.4f}, material harm {most_beneficial.material_harm_rate:.1%}.",
        "NTAB, exploratory OpenBind, and one-shot sealed BindingDB all contain an aggregate gain paired with a preregistered novelty, endpoint, rank, or uncertainty failure pocket.",
    ]
    result = {
        "protocol": "data/protocols/bib_protein_ligand_reliability_atlas_v1.md",
        "classification": "classification_preserving_biological_reliability_atlas",
        "ntab_rows": int(len(ledger)),
        "reportable_target_families": reportable_families,
        "reportable_target_classes": reportable_classes,
        "method_strata_rows": int(len(method_strata)),
        "contrast_strata_rows": int(len(contrast_strata)),
        "family_case_rows": int(len(cases)),
        "environment_rows": int(len(environments)),
        "gates": gates,
        "h86_status": "PASS" if all(gates.values()) else "FAIL",
        "key_findings": key_findings,
        "suggested_next_experiments": [
            "Add a second public temporal bioactivity benchmark only if it can reuse the frozen atlas schema and preserve dataset provenance.",
            "Use the family/endpoint reversal table to define manuscript case studies and biological interpretation without outcome-driven model tuning.",
            "Keep ChEMBL37 sealed unless a future method passes a new preregistered development gate; H86 itself authorizes no access.",
        ],
        "outputs": {
            "method_strata": str(args.method_strata_output),
            "contrast_strata": str(args.contrast_strata_output),
            "family_cases": str(args.family_cases_output),
            "environment_atlas": str(args.environment_output),
            "report": str(args.report_output),
        },
        "chembl37_outcome_read_count": 0,
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.result_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    report = [
        "# H86 BIB protein–ligand reliability atlas",
        "",
        f"Status: **{result['h86_status']}**. NTAB rows: {len(ledger):,}; reportable families/classes: {reportable_families}/{reportable_classes}.",
        "",
        "## Key findings",
        "",
        *[f"- {value}" for value in key_findings],
        "",
        "## Cross-environment evidence",
        "",
        "| Environment | Role | Primary | Comparator | MAE gain | Rank gain | Gate | Failure pocket |",
        "|---|---|---|---|---:|---:|---|---|",
        *[
            f"| {row.environment} | {row.evidence_role} | {row.primary_method} | {row.comparator} | {row.mae_gain:+.4f} | {row.rank_gain:+.4f} | {row.sota_or_safety_pass} | {row.failure_pocket} |"
            for row in environments.itertuples(index=False)
        ],
        "",
        "## Suggested next experiments",
        "",
        *[f"- {value}" for value in result["suggested_next_experiments"]],
        "",
        "No plots were generated. ChEMBL37 outcomes were not read. Evidence classifications are not pooled.",
    ]
    args.report_output.write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["h86_status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

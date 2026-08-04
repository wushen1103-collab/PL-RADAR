#!/usr/bin/env python3
"""H149: extend the frozen H81 ledger with continuous reliability analyses.

This analysis is deliberately post-prediction: it never trains or tunes a
predictor, and it evaluates only the row-aligned H81 validation ledger.  It
adds the quantities that are absent from H145/H148: continuous assay-level
chemical-shift descriptors, target-disjoint harm modelling, seed agreement,
joint bootstrap harm classes, and decision metrics over several screening
budgets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["target_chembl_id", "assay_chembl_id", "ligand_chembl_id", "standard_type", "split"]
FRACTIONS = (0.01, 0.03, 0.05, 0.10, 0.20)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return math.nan
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else math.nan


def assay_metrics(group: pd.DataFrame, parent: str, enhancement: str) -> dict[str, float | bool]:
    y = group.outcome.to_numpy(np.float64)
    parent_values = group[parent].to_numpy(np.float64)
    enhancement_values = group[enhancement].to_numpy(np.float64)
    parent_mae = float(np.mean(np.abs(y - parent_values)))
    enhancement_mae = float(np.mean(np.abs(y - enhancement_values)))
    delta = finite_corr(enhancement_values, y) - finite_corr(parent_values, y)
    mae_fraction = (enhancement_mae - parent_mae) / parent_mae if parent_mae > 0 else math.nan
    return {
        "pearson_parent": finite_corr(parent_values, y),
        "pearson_enhancement": finite_corr(enhancement_values, y),
        "mae_parent": parent_mae,
        "mae_enhancement": enhancement_mae,
        "delta_pearson": delta,
        "mae_fraction": mae_fraction,
        "material_harm": bool((delta < -0.02) or (mae_fraction > 0.02)),
    }


def scaffold_and_properties(item: tuple[str, str]) -> tuple[str, str, np.ndarray, np.ndarray]:
    ligand_id, smiles = item
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"invalid SMILES for {ligand_id}")
    # A few source records carry an invalid double-bond stereo annotation in
    # the current RDKit build.  Scaffold novelty is topological, so strip only
    # stereochemistry before Murcko extraction and retain the original molecule
    # for the fingerprint and physicochemical descriptors below.
    topology = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(topology)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=topology, includeChirality=False)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fingerprint = generator.GetFingerprint(molecule)
    vector = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, vector)
    properties = np.asarray(
        [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            Descriptors.TPSA(molecule),
            float(Lipinski.HeavyAtomCount(molecule)),
            float(Lipinski.RingCount(molecule)),
            float(Lipinski.NumHDonors(molecule)),
            float(Lipinski.NumHAcceptors(molecule)),
        ],
        dtype=np.float64,
    )
    return str(ligand_id), scaffold, vector, properties


def scaffold_only(item: tuple[str, str]) -> str:
    """Return a train scaffold without serializing unused fingerprint arrays."""
    _, smiles = item
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError("invalid training SMILES")
    topology = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(topology)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=topology, includeChirality=False)


def pair_diversity(matrix: np.ndarray, seed: int) -> float:
    if len(matrix) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    n_pairs = min(512, len(matrix) * (len(matrix) - 1) // 2)
    if n_pairs == 0:
        return 0.0
    left = rng.integers(0, len(matrix), size=n_pairs)
    right = rng.integers(0, len(matrix), size=n_pairs)
    unequal = left != right
    left, right = left[unequal], right[unequal]
    if not len(left):
        return 0.0
    intersections = np.logical_and(matrix[left] > 0, matrix[right] > 0).sum(axis=1)
    unions = np.logical_or(matrix[left] > 0, matrix[right] > 0).sum(axis=1)
    similarity = intersections / np.maximum(unions, 1)
    return float(1.0 - np.mean(similarity))


def build_assay_descriptors(ledger: pd.DataFrame, activities: pd.DataFrame, workers: int) -> pd.DataFrame:
    train = activities.loc[activities.split.astype(str) == "train"].copy()
    required = {"target_chembl_id", "standard_type", "ligand_chembl_id", "canonical_smiles"}
    missing = required - set(train.columns)
    if missing:
        raise RuntimeError(f"training activities missing columns: {sorted(missing)}")
    ligand_table = ledger[["ligand_chembl_id", "canonical_smiles"]].drop_duplicates("ligand_chembl_id")
    if ligand_table.canonical_smiles.isna().any():
        raise RuntimeError("H149 validation ledger has missing canonical SMILES")
    tasks = [(str(row.ligand_chembl_id), str(row.canonical_smiles)) for row in ligand_table.itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(scaffold_and_properties, tasks, chunksize=128))
    feature_ids = [record[0] for record in records]
    scaffold_by_ligand = {record[0]: record[1] for record in records}
    fingerprint_by_ligand = {record[0]: record[2] for record in records}
    property_by_ligand = {record[0]: record[3] for record in records}
    if set(feature_ids) != set(ledger.ligand_chembl_id.astype(str)):
        raise RuntimeError("H149 ligand feature coverage mismatch")

    # Global scaffold novelty is fit from train records only; target-endpoint
    # support and exact ligand novelty retain the assay-specific context.
    train_unique = train[["ligand_chembl_id", "canonical_smiles"]].drop_duplicates("ligand_chembl_id")
    train_tasks = [(str(row.ligand_chembl_id), str(row.canonical_smiles)) for row in train_unique.itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train_scaffolds = set(pool.map(scaffold_only, train_tasks, chunksize=256))
    train_ligands = set(train.ligand_chembl_id.astype(str))
    triple = set(
        zip(
            train.target_chembl_id.astype(str),
            train.standard_type.astype(str),
            train.ligand_chembl_id.astype(str),
        )
    )
    support = (
        train.groupby(["target_chembl_id", "standard_type"], sort=True)
        .agg(train_rows=("ligand_chembl_id", "size"), train_ligands=("ligand_chembl_id", "nunique"))
        .reset_index()
        .rename(columns={"standard_type": "endpoint"})
    )
    assay_rows: list[dict[str, object]] = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        ligands = group.ligand_chembl_id.astype(str).to_numpy()
        matrix = np.stack([fingerprint_by_ligand[ligand] for ligand in ligands])
        prop = np.stack([property_by_ligand[ligand] for ligand in ligands])
        target = str(group.target_chembl_id.iloc[0])
        endpoint = str(group.standard_type.iloc[0])
        exact_target_endpoint_novel = np.asarray(
            [(target, endpoint, ligand) not in triple for ligand in ligands], dtype=float
        )
        global_novel = np.asarray([ligand not in train_ligands for ligand in ligands], dtype=float)
        unseen_scaffold = np.asarray([scaffold_by_ligand[ligand] not in train_scaffolds for ligand in ligands], dtype=float)
        metrics = assay_metrics(group, "h56", "primary")
        seed_value = int(hashlib.sha256(str(assay).encode()).hexdigest()[:8], 16)
        assay_rows.append(
            {
                "target_chembl_id": target,
                "composite_assay": str(assay),
                "endpoint": endpoint,
                "rows": int(len(group)),
                **metrics,
                "nearest_train_tanimoto_mean": float(group.max_sim_pre_2022.mean()),
                "nearest_train_tanimoto_min": float(group.max_sim_pre_2022.min()),
                "nearest_train_tanimoto_sd": float(group.max_sim_pre_2022.std(ddof=0)),
                "global_unseen_ligand_fraction": float(global_novel.mean()),
                "target_endpoint_unseen_ligand_fraction": float(exact_target_endpoint_novel.mean()),
                "global_unseen_scaffold_fraction": float(unseen_scaffold.mean()),
                "within_assay_chemical_diversity": pair_diversity(matrix, seed_value),
                "mean_molwt": float(prop[:, 0].mean()),
                "mean_logp": float(prop[:, 1].mean()),
                "mean_tpsa": float(prop[:, 2].mean()),
                "mean_heavy_atoms": float(prop[:, 3].mean()),
                "mean_ring_count": float(prop[:, 4].mean()),
                "mean_hbd": float(prop[:, 5].mean()),
                "mean_hba": float(prop[:, 6].mean()),
            }
        )
    result = pd.DataFrame.from_records(assay_rows).merge(
        support, on=["target_chembl_id", "endpoint"], how="left", validate="many_to_one"
    )
    result[["train_rows", "train_ligands"]] = result[["train_rows", "train_ligands"]].fillna(0).astype(int)
    result["log_train_rows"] = np.log1p(result.train_rows)
    result["log_train_ligands"] = np.log1p(result.train_ligands)
    if len(result) < 500 or result.duplicated("composite_assay").any():
        raise RuntimeError("H149 failed assay descriptor integrity")
    return result.sort_values("composite_assay", kind="mergesort").reset_index(drop=True)


def target_disjoint_mechanism(assay: pd.DataFrame, permutations: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    predictors = [
        "nearest_train_tanimoto_mean",
        "nearest_train_tanimoto_sd",
        "target_endpoint_unseen_ligand_fraction",
        "global_unseen_scaffold_fraction",
        "within_assay_chemical_diversity",
        "log_train_rows",
        "mean_molwt",
        "mean_logp",
        "mean_tpsa",
        "mean_ring_count",
    ]
    endpoint = pd.get_dummies(assay.endpoint.astype(str), prefix="endpoint", dtype=float)
    x = pd.concat([assay[predictors].astype(float), endpoint], axis=1)
    y = assay.material_harm.astype(int).to_numpy()
    groups = assay.target_chembl_id.astype(str).to_numpy()
    if len(np.unique(groups)) < 5 or len(np.unique(y)) != 2:
        raise RuntimeError("H149 target-disjoint mechanism model lacks target or harm-class breadth")
    splitter = GroupKFold(n_splits=5)
    probability = np.full(len(assay), np.nan)
    delta_prediction = np.full(len(assay), np.nan)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups)):
        scaler = StandardScaler()
        train_x = scaler.fit_transform(x.iloc[train_idx])
        test_x = scaler.transform(x.iloc[test_idx])
        classifier = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced", random_state=149)
        classifier.fit(train_x, y[train_idx])
        probability[test_idx] = classifier.predict_proba(test_x)[:, 1]
        regressor = Ridge(alpha=1.0)
        regressor.fit(train_x, assay.delta_pearson.iloc[train_idx].to_numpy(float))
        delta_prediction[test_idx] = regressor.predict(test_x)
        rows.append(
            {
                "fold": fold,
                "train_targets": int(len(np.unique(groups[train_idx]))),
                "test_targets": int(len(np.unique(groups[test_idx]))),
                "test_assays": int(len(test_idx)),
                "harm_rate": float(y[test_idx].mean()),
                "roc_auc": float(roc_auc_score(y[test_idx], probability[test_idx])) if len(np.unique(y[test_idx])) == 2 else math.nan,
                "average_precision": float(average_precision_score(y[test_idx], probability[test_idx])),
                "brier": float(brier_score_loss(y[test_idx], probability[test_idx])),
                "delta_pearson_correlation": finite_corr(assay.delta_pearson.iloc[test_idx].to_numpy(float), delta_prediction[test_idx]),
            }
        )
    if not np.isfinite(probability).all():
        raise RuntimeError("H149 OOF probability incompleteness")
    assay = assay.copy()
    assay["target_disjoint_harm_probability"] = probability
    assay["target_disjoint_delta_pearson_prediction"] = delta_prediction
    coefficients = []
    scaler = StandardScaler()
    full_x = scaler.fit_transform(x)
    classifier = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced", random_state=149)
    classifier.fit(full_x, y)
    for feature, value in zip(x.columns, classifier.coef_[0]):
        coefficients.append({"analysis": "standardized_logistic_coefficient", "feature": str(feature), "value": float(value)})

    baseline_auc = float(roc_auc_score(y, probability))
    rng = np.random.default_rng(149)
    for column_index, feature in enumerate(x.columns):
        shuffled = x.copy()
        shuffled.iloc[:, column_index] = rng.permutation(shuffled.iloc[:, column_index].to_numpy())
        # Evaluation-only permutation: the locked OOF predictions are preserved,
        # so this is a descriptive association diagnostic rather than a refit.
        association = finite_corr(shuffled.iloc[:, column_index].to_numpy(float), probability)
        coefficients.append({"analysis": "oof_probability_feature_correlation", "feature": str(feature), "value": association})

    null_auc = []
    for seed in range(permutations):
        permuted = np.random.default_rng(149000 + seed).permutation(y)
        scores = np.full(len(assay), np.nan)
        for train_idx, test_idx in splitter.split(x, permuted, groups):
            scaler = StandardScaler()
            train_x = scaler.fit_transform(x.iloc[train_idx])
            test_x = scaler.transform(x.iloc[test_idx])
            model = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced", random_state=149 + seed)
            model.fit(train_x, permuted[train_idx])
            scores[test_idx] = model.predict_proba(test_x)[:, 1]
        if len(np.unique(permuted)) == 2:
            null_auc.append(float(roc_auc_score(permuted, scores)))
    null_auc = np.asarray(null_auc, dtype=float)
    summary = {
        "classification": "target_disjoint_assay_level_explanatory_analysis",
        "assays": int(len(assay)),
        "targets": int(len(np.unique(groups))),
        "harm_rate": float(y.mean()),
        "oof_roc_auc": baseline_auc,
        "oof_average_precision": float(average_precision_score(y, probability)),
        "oof_brier": float(brier_score_loss(y, probability)),
        "oof_delta_pearson_correlation": finite_corr(assay.delta_pearson.to_numpy(float), delta_prediction),
        "label_permutations": int(len(null_auc)),
        "permutation_auc_ci95": [float(v) for v in np.quantile(null_auc, [0.025, 0.975])],
        "permutation_p_auc_at_least_observed": float((1 + np.sum(null_auc >= baseline_auc)) / (1 + len(null_auc))),
    }
    return assay, pd.DataFrame.from_records(rows + coefficients), summary


def seed_agreement(ledger: pd.DataFrame) -> pd.DataFrame:
    effects = {}
    for seed in (42, 43, 44):
        enhancement = f"seed{seed}_blend"
        ledger[enhancement] = (ledger.h56.to_numpy(float) + ledger[f"full_seed{seed}"].to_numpy(float)) / 2.0
        rows = []
        for assay, group in ledger.groupby("composite_assay", sort=True):
            if len(group) >= 10:
                rows.append({"composite_assay": str(assay), **assay_metrics(group, "h56", enhancement)})
        effects[seed] = pd.DataFrame.from_records(rows).set_index("composite_assay")
    records = []
    for left in (42, 43, 44):
        for right in (42, 43, 44):
            if left >= right:
                continue
            common = effects[left].join(effects[right], lsuffix="_left", rsuffix="_right", how="inner")
            left_harm = set(common.index[common.material_harm_left])
            right_harm = set(common.index[common.material_harm_right])
            union = len(left_harm | right_harm)
            records.append(
                {
                    "seed_left": left,
                    "seed_right": right,
                    "assays": int(len(common)),
                    "delta_pearson_effect_correlation": finite_corr(common.delta_pearson_left.to_numpy(float), common.delta_pearson_right.to_numpy(float)),
                    "mae_fraction_effect_correlation": finite_corr(common.mae_fraction_left.to_numpy(float), common.mae_fraction_right.to_numpy(float)),
                    "harm_jaccard": float(len(left_harm & right_harm) / union) if union else 1.0,
                    "harm_left_rate": float(common.material_harm_left.mean()),
                    "harm_right_rate": float(common.material_harm_right.mean()),
                }
            )
    return pd.DataFrame.from_records(records)


def joint_bootstrap_harm(ledger: pd.DataFrame, bootstraps: int) -> pd.DataFrame:
    rng = np.random.default_rng(149)
    records = []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 10:
            continue
        y = group.outcome.to_numpy(float)
        parent = group.h56.to_numpy(float)
        enhancement = group.primary.to_numpy(float)
        draws = rng.integers(0, len(group), size=(bootstraps, len(group)))
        y_draw = y[draws]
        parent_draw = parent[draws]
        enhancement_draw = enhancement[draws]
        parent_centered = parent_draw - parent_draw.mean(axis=1, keepdims=True)
        enhancement_centered = enhancement_draw - enhancement_draw.mean(axis=1, keepdims=True)
        y_centered = y_draw - y_draw.mean(axis=1, keepdims=True)
        corr_parent = (parent_centered * y_centered).sum(axis=1) / np.sqrt(
            np.maximum((parent_centered**2).sum(axis=1) * (y_centered**2).sum(axis=1), 1e-12)
        )
        corr_enhancement = (enhancement_centered * y_centered).sum(axis=1) / np.sqrt(
            np.maximum((enhancement_centered**2).sum(axis=1) * (y_centered**2).sum(axis=1), 1e-12)
        )
        delta = corr_enhancement - corr_parent
        parent_mae = np.abs(parent_draw - y_draw).mean(axis=1)
        mae_fraction = (np.abs(enhancement_draw - y_draw).mean(axis=1) - parent_mae) / np.maximum(parent_mae, 1e-12)
        p_delta = float(np.mean(delta < -0.02))
        p_mae = float(np.mean(mae_fraction > 0.02))
        p_joint = float(np.mean((delta < -0.02) | (mae_fraction > 0.02)))
        if p_joint >= 0.90:
            category = "high-confidence harm"
        elif p_joint >= 0.50:
            category = "potential harm"
        else:
            category = "low-evidence harm"
        records.append(
            {
                "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                "composite_assay": str(assay),
                "endpoint": str(group.standard_type.iloc[0]),
                "rows": int(len(group)),
                "p_delta_pearson_lt_minus_0p02": p_delta,
                "p_mae_fraction_gt_0p02": p_mae,
                "p_joint_material_harm": p_joint,
                "delta_pearson_ci95_low": float(np.quantile(delta, 0.025)),
                "delta_pearson_ci95_high": float(np.quantile(delta, 0.975)),
                "mae_fraction_ci95_low": float(np.quantile(mae_fraction, 0.025)),
                "mae_fraction_ci95_high": float(np.quantile(mae_fraction, 0.975)),
                "harm_evidence_class": category,
            }
        )
    return pd.DataFrame.from_records(records)


def ndcg_at_k(y: np.ndarray, order: np.ndarray, k: int) -> float:
    truth_order = np.argsort(-y, kind="mergesort")
    relevance = np.empty(len(y), dtype=float)
    relevance[truth_order] = np.arange(len(y), 0, -1, dtype=float)
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    actual = float(np.sum(relevance[order[:k]] * discount))
    ideal = float(np.sum(relevance[truth_order[:k]] * discount))
    return actual / ideal if ideal > 0 else math.nan


def decision_curve(ledger: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_rows, contrast_rows = [], []
    for assay, group in ledger.groupby("composite_assay", sort=True):
        if len(group) < 20:
            continue
        y = group.outcome.to_numpy(float)
        truth_order = np.argsort(-y, kind="mergesort")
        true_rank = np.empty(len(y), dtype=int)
        true_rank[truth_order] = np.arange(1, len(y) + 1)
        values = {"h56": group.h56.to_numpy(float), "primary": group.primary.to_numpy(float)}
        for fraction in FRACTIONS:
            k = max(1, int(math.ceil(len(group) * fraction)))
            method_metrics = {}
            for method, prediction in values.items():
                order = np.argsort(-prediction, kind="mergesort")
                top_truth = set(truth_order[:k])
                top_prediction = set(order[:k])
                recall = len(top_truth & top_prediction) / k
                method_metrics[method] = {
                    "topk_recall": recall,
                    "topk_enrichment": recall / (k / len(group)),
                    "ndcg_at_k": ndcg_at_k(y, order, k),
                    "best_true_rank": int(true_rank[order[0]]),
                    "selection_regret": float(np.max(y) - y[order[0]]),
                    "best_in_topk_hit": bool(truth_order[0] in top_prediction),
                }
                method_rows.append(
                    {
                        "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                        "composite_assay": str(assay),
                        "endpoint": str(group.standard_type.iloc[0]),
                        "rows": int(len(group)),
                        "screen_fraction": fraction,
                        "top_k": k,
                        "method": method,
                        **method_metrics[method],
                    }
                )
            parent, enhancement = method_metrics["h56"], method_metrics["primary"]
            contrast_rows.append(
                {
                    "target_chembl_id": str(group.target_chembl_id.iloc[0]),
                    "composite_assay": str(assay),
                    "endpoint": str(group.standard_type.iloc[0]),
                    "rows": int(len(group)),
                    "screen_fraction": fraction,
                    "top_k": k,
                    "topk_recall_delta": enhancement["topk_recall"] - parent["topk_recall"],
                    "topk_enrichment_delta": enhancement["topk_enrichment"] - parent["topk_enrichment"],
                    "ndcg_delta": enhancement["ndcg_at_k"] - parent["ndcg_at_k"],
                    "selection_regret_delta": enhancement["selection_regret"] - parent["selection_regret"],
                    "best_in_topk_hit_delta": int(enhancement["best_in_topk_hit"]) - int(parent["best_in_topk_hit"]),
                    "harmful_decision": bool(
                        (enhancement["selection_regret"] > parent["selection_regret"] + 0.10)
                        or (enhancement["topk_recall"] < parent["topk_recall"])
                    ),
                }
            )
    return pd.DataFrame.from_records(method_rows), pd.DataFrame.from_records(contrast_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=ROOT / "artifacts/tables/h81_ntab_row_ledger.parquet")
    parser.add_argument("--activities", type=Path, default=ROOT / "external/ntab_data/activities.parquet")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=200)
    args = parser.parse_args()
    if args.workers < 1 or args.bootstraps < 500 or args.permutations < 100:
        raise ValueError("H149 requires >=1 worker, >=500 bootstraps, and >=100 permutations")
    started = time.perf_counter()
    ledger = pd.read_parquet(args.ledger)
    if len(ledger) != 22302 or ledger.duplicated(KEYS).any():
        raise RuntimeError("H149 requires the immutable 22,302-row H81 ledger")
    expected = {"outcome", "h56", "primary", "full_seed42", "full_seed43", "full_seed44", "max_sim_pre_2022"}
    if expected - set(ledger.columns):
        raise RuntimeError(f"H149 ledger misses columns: {sorted(expected - set(ledger.columns))}")
    activities = pd.read_parquet(args.activities)
    assay = build_assay_descriptors(ledger, activities, args.workers)
    assay, mechanism_rows, mechanism_summary = target_disjoint_mechanism(assay, args.permutations)
    seed = seed_agreement(ledger.copy())
    harm = joint_bootstrap_harm(ledger, args.bootstraps)
    decision_methods, decision_contrasts = decision_curve(ledger)

    output_dir = ROOT / "artifacts/tables"
    outputs = {
        "continuous_assay_descriptors": output_dir / "h149_ntab_continuous_assay_descriptors.csv",
        "target_disjoint_mechanism": output_dir / "h149_ntab_target_disjoint_mechanism.csv",
        "seed_agreement": output_dir / "h149_ntab_seed_harm_agreement.csv",
        "joint_bootstrap_harm": output_dir / "h149_ntab_joint_bootstrap_harm.csv",
        "decision_methods": output_dir / "h149_ntab_decision_curve_methods.csv",
        "decision_contrasts": output_dir / "h149_ntab_decision_curve_contrasts.csv",
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    assay.to_csv(outputs["continuous_assay_descriptors"], index=False)
    mechanism_rows.to_csv(outputs["target_disjoint_mechanism"], index=False)
    seed.to_csv(outputs["seed_agreement"], index=False)
    harm.to_csv(outputs["joint_bootstrap_harm"], index=False)
    decision_methods.to_csv(outputs["decision_methods"], index=False)
    decision_contrasts.to_csv(outputs["decision_contrasts"], index=False)
    decision_summary = (
        decision_contrasts.groupby("screen_fraction", sort=True)
        .agg(
            assays=("composite_assay", "size"),
            mean_topk_recall_delta=("topk_recall_delta", "mean"),
            mean_ndcg_delta=("ndcg_delta", "mean"),
            mean_selection_regret_delta=("selection_regret_delta", "mean"),
            harmful_decision_rate=("harmful_decision", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    result = {
        "protocol": "data/protocols/h149_ntab_expanded_reliability_audit_v1.md",
        "classification": "post_prediction_validation_analysis",
        "input_ledger": str(args.ledger.relative_to(ROOT)),
        "input_ledger_sha256": sha256(args.ledger),
        "rows": int(len(ledger)),
        "eligible_assays": int(len(assay)),
        "targets": int(assay.target_chembl_id.nunique()),
        "continuous_novelty": {
            "nearest_train_tanimoto": "row-level maximum similarity, summarized per assay",
            "scaffold": "global train-scaffold novelty fraction",
            "coverage": "target-endpoint train records and unique ligands",
            "diversity": "deterministic sampled within-assay Morgan dissimilarity",
        },
        "target_disjoint_mechanism": mechanism_summary,
        "seed_agreement_pairs": int(len(seed)),
        "joint_harm_classes": {str(key): int(value) for key, value in harm.harm_evidence_class.value_counts().items()},
        "decision_curve": decision_summary,
        "outputs": {name: str(path.relative_to(ROOT)) for name, path in outputs.items()},
        "gates": {
            "exact_h81_row_count": len(ledger) == 22302,
            "at_least_500_eligible_assays": len(assay) >= 500,
            "target_disjoint_five_fold": mechanism_summary["targets"] >= 5,
            "all_screening_budgets_scored": set(decision_contrasts.screen_fraction.unique()) == set(FRACTIONS),
            "no_prediction_training_or_selection": True,
        },
        "plots_generated": 0,
        "wall_time_seconds": time.perf_counter() - started,
    }
    result_path = ROOT / "experiments/h149_ntab_expanded_reliability_audit.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

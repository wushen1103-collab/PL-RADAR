#!/usr/bin/env python3
"""Append H143-H145 P0 evidence to the PL-RADAR story DOCX."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/PL_RADAR_论文故事线_方法与数据_v1.docx"
DST = ROOT / "docs/PL_RADAR_论文故事线_方法与数据_v2_P0补强.docx"


def load_json(path: str) -> dict:
    with (ROOT / path).open(encoding="utf-8") as handle:
        return json.load(handle)


def pct(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def signed(value: float, digits: int = 4) -> str:
    return f"{float(value):+.{digits}f}"


def plain(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def add_kv_table(doc: Document, rows: list[tuple[object, object]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "项目"
    table.rows[0].cells[1].text = "数值"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = str(value)


def add_df_table(doc: Document, frame: pd.DataFrame, columns: list[str], headers: list[str]) -> None:
    table = doc.add_table(rows=1, cols=len(columns))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = str(header)
    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for index, column in enumerate(columns):
            value = row[column]
            if isinstance(value, float):
                cells[index].text = f"{value:.4f}"
            else:
                cells[index].text = str(value)


def main() -> None:
    h143 = load_json("experiments/h143_chembl37_temporal_prediction_lock.json")
    h144 = load_json("experiments/h144_chembl37_temporal_benchmark.json")
    h145 = load_json("experiments/h145_bib_ntab_p0_robustness_suite.json")

    contrast144 = pd.read_csv(ROOT / "artifacts/tables/h144_chembl37_temporal_contrast_summary.csv")
    method144 = pd.DataFrame(h144["method_summary"]).T.reset_index().rename(columns={"index": "method"})
    size145 = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_assay_size_sensitivity.csv")
    quality145 = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_quality_subset_sensitivity.csv")
    threshold145 = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_harm_threshold_sensitivity.csv")
    power145 = pd.read_csv(ROOT / "artifacts/tables/h145_ntab_power_analysis.csv")

    primary144 = contrast144[(contrast144.parent == "h56") & (contrast144.enhancement == "primary")].copy()
    primary_all144 = primary144[primary144.scope == "ALL"].iloc[0]
    observed145 = h145["observed_primary_vs_h56"]
    counts143 = h143["counts"]

    doc = Document(SRC) if SRC.exists() else Document()
    if not SRC.exists():
        doc.add_heading("PL-RADAR 论文故事线、方法与数据", level=0)
    try:
        doc.styles["Normal"].font.name = "Arial"
        doc.styles["Normal"].font.size = Pt(10.5)
    except Exception:
        pass

    doc.add_page_break()
    doc.add_heading("P0 投稿前补强实验：严格时间外推与稳健性证据（H143–H145）", level=1)
    doc.add_paragraph(
        "本节追加 P0 级投稿前实验，用于把论文从“内部验证集上的负迁移图谱”补强为"
        "“严格密封的外部时间外推 + 多维鲁棒性验证”。核心叙事不改成单纯 SOTA，"
        "而是更适合 BIB 的可靠性故事：模型在宏平均上有稳定增益，但局部 assay/目标/"
        "新颖性分层中仍存在可复现、可决策化的 material harm；因此论文贡献是面向"
        "蛋白–配体亲和力预测的负迁移可靠性图谱与投稿前可审计 benchmark。"
    )

    doc.add_heading("1. H143：ChEMBL37 outcome-free 预测锁定", level=2)
    add_kv_table(
        doc,
        [
            ("实验状态", h143["h143_status"]),
            ("锁定行数", f"{counts143['rows']:,}"),
            ("锁定 assay 数", f"{counts143['assays']:,}"),
            ("eligible assay, n≥10", f"{counts143['eligible_assays_n10_label_free']:,}"),
            ("锁定 target 数", f"{counts143['targets']:,}"),
            ("锁定 molecule 数", f"{counts143['molecules']:,}"),
            ("ChEMBL37 outcome 读取数", h143["chembl37_outcome_read_count"]),
            ("误触 preview activity_id 处理", "29072045/29072046/29072047 全部排除"),
            ("prediction SHA256", h143["predictions_sha256"]),
            ("是否生成图", h143["plots_generated"]),
        ],
    )
    doc.add_paragraph(
        "方法冻结点：H143 只读取 ChEMBL37 元数据与已冻结模型/checkpoint，对 17,392 条记录"
        "生成预测并写入 hash；没有 outcome、没有重新训练、没有 threshold search。"
    )

    doc.add_heading("2. H144：ChEMBL37 严格时间外推 benchmark", level=2)
    add_kv_table(
        doc,
        [
            ("实验状态", h144["h144_status"]),
            ("outcome 行数", f"{h144['rows']:,}"),
            ("Primary vs H56 paired assays", f"{int(primary_all144.paired_assays):,}"),
            ("distinct targets", f"{int(primary_all144.distinct_targets):,}"),
            ("macro assay Pearson delta", signed(primary_all144.mean_delta_pearson)),
            (
                "target-cluster bootstrap 95% CI",
                str(primary_all144.target_cluster_bootstrap_delta_pearson_ci95),
            ),
            ("material-harm rate", pct(primary_all144.material_harm_rate)),
            ("negative-transfer rate", pct(primary_all144.negative_transfer_rate)),
            ("wins / losses", f"{int(primary_all144.wins)} / {int(primary_all144.losses)}"),
            ("decision assays n≥20", h144["decision_summary"]["assays_n20"]),
            ("harmful decision-flip rate", pct(h144["decision_summary"]["harmful_decision_flip_rate"])),
            ("mean top-10% recall delta", plain(h144["decision_summary"]["mean_top10pct_recall_delta"])),
            ("mean selection regret delta", plain(h144["decision_summary"]["mean_selection_regret_delta"])),
        ],
    )

    method_view = method144[method144.method.isin(["h56", "full_seed_mean", "fixed_h63_mean", "primary"])]
    add_df_table(
        doc,
        method_view,
        ["method", "eligible_assays", "macro_assay_pearson", "macro_assay_spearman", "mean_assay_mae", "mean_assay_rmse"],
        ["方法", "assays", "macro Pearson", "macro Spearman", "MAE", "RMSE"],
    )

    tier_view = primary144[
        [
            "scope",
            "paired_assays",
            "distinct_targets",
            "mean_delta_pearson",
            "material_harm_rate",
            "negative_transfer_rate",
            "wins",
            "losses",
        ]
    ]
    add_df_table(
        doc,
        tier_view,
        [
            "scope",
            "paired_assays",
            "distinct_targets",
            "mean_delta_pearson",
            "material_harm_rate",
            "negative_transfer_rate",
            "wins",
            "losses",
        ],
        ["novelty tier", "assays", "targets", "Δ Pearson", "harm rate", "NT rate", "wins", "losses"],
    )
    doc.add_paragraph(
        "解释：H144 是当前最强投稿前证据。它说明 Primary 在真正未来 release delta 上仍有"
        "稳定宏平均提升（CI 不跨 0），但近一半 assay 仍出现 material harm/negative transfer。"
        "这让故事比“我做了一个更高分模型”更稳：我们证明了平均指标和局部可靠性并不等价，"
        "且这种矛盾在严格时间外推中复现。"
    )

    doc.add_heading("3. H145：NTAB P0 鲁棒性与审稿防御实验", level=2)
    add_kv_table(
        doc,
        [
            ("实验状态", h145["h145_status"]),
            ("默认 paired assays", observed145["paired_assays"]),
            ("默认 distinct targets", observed145["distinct_targets"]),
            ("默认 mean Δ Pearson", signed(observed145["mean_delta_pearson"])),
            ("默认 material-harm rate", pct(observed145["material_harm_rate"])),
            ("默认 negative-transfer rate", pct(observed145["negative_transfer_rate"])),
            ("bootstrap: P(Δ<0)>0.9 assay 数", h145["high_confidence_negative_transfer"]["p_delta_lt_0_gt_0p9"]),
            ("bootstrap: CI 全低于 0 assay 数", h145["high_confidence_negative_transfer"]["ci_fully_below_zero"]),
            (
                "null permutation material-harm 95%区间",
                f"[{h145['null_permutation_ci95']['material_harm_rate'][0]:.3f}, "
                f"{h145['null_permutation_ci95']['material_harm_rate'][1]:.3f}]",
            ),
            ("decision harmful flip rate n≥20", pct(h145["decision_summary"]["harmful_decision_flip_rate"])),
            ("是否生成图", h145["plots_generated"]),
        ],
    )

    size_overall = size145[(size145.dimension == "overall") & (size145.subset.str.startswith("n>="))]
    add_df_table(
        doc,
        size_overall,
        [
            "minimum_rows",
            "paired_assays",
            "distinct_targets",
            "mean_delta_pearson",
            "material_harm_rate",
            "negative_transfer_rate",
        ],
        ["min n", "assays", "targets", "Δ Pearson", "harm rate", "NT rate"],
    )
    add_df_table(
        doc,
        quality145,
        ["subset", "paired_assays", "distinct_targets", "mean_delta_pearson", "material_harm_rate", "negative_transfer_rate"],
        ["质量子集", "assays", "targets", "Δ Pearson", "harm rate", "NT rate"],
    )
    threshold_view = threshold145[
        (threshold145.dimension == "overall")
        & (threshold145.stratum == "ALL")
        & (threshold145.definition.isin(["pearson_only", "mae_only", "or", "and"]))
        & (threshold145.pearson_threshold.isin([0.0, -0.02, -0.05]))
        & (threshold145.mae_fraction_threshold.isin([0.0, 0.02, 0.10]))
    ].head(18)
    add_df_table(
        doc,
        threshold_view,
        ["definition", "pearson_threshold", "mae_fraction_threshold", "paired_assays", "harm_rate", "negative_transfer_rate"],
        ["定义", "Pearson阈值", "MAE恶化阈值", "assays", "harm rate", "NT rate"],
    )
    add_df_table(
        doc,
        power145,
        [
            "sampled_eligible_assays",
            "mean_delta_ci95_low",
            "mean_delta_ci95_high",
            "p_mean_delta_positive",
            "harm_rate_ci95_low",
            "harm_rate_ci95_high",
        ],
        ["抽样assays", "Δ低", "Δ高", "P(Δ>0)", "harm低", "harm高"],
    )
    doc.add_paragraph(
        "解释边界：null permutation 的 material-harm 区间高于观测值，因此不能声称“material harm "
        "比随机置换更高”。更稳妥的表述是：真实模型在宏平均上显著更好，同时仍有一批 assay "
        "负迁移可由 paired bootstrap 复现，并会造成约四分之一 n≥20 assay 的 top-decision flip。"
    )

    doc.add_heading("4. 当前最合理的 BIB 投稿故事", level=2)
    for text in [
        "问题：蛋白–配体亲和力预测论文常以全局 Pearson/MAE 宣称提升，但药物发现决策是 assay/target 局部发生的；宏平均提升可能掩盖材料级负迁移。",
        "方法：PL-RADAR 构建 row-aligned、novelty-tiered、assay-aware 的可靠性图谱；用冻结模型族、严格时间外推、阈值/质量/小样本/decision sensitivity 形成可审计证据链。",
        "主结果：ChEMBL36 NTAB 内部验证和 ChEMBL37 release-delta 外推均显示平均 Pearson 提升，同时 42%–45% material harm 与约 25% harmful decision flip 持续存在。",
        "贡献定位：不是单纯追 SOTA 排名，而是提出面向生物信息学/药物发现模型评估的负迁移可靠性 benchmark、风险定义和审稿可复核表格。",
        "期刊适配：更偏 BIB/生物信息学方法与 benchmark 故事；若投 Neural Networks，需要进一步强化神经网络结构创新和机制分析。",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("5. 生成的关键文件", level=2)
    add_kv_table(
        doc,
        [
            ("H143 manifest", "experiments/h143_chembl37_temporal_prediction_lock.json"),
            ("H144 manifest", "experiments/h144_chembl37_temporal_benchmark.json"),
            ("H145 manifest", "experiments/h145_bib_ntab_p0_robustness_suite.json"),
            ("H144 contrast summary", "artifacts/tables/h144_chembl37_temporal_contrast_summary.csv"),
            ("H145 threshold sensitivity", "artifacts/tables/h145_ntab_harm_threshold_sensitivity.csv"),
            ("H145 bootstrap", "artifacts/tables/h145_ntab_assay_bootstrap.csv"),
            ("H145 null permutation", "artifacts/tables/h145_ntab_null_permutation.csv"),
            ("H145 quality subsets", "artifacts/tables/h145_ntab_quality_subset_sensitivity.csv"),
            ("H145 power analysis", "artifacts/tables/h145_ntab_power_analysis.csv"),
        ],
    )

    DST.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DST)
    print(DST.relative_to(ROOT))
    print(DST.stat().st_size)


if __name__ == "__main__":
    main()

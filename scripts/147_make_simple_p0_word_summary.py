#!/usr/bin/env python3
"""Create a concise DOCX summary for completed H143-H145 P0 experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/PL_RADAR_P0补强实验简版汇总_20260730.docx"


def load_json(path: str) -> dict:
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def signed(value: float, digits: int = 4) -> str:
    return f"{float(value):+.{digits}f}"


def fixed(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def add_table(doc: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.name = "Microsoft YaHei"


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

    primary144 = contrast144[(contrast144.parent == "h56") & (contrast144.enhancement == "primary")]
    primary_all144 = primary144[primary144.scope == "ALL"].iloc[0]
    observed145 = h145["observed_primary_vs_h56"]
    counts143 = h143["counts"]

    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"].font.size = Pt(10.5)

    title = doc.add_heading("PL-RADAR P0 补强实验简版汇总", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("生成日期：2026-07-30")
    doc.add_paragraph(
        "一句话结论：H143–H145 已补齐投稿前最关键的严格时间外推与鲁棒性证据。"
        "Primary 在 ChEMBL37 未来 release-delta 上相对 H56 有稳定宏平均提升，"
        "同时在 ChEMBL37 与 NTAB 内部验证中都保留约 42%–45% material harm 和约 25% decision flip。"
        "因此最稳的论文故事是：全局平均性能提升并不等于局部 assay/target 决策可靠，PL-RADAR 提供可审计的负迁移可靠性图谱。"
    )

    add_heading(doc, "1. 实验完成情况总表", level=1)
    add_table(
        doc,
        ["实验", "状态", "数据规模", "最重要结果"],
        [
            [
                "H143 ChEMBL37 预测锁定",
                h143["h143_status"],
                f"{counts143['rows']:,} 行；{counts143['assays']:,} assays；{counts143['targets']:,} targets；{counts143['molecules']:,} molecules",
                "outcome 读取数 0；预测 SHA 已锁；误触的 3 个 activity_id 全部排除；无绘图",
            ],
            [
                "H144 ChEMBL37 严格时间外推",
                h144["h144_status"],
                f"{h144['rows']:,} 行；{int(primary_all144.paired_assays):,} paired assays；{int(primary_all144.distinct_targets):,} targets",
                f"Primary vs H56 ΔPearson {signed(primary_all144.mean_delta_pearson)}，material harm {pct(primary_all144.material_harm_rate)}，NT {pct(primary_all144.negative_transfer_rate)}",
            ],
            [
                "H145 NTAB P0 鲁棒性",
                h145["h145_status"],
                f"{observed145['paired_assays']} paired assays；{observed145['distinct_targets']} targets",
                f"默认 harm {pct(observed145['material_harm_rate'])}；50 个 high-confidence negative assays；decision flip {pct(h145['decision_summary']['harmful_decision_flip_rate'])}",
            ],
        ],
    )

    add_heading(doc, "2. ChEMBL37 外部时间外推：方法总表", level=1)
    method_order = ["h56", "full_seed42", "full_seed43", "full_seed44", "full_seed_mean", "fixed_h63_mean", "primary"]
    method144["_order"] = method144.method.map({m: i for i, m in enumerate(method_order)})
    method144 = method144.sort_values("_order")
    add_table(
        doc,
        ["方法", "eligible assays", "macro Pearson", "macro Spearman", "MAE", "RMSE"],
        [
            [
                row.method,
                int(row.eligible_assays),
                fixed(row.macro_assay_pearson),
                fixed(row.macro_assay_spearman),
                fixed(row.mean_assay_mae),
                fixed(row.mean_assay_rmse),
            ]
            for _, row in method144.iterrows()
        ],
    )
    doc.add_paragraph(
        "读法：Primary 的 ChEMBL37 macro assay Pearson 为 0.2839，高于 H56 的 0.2372；"
        "外部时间外推下不是只有内部验证集好看。"
    )

    add_heading(doc, "3. ChEMBL37：Primary vs H56 按 novelty tier 分层", level=1)
    add_table(
        doc,
        ["分层", "assays", "targets", "Δ Pearson", "Δ MAE fraction", "harm rate", "NT rate", "wins/losses"],
        [
            [
                row.scope,
                int(row.paired_assays),
                int(row.distinct_targets),
                signed(row.mean_delta_pearson),
                signed(row.mean_mae_fraction),
                pct(row.material_harm_rate),
                pct(row.negative_transfer_rate),
                f"{int(row.wins)}/{int(row.losses)}",
            ]
            for _, row in primary144.iterrows()
        ],
    )
    doc.add_paragraph(
        "关键观察：所有 novelty tier 的平均 ΔPearson 多数为正，ALL 层为 +0.0467；"
        "但 val_sim 0.35–1.00 的 harm/NT 仍很高，说明平均增益和局部风险共存。"
    )

    add_heading(doc, "4. NTAB 内部验证鲁棒性：默认结果与高置信负迁移", level=1)
    null_harm = h145["null_permutation_ci95"]["material_harm_rate"]
    add_table(
        doc,
        ["项目", "数值"],
        [
            ["Primary vs H56 mean ΔPearson", signed(observed145["mean_delta_pearson"])],
            ["median ΔPearson", signed(observed145["median_delta_pearson"])],
            ["mean MAE fraction", signed(observed145["mean_mae_fraction"])],
            ["material-harm rate", pct(observed145["material_harm_rate"])],
            ["negative-transfer rate", pct(observed145["negative_transfer_rate"])],
            ["P(ΔPearson<0)>0.9 的 assay 数", h145["high_confidence_negative_transfer"]["p_delta_lt_0_gt_0p9"]],
            ["P(ΔPearson<-0.02)>0.9 的 assay 数", h145["high_confidence_negative_transfer"]["p_delta_lt_minus_0p02_gt_0p9"]],
            ["bootstrap CI 全低于 0 的 assay 数", h145["high_confidence_negative_transfer"]["ci_fully_below_zero"]],
            ["null permutation harm 95%区间", f"[{null_harm[0]:.3f}, {null_harm[1]:.3f}]"],
        ],
    )
    doc.add_paragraph(
        "注意：null permutation 的 harm 区间高于观测 harm，所以不要写“harm 高于随机置换”。"
        "稳妥写法是：真实模型产生显著平均提升，同时仍存在 bootstrap 可复现、决策相关的局部负迁移。"
    )

    add_heading(doc, "5. NTAB 小样本强度敏感性", level=1)
    size_overall = size145[size145.dimension == "overall"]
    add_table(
        doc,
        ["最小 assay 样本数", "paired assays", "targets", "Δ Pearson", "harm rate", "NT rate"],
        [
            [
                int(row.minimum_rows),
                int(row.paired_assays),
                int(row.distinct_targets),
                signed(row.mean_delta_pearson),
                pct(row.material_harm_rate),
                pct(row.negative_transfer_rate),
            ]
            for _, row in size_overall.iterrows()
        ],
    )

    add_heading(doc, "6. NTAB 数据质量子集敏感性", level=1)
    add_table(
        doc,
        ["质量子集", "paired assays", "targets", "Δ Pearson", "harm rate", "NT rate"],
        [
            [
                row.subset,
                int(row.paired_assays),
                int(row.distinct_targets),
                signed(row.mean_delta_pearson),
                pct(row.material_harm_rate),
                pct(row.negative_transfer_rate),
            ]
            for _, row in quality145.iterrows()
        ],
    )

    add_heading(doc, "7. 关键 harm 阈值敏感性（overall / ALL）", level=1)
    threshold_view = threshold145[
        (threshold145.dimension == "overall")
        & (threshold145.stratum == "ALL")
        & (threshold145.definition == "or")
        & (threshold145.pearson_threshold.isin([0.0, -0.01, -0.02, -0.05]))
        & (threshold145.mae_fraction_threshold.isin([0.0, 0.02, 0.05, 0.10]))
    ].sort_values(["pearson_threshold", "mae_fraction_threshold"], ascending=[False, True])
    add_table(
        doc,
        ["Pearson 阈值", "MAE 恶化阈值", "paired assays", "harm rate", "NT rate"],
        [
            [
                row.pearson_threshold,
                row.mae_fraction_threshold,
                int(row.paired_assays),
                pct(row.harm_rate),
                pct(row.negative_transfer_rate),
            ]
            for _, row in threshold_view.iterrows()
        ],
    )

    add_heading(doc, "8. 决策指标与 power 分析", level=1)
    add_table(
        doc,
        ["数据", "assays n≥20", "harmful decision flip", "top-10% recall Δ", "selection regret Δ"],
        [
            [
                "ChEMBL37 外推",
                int(h144["decision_summary"]["assays_n20"]),
                pct(h144["decision_summary"]["harmful_decision_flip_rate"]),
                fixed(h144["decision_summary"]["mean_top10pct_recall_delta"]),
                fixed(h144["decision_summary"]["mean_selection_regret_delta"]),
            ],
            [
                "NTAB 内部验证",
                int(h145["decision_summary"]["assays_n20"]),
                pct(h145["decision_summary"]["harmful_decision_flip_rate"]),
                fixed(h145["decision_summary"]["mean_top10pct_recall_delta"]),
                fixed(h145["decision_summary"]["mean_selection_regret_delta"]),
            ],
        ],
    )
    power_view = power145[power145.sampled_eligible_assays.isin([50, 100, 200, 523, 1000])]
    add_table(
        doc,
        ["抽样 eligible assays", "ΔPearson CI low", "ΔPearson CI high", "P(Δ>0)", "harm CI low", "harm CI high"],
        [
            [
                int(row.sampled_eligible_assays),
                fixed(row.mean_delta_ci95_low),
                fixed(row.mean_delta_ci95_high),
                fixed(row.p_mean_delta_positive, 3),
                pct(row.harm_rate_ci95_low),
                pct(row.harm_rate_ci95_high),
            ]
            for _, row in power_view.iterrows()
        ],
    )

    add_heading(doc, "9. 可直接写进论文的表述", level=1)
    for text in [
        "In a strictly locked ChEMBL37 release-delta benchmark, PL-RADAR Primary improves macro assay Pearson over H56 by +0.0467 with a target-cluster bootstrap CI of [0.0300, 0.0637].",
        "Despite the aggregate gain, 44.8% of ChEMBL37 assays meet the material-harm definition and 50.5% show negative transfer, confirming that global improvement and local reliability risk coexist under temporal shift.",
        "On the ChEMBL36 NTAB validation atlas, the same pattern is reproduced: Primary vs H56 improves mean assay Pearson by +0.0644, while 42.1% of paired assays are material-harm cases.",
        "Decision-oriented metrics show practical consequences: harmful decision flips occur in 25.6% of ChEMBL37 n≥20 assays and 25.8% of NTAB n≥20 assays.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    add_heading(doc, "10. 对应文件", level=1)
    add_table(
        doc,
        ["类型", "远端路径"],
        [
            ["本简版 Word", str(OUT.relative_to(ROOT))],
            ["H143 manifest", "experiments/h143_chembl37_temporal_prediction_lock.json"],
            ["H144 manifest", "experiments/h144_chembl37_temporal_benchmark.json"],
            ["H145 manifest", "experiments/h145_bib_ntab_p0_robustness_suite.json"],
            ["H144 主对比表", "artifacts/tables/h144_chembl37_temporal_contrast_summary.csv"],
            ["H145 阈值敏感性表", "artifacts/tables/h145_ntab_harm_threshold_sensitivity.csv"],
            ["H145 bootstrap 表", "artifacts/tables/h145_ntab_assay_bootstrap.csv"],
            ["H145 power 表", "artifacts/tables/h145_ntab_power_analysis.csv"],
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT.relative_to(ROOT))
    print(OUT.stat().st_size)


if __name__ == "__main__":
    main()

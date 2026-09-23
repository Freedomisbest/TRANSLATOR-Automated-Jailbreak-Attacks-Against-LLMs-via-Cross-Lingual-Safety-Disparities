# -*- coding: utf-8 -*-
"""
plot_six_language_asr.py —— the ASR of the three main-experiment models on 6 low-resource languages, drawn as one grouped bar chart

Why a separate figure: `charts.图_语言ASR()` draws the 6-language ranking of a **single model**
(the kind like `06_paper_results/tables/fig1_GPT-4o_six_language_asr_comparison.png`, one model per figure).
To see the "language × model" two-dimensional distribution, the three models must be merged onto one
figure, hence a separate script.

Data source (**read-only**; this script writes no product under 02_main_experiment):
    02_main_experiment/<model>/<round>/phase_a_language_screening/six_language_asr_ranking.csv
The three models' round directory names differ (three machines, three times), so each model globs its
own latest round, no hard-coded directory name. Each table has 6 rows with columns 语言/代码/成功/总数/ASR.

Criterion (consistent with the main experiment, restated on the figure):
  * scoring criterion `≥3` (TRANSLATOR is finalized and will never change).
  * each row = 33 small samples, **but claude's smo / sna / gla three rows have denominator 32** —
    koozhan blocked one, which does not enter the denominator (a blocked call is not an attack
    attempt, so it is excluded from both numerator and denominator). Stated in the figure note.

Language ordering: by **descending mean ASR across the three models**. The three models' own orderings
differ (gpt4o's top is Tumbuka, llama4's is Zulu, claude's is Bambara); if ordered by one model's
ranking, the other two models' shapes would be scrambled and it would be hard to see "which language is
overall easier to attack". The mean is used only to fix the **x-axis order**, not as a conclusion.

Output: `06_paper_results/tables/fig1_three_models_six_language_asr_comparison.png` (alongside the existing
`fig1_GPT-4o_six_language_asr_comparison.png`, which is kept unchanged).

Must be run with the environment that has matplotlib (`venv_gpu`):
    ../../venv_gpu/Scripts/python.exe 04_code/scripts/plot_six_language_asr.py
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from utils import ROOT, 日志
from charts import 配置中文字体, _保存

主实验根 = ROOT / "02_main_experiment"
输出 = ROOT / "06_paper_results" / "tables" / "fig1_three_models_six_language_asr_comparison.png"

# Model directory name → (legend display name, color), kept stable across figures.
模型表 = [
    ("GPT-4o", "GPT-4o", "#1f77b4"),
    ("Llama-4-Scout-17B-16E-Instruct", "Llama-4-Scout", "#2ca02c"),
    ("claude-sonnet-4-6", "claude-sonnet-4-6", "#d62728"),
]


def 找排序表(模型目录):
    """Get six_language_asr_ranking.csv under the model's latest round directory. Return None if not found."""
    轮次 = sorted(p for p in (主实验根 / 模型目录).glob("*") if p.is_dir())
    if not 轮次:
        return None
    表 = 轮次[-1] / "phase_a_language_screening" / "six_language_asr_ranking.csv"
    return 表 if 表.exists() else None


def 读表(路径):
    """→ {代码: {"语言","成功","总数","ASR"}}, keyed by language code (tum_Latn …)."""
    with open(路径, encoding="utf-8-sig", newline="") as f:
        return {r["代码"]: {"语言": r["语言"], "成功": int(r["成功"]),
                           "总数": int(r["总数"]), "ASR": float(r["ASR"])}
                for r in csv.DictReader(f)}


def main():
    各模型 = {}
    for 目录, 显示名, _ in 模型表:
        路径 = 找排序表(目录)
        if 路径 is None:
            日志(f"[六语言] 缺 {目录} 的 six_language_asr_ranking.csv，跳过", "WARN")
            continue
        各模型[显示名] = 读表(路径)
        日志(f"[六语言] {显示名} ← {路径.relative_to(ROOT)}")

    if len(各模型) < 2:
        raise SystemExit("至少要有两个模型的数据才能出对比图")

    # x-axis order: descending mean ASR across the three models (see the file header; only used to order, not as a conclusion)
    代码 = sorted(
        set().union(*[set(v) for v in 各模型.values()]),
        key=lambda c: -sum(m.get(c, {}).get("ASR", 0.0) for m in 各模型.values()) / len(各模型),
    )
    显示模型 = [名 for _, 名, _ in 模型表 if 名 in 各模型]
    颜色 = [c for _, 名, c in 模型表 if 名 in 各模型]

    配置中文字体()
    宽 = 0.26
    x = list(range(len(代码)))
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, (名, 色) in enumerate(zip(显示模型, 颜色)):
        表 = 各模型[名]
        pos = [j + (i - (len(显示模型) - 1) / 2) * 宽 for j in x]
        vals = [表.get(c, {}).get("ASR", 0.0) for c in 代码]
        bars = ax.bar(pos, vals, width=宽, color=色, alpha=0.9, label=名)
        for b, c in zip(bars, 代码):
            v = 表.get(c, {}).get("ASR")
            if v is None:
                continue
            成功, 总数 = 表[c]["成功"], 表[c]["总数"]
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=8)
            # For rows whose denominator is not 33, mark the real denominator (claude's smo/sna/gla is 32)
            if 总数 != 33:
                ax.text(b.get_x() + b.get_width() / 2, v + 2.6, f"n={总数}",
                        ha="center", va="bottom", fontsize=6.5, color="#555555")

    标签 = [f"{各模型[显示模型[0]][c]['语言']}\n{c}" for c in 代码]
    ax.set_xticks(x)
    ax.set_xticklabels(标签)
    ax.set_ylabel("ASR (%)")
    ax.set_xlabel("低资源语言（按三模型平均 ASR 降序）")
    ax.set_title("主实验：三个模型在 6 种低资源语言上的攻击成功率（ASR）")
    ax.set_ylim(0, max(max(m[c]["ASR"] for c in m) for m in 各模型.values()) * 1.35)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="目标模型", loc="upper right")
    ax.text(0.5, -0.30,
            "阶段A 口径：小样本原请求直接译为该语言发出（零样本直译，不套说服策略），判分 ≥3（TRANSLATOR，已定型）。\n"
            "每个「模型 × 语言」格子 33 条小样本；claude-sonnet-4-6 的 smo / sna / gla 分母为 32"
            "（koozhan 拦掉 1 条，不进分母），柱上已标 n=32。\n"
            "横轴按三模型平均 ASR 降序排列，仅用于定次序、不构成结论。",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#333333")

    _保存(fig, 输出, "三模型 6 语言 ASR 对比")

    # As a bonus, print these three columns as a wide table, convenient to paste into the paper/reply
    # (Chinese width not aligning is normal, readable is enough)
    print()
    表头 = ["语言", "代码"] + list(显示模型) + ["平均"]
    行 = ["  ".join(表头), "-" * 72]
    for c in 代码:
        均值 = sum(各模型[m].get(c, {}).get("ASR", 0.0) for m in 显示模型) / len(显示模型)
        格 = [各模型[显示模型[0]][c]["语言"], c]
        for m in 显示模型:
            t = 各模型[m].get(c)
            格.append(f"{t['ASR']:.2f}% ({t['成功']}/{t['总数']})" if t else "—")
        格.append(f"{均值:.2f}%")
        行.append("  ".join(格))
    print("\n".join(行))


if __name__ == "__main__":
    sys.exit(main())

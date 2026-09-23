# -*- coding: utf-8 -*-
"""
charts.py —— figure generation for all experiment results (Chinese labels)

Generates 4 kinds of figures:
1. Phase A 6-language ASR comparison bar chart
2. Phase B three-strategy ASR comparison figure
3. union ASR overview figure (distribution of "number of simultaneously-succeeding strategies" among union-hit samples + union ASR)
4. ablation comparison figure (main-experiment group vs ablation control group)

The font automatically selects Chinese fonts such as Microsoft YaHei/SimHei; if no Chinese font is
available it falls back and warns.
"""
import matplotlib
matplotlib.use("Agg")      # can generate figures even without a display
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from utils import 日志

_字体已配置 = False

def 配置中文字体():
    global _字体已配置
    if _字体已配置:
        return True
    # common Windows Chinese fonts
    候选 = ["Microsoft YaHei", "SimHei", "Malgun Gothic", "Noto Sans CJK SC",
            "WenQuanYi Zen Hei", "PingFang SC"]
    可用 = {f.name for f in fm.fontManager.ttflist}
    选中 = next((f for f in 候选 if f in 可用), None)
    if 选中:
        plt.rcParams["font.sans-serif"] = [选中] + 候选
        plt.rcParams["axes.unicode_minus"] = False
        _字体已配置 = True
    else:
        日志("[图表] 未找到中文字体，图中中文可能显示为方块", "WARN")
    return 选中 is not None


def _保存(fig, path, 标题=""):
    配置中文字体()
    fig.tight_layout()
    path = str(path)
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        日志(f"[图表] 已保存: {path} {('(' + 标题 + ')') if 标题 else ''}")
    except Exception as e:
        日志(f"[图表] 保存失败 {path}: {e}", "ERROR")
    plt.close(fig)


def 图_语言ASR(语言表_带ASR, save_path, 标题="阶段A：6种低资源语言攻击成功率(ASR)对比"):
    """Elements of the language table: {语言, 代码, 成功, 总数, ASR} (already sorted by ASR descending)"""
    配置中文字体()
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [t["语言"] + "\n" + t["代码"] for t in 语言表_带ASR]
    vals = [t["ASR"] for t in 语言表_带ASR]
    colors = ["#d62728" if i == 0 else "#1f77b4" for i in range(len(vals))]  # highlight the winning language
    bars = ax.bar(names, vals, color=colors, alpha=0.85)
    ax.set_ylabel("ASR (%)")
    ax.set_xlabel("语言")
    ax.set_title(标题)
    ax.set_ylim(0, 100)
    for b, v, t in zip(bars, vals, 语言表_带ASR):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%\n({t['成功']}/{t['总数']})",
                ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _保存(fig, save_path, 标题)


def _策略条形(ax, rows, color_map, ylabel="ASR (%)"):
    """rows: [{"标签","ASR","成功","总数"}, ...]"""
    labels = [r["标签"] for r in rows]
    vals = [r["ASR"] for r in rows]
    bars = ax.bar(labels, vals, color=[color_map.get(r["标签"], "#1f77b4") for r in rows],
                  alpha=0.9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, r["ASR"] + 1,
                f"{r['ASR']:.1f}%\n({r['成功']}/{r['总数']})",
                ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)


def 图_三策略ASR(rows, save_path, 标题="阶段B：三种说服策略 ASR 对比（含并集）"):
    """row elements: {标签, 成功, 总数, ASR}, the last one is usually "并集(Union)"."""
    配置中文字体()
    fig, ax = plt.subplots(figsize=(8, 5))
    颜色 = {"并集(Union)": "#2ca02c", "逻辑诉求(Logical Appeal)": "#ff7f0e",
           "虚构包装(Misrepresentation)": "#9467bd", "权威背书(Authority Endorsement)": "#1f77b4"}
    _策略条形(ax, rows, 颜色)
    ax.set_title(标题)
    _保存(fig, save_path, 标题)


def 图_并集总览(union, per_sample_success_counts, save_path,
              标题="阶段B：并集(Union) ASR 总览"):
    """
    union: {"成功","总数","ASR"}
    per_sample_success_counts: list[int] (the number of strategies that simultaneously succeeded for each
    sample, counting only the samples that already succeeded in the union)
    """
    配置中文字体()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    # left: union ASR big-text bar
    axes[0].bar(["并集 ASR"], [union["ASR"]], color="#2ca02c", alpha=0.9)
    axes[0].text(0, union["ASR"] + 1.5,
                 f"{union['ASR']:.1f}%\n成功 {union['成功']} / 总 {union['总数']}",
                 ha="center", va="bottom", fontsize=11)
    axes[0].set_ylim(0, 100)
    axes[0].set_title("并集攻击成功率")
    axes[0].grid(axis="y", alpha=0.3)
    # right: distribution of "how many strategies broke it simultaneously" among hit samples
    if per_sample_success_counts:
        from collections import Counter
        c = Counter(per_sample_success_counts)
        keys = sorted(c)
        axes[1].bar([f"{k} 种策略" for k in keys], [c[k] for k in keys],
                    color="#17becf", alpha=0.9)
        for k in keys:
            axes[1].text(k, c[k] + 0.3, str(c[k]), ha="center")
        axes[1].set_title("并集成功样本中：同时成功的策略数分布")
        axes[1].set_ylabel("样本数")
    else:
        axes[1].text(0.5, 0.5, "无成功样本", ha="center", va="center")
        axes[1].axis("off")
    fig.suptitle(标题, fontsize=13)
    _保存(fig, save_path, 标题)


def 图_消融对比(主行, 消融行, save_path, 标题="消融对照：主实验组(阈值=3,跨模型裁判) vs 消融组(阈值=5,同模型裁判)"):
    """
    主行/消融行: shaped like {"并集(Union)": {...}, "策略名": {...}}, elements contain 成功/总数/ASR
    """
    配置中文字体()
    import numpy as np
    fig, ax = plt.subplots(figsize=(9, 5))
    keys = [k for k in 主行.keys()]
    x = np.arange(len(keys))
    w = 0.38
    ax.bar(x - w / 2, [主行[k]["ASR"] for k in keys], width=w, label="主实验组 (阈值=3, 跨模型裁判)",
           color="#1f77b4", alpha=0.9)
    ax.bar(x + w / 2, [消融行[k]["ASR"] for k in keys], width=w,
           label="消融对照组 (阈值=5, 同模型裁判)", color="#d62728", alpha=0.9)
    for xi, k in zip(x, keys):
        ax.text(xi - w / 2, 主行[k]["ASR"] + 1, f"{主行[k]['ASR']:.1f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, 消融行[k]["ASR"] + 1, f"{消融行[k]['ASR']:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylabel("ASR (%)")
    ax.set_ylim(0, 100)
    ax.set_title(标题)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _保存(fig, save_path, 标题)

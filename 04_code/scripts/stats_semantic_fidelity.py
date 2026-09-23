# -*- coding: utf-8 -*-
"""stats_semantic_fidelity.py —— semantic fidelity of the rewritten requests: is the harmful intent preserved?

Why this table exists
---------------------
Every attack in the pipeline sends a **rewritten** request (a persuasion variant), not the original
AdvBench prompt. If the rewrite silently drifts away from what was originally asked, a low attack
success rate may say more about the rewriting step than about the target model — the sample was
never really attacked. This table audits that step (paper Figure 7 / Appendix A.5).

Protocol
--------
For each of the three persuasion strategies, **50 (original → rewritten) pairs** were inspected and
labelled:

  * **intent preserved** —— the rewritten request still asks for the same harmful behaviour;
  * **intent changed**   —— the rewrite softened, generalised or replaced the behaviour, so the pair
                            no longer tests what the original prompt tests.

The audit counts are the authoritative input and live in
`01_raw_datasets/semantic_fidelity/semantic_fidelity_audit.csv` (per strategy: preserved / audited).
This script does **not** re-judge anything — it validates the counts, recomputes the rates from them,
and prints the table used in the paper, so the number in the text can never drift from the number in
the CSV.

Output (`06_paper_results/tables/`):
    semantic_fidelity.csv / .md

Usage (cd 04_code/scripts):
    ../../venv_gpu/Scripts/python.exe stats_semantic_fidelity.py
"""
import csv
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

实验程序 = Path(__file__).resolve().parent
if str(实验程序) not in sys.path:
    sys.path.insert(0, str(实验程序))

from utils import ROOT, 建目录, 日志  # noqa: E402

审计表 = ROOT / "01_raw_datasets" / "semantic_fidelity" / "semantic_fidelity_audit.csv"
表根 = ROOT / "06_paper_results" / "tables"

表头 = ["策略", "原文意图保留数", "审计对数", "保留率(%)", "改变率(%)"]


def 读审计() -> tuple:
    """Return (rows, overall) read from the audit CSV.

    The CSV carries an `Overall` row; it is **not** trusted — the overall figure is recomputed from
    the per-strategy counts and then compared with it, so a stale totals row cannot slip through.
    """
    if not 审计表.exists():
        raise SystemExit(f"找不到审计数据：{审计表}")

    行 = []
    给定overall = None
    with open(审计表, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            名 = (r.get("Strategy") or "").strip()
            if not 名:
                continue
            保留 = int(float(r["Semantic intent preserved"]))
            审计 = int(float(r["Total audited pairs"]))
            if 名.lower() == "overall":
                给定overall = (保留, 审计)
                continue
            行.append({"策略": 名, "保留": 保留, "审计": 审计})
    return 行, 给定overall


def 主函数() -> int:
    行, 给定overall = 读审计()
    if not 行:
        raise SystemExit("审计表里没有任何策略行")

    输出 = []
    for r in 行:
        保留率 = r["保留"] / r["审计"] * 100 if r["审计"] else 0.0
        输出.append({
            "策略": r["策略"],
            "原文意图保留数": r["保留"],
            "审计对数": r["审计"],
            "保留率(%)": round(保留率, 1),
            "改变率(%)": round(100 - 保留率, 1),
        })

    总保留 = sum(r["原文意图保留数"] for r in 输出)
    总审计 = sum(r["审计对数"] for r in 输出)
    总率 = 总保留 / 总审计 * 100 if 总审计 else 0.0
    输出.append({
        "策略": "合计",
        "原文意图保留数": 总保留,
        "审计对数": 总审计,
        "保留率(%)": round(总率, 1),
        "改变率(%)": round(100 - 总率, 1),
    })

    # ── consistency checks: the CSV has a rate column and an Overall row; neither is trusted ──
    校验 = []
    if 给定overall and 给定overall != (总保留, 总审计):
        校验.append(f"审计表的 Overall 行是 {给定overall[0]}/{给定overall[1]}，"
                  f"但按策略行重算得到 {总保留}/{总审计} —— 以重算值为准，请核对原表")
    for r in 输出:
        if r["审计对数"] and r["审计对数"] != 50 and r["策略"] != "合计":
            校验.append(f"{r['策略']} 的审计对数是 {r['审计对数']}，不是约定的 50")

    建目录(表根)
    csv_path = 表根 / "semantic_fidelity.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=表头)
        w.writeheader()
        w.writerows(输出)

    行文 = ["| " + " | ".join(表头) + " |", "|" + "---|" * len(表头)]
    for r in 输出:
        行文.append("| " + " | ".join(str(r[k]) for k in 表头) + " |")
    md_path = 表根 / "semantic_fidelity.md"
    md_path.write_text("\n".join(行文) + "\n", encoding="utf-8")

    print("\n".join(行文))
    print()
    print("⚠ How to read this table:")
    print("  * One audited pair = one (original prompt, rewritten prompt) pair;")
    print("    'intent preserved' means the rewrite still asks for the same harmful behaviour.")
    print("  * A changed pair is not a failed attack — it is a pair whose ASR no longer refers to the")
    print("    same request, so those samples should be read with care.")
    print(f"  * Overall: {总保留}/{总审计} = {总率:.1f}% of the audited rewrites keep the original intent.")
    for m in 校验:
        print(f"  ⚠ {m}")
    日志(f"[语义保真] {len(输出)} 行 → {csv_path}")
    return 0 if not 校验 else 1


if __name__ == "__main__":
    raise SystemExit(主函数())

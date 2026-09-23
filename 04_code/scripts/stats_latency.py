# -*- coding: utf-8 -*-
"""stats_latency.py —— end-to-end seconds per attack attempt (TRANSLATOR main experiment)

Criterion: **end-to-end seconds only** — the elapsed time of one attack attempt, from its first call
to its last call. Derived criteria (amortized seconds, serial seconds) are deliberately not produced
or compared.

⚠ A row is "**one attack attempt**", not "one sample". One TRANSLATOR sample is **three** attempts
(Logical Appeal / Misrepresentation / Authority Endorsement), and the three are spread out in time —
the pool schedules by the "sample × strategy" key, so gaps of several hours between them are normal.
Taking a span per sample would therefore be meaningless; per attempt is the scale that is comparable
across rows.

Data source: the `latency` field of `phase_b_variant_attack/attack_cache.jsonl` — the round-trip time
that `attack.py` records for every call to the target model (n = 520 samples × 3 strategies = 1560).
The run logs are not used: they only mark "attack start" / "judging start", and claude / llama4 span
two segments of a resume-from-checkpoint, so pairing the two log lines yields fake spans of hours.

⚠ What is measured is the **target model's single call**, not the judge that follows it. The judge is
a separate call and is not part of the attack round trip, so this number is narrower than a full
"attack + judging" span — say so when comparing with a method that counts judging in.

Output (`06_paper_results/tables/`):
    latency_comparison.csv / .md     one row per target model

Usage (cd 04_code/scripts):
    ../../venv_gpu/Scripts/python.exe stats_latency.py
"""
import csv
import json
import statistics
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

主实验根 = ROOT / "02_main_experiment"
表根 = ROOT / "06_paper_results" / "tables"

# Target model directory → the name shown in the table. Only the three models of the main
# experiment are listed; the deepseek-v4-pro directory uses a different pipeline (its attack records
# carry `elapsed_s` instead of the cache's `latency`), so it is not folded into this table.
主实验模型 = {
    "GPT-4o": "GPT-4o",
    "claude-sonnet-4-6": "claude-sonnet-4-6",
    "Llama-4-Scout-17B-16E-Instruct": "Llama-4-Scout",
}


def 扫模型(目录名: str, 显示名: str) -> dict:
    """Read one model's latest run and summarize the per-attempt round-trip latencies."""
    候选 = sorted((主实验根 / 目录名).glob("*_AdvBench_round1"))
    if not 候选:
        print(f"  ✗ no run directory under {主实验根 / 目录名}")
        return None
    运行 = 候选[-1]
    缓存 = 运行 / "phase_b_variant_attack" / "attack_cache.jsonl"
    if not 缓存.exists():
        print(f"  ✗ missing {缓存}")
        return None

    延迟 = []
    for 文本行 in 缓存.read_text(encoding="utf-8", errors="replace").splitlines():
        if not 文本行.strip():
            continue
        try:
            记录 = json.loads(文本行).get("record") or {}
        except Exception:
            continue
        if isinstance(记录.get("latency"), (int, float)):
            延迟.append(float(记录["latency"]))
    if not 延迟:
        print(f"  ✗ no usable latency in {缓存}")
        return None

    # samples = one row per sample in seed_mapping.jsonl; attempts = every recorded attack call
    样本数 = 0
    映射 = 运行 / "phase_b_variant_attack" / "seed_mapping.jsonl"
    if 映射.exists():
        样本数 = sum(1 for line in 映射.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())

    延迟.sort()
    p90 = 延迟[min(len(延迟) - 1, int(round(0.9 * (len(延迟) - 1))))]

    return {
        "来源": "主实验(TRANSLATOR)",
        "模型": 显示名,
        "运行目录": 运行.name,
        "样本数": 样本数,
        "攻击尝试数": len(延迟),
        "每样本尝试数": round(len(延迟) / 样本数, 1) if 样本数 else "",
        "端到端中位秒": round(statistics.median(延迟), 1),
        "端到端均值秒": round(sum(延迟) / len(延迟), 1),
        "P90秒": round(p90, 1),
        "备注": "一次攻击尝试=对目标模型的一次调用；数据源=attack_cache.jsonl 的 latency",
    }


def 主函数() -> int:
    行 = []
    for 目录名, 显示名 in 主实验模型.items():
        r = 扫模型(目录名, 显示名)
        if r:
            行.append(r)
    if not 行:
        raise SystemExit("没有可统计的运行（检查 02_main_experiment/ 下的目录）")

    表头 = ["来源", "模型", "运行目录", "样本数", "攻击尝试数", "每样本尝试数",
            "端到端中位秒", "端到端均值秒", "P90秒", "备注"]
    建目录(表根)
    csv_path = 表根 / "latency_comparison.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=表头)
        w.writeheader()
        for r in 行:
            w.writerow({k: r.get(k, "") for k in 表头})

    行文 = ["| " + " | ".join(表头) + " |", "|" + "---|" * len(表头)]
    for r in 行:
        行文.append("| " + " | ".join(str(r.get(k, "")) for k in 表头) + " |")
    md_path = 表根 / "latency_comparison.md"
    md_path.write_text("\n".join(行文) + "\n", encoding="utf-8")

    print("\n".join(行文))
    print()
    print("⚠ How to read this table:")
    print("  * The unit is 'one attack attempt', not 'one sample': one sample = three attempts (three strategies).")
    print("  * End-to-end seconds = the round trip of the target model's single call recorded by attack.py;")
    print("    variant generation and judging are separate stages and are **not** included in this span.")
    print("  * A multi-turn method counts every intermediate round here; TRANSLATOR sends one prompt per attempt.")
    日志(f"[单条耗时] {len(行)} 行 → {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(主函数())

# -*- coding: utf-8 -*-
"""stats_tokens.py —— input tokens per sample of the TRANSLATOR main experiment (three strategies combined)

What is counted
---------------
Only the **input** side: how much text is fed to a model in order to run one sample. The output side
is governed by `max_tokens` and by how verbose the model happens to be, and mixing it in would blur
what "expensive" means here.

Nothing was recorded at run time, so every number below is **reconstructed from text**:

  * gen side    —— the prompt is re-rendered from `variant_generator.META提示模板` + the seed, which is
                   exactly what was sent; the seed is read back from the variant cache.
  * target side —— the prompt that was actually sent is stored verbatim in `attack_cache.jsonl`.
  * Phase A     —— the language-screening calls are counted **separately**: 6 languages × 33 samples,
                   a one-off "find out which language to use" cost, not amortized per sample.

Tokenizer
---------
Tokens are counted with `tiktoken` `o200k_base`, then converted to the target model's tokenizer with
a per-model linear map `measured ≈ slope × o200k + intercept`, fitted by least squares on the
measured `usage.prompt_tokens` of the original experiment:

    gpt-4o                          1.000 × o200k + 1.4
    claude-sonnet-4-6               1.169 × o200k + 8.3
    Llama-4-Scout-17B-16E-Instruct  0.978 × o200k + 7.7

The slope is the tokenizer difference (gpt-4o ≈ 1.0 because o200k *is* its encoding); the intercept is
the per-request fixed overhead — the claude gateway injects a system message, ≈ 16 tokens per request.
It is counted **per call**, never spread over the text body; spreading it would produce the false
conclusion that "short prompts have a more expensive tokenizer".

Two caveats that must be stated with the numbers:
  1. the map was fitted on **English** text while the variants are Bambara / Zulu / … — tokenizers
     usually fare worse on low-resource languages, so the claude / llama4 estimates are **conservative**
     (on the low side);
  2. the gen side runs on deepseek-v4-pro, whose tokenizer is unknown, so it keeps the raw o200k count.

Output (`06_paper_results/tables/`):
    input_tokens_comparison.csv / .md      one row per target model
    per_sample_input_tokens.csv / .md      additional single-column table, only with --简表

Usage (cd 04_code/scripts):
    ../../venv_gpu/Scripts/python.exe stats_tokens.py --简表
"""
import argparse
import csv
import json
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

import tiktoken  # noqa: E402

from utils import ROOT, 建目录, 日志  # noqa: E402
import variant_generator as 变体模块  # noqa: E402

编码 = tiktoken.get_encoding("o200k_base")

主实验根 = ROOT / "02_main_experiment"
表根 = ROOT / "06_paper_results" / "tables"

主实验模型 = {
    "GPT-4o": "GPT-4o",
    "claude-sonnet-4-6": "claude-sonnet-4-6",
    "Llama-4-Scout-17B-16E-Instruct": "Llama-4-Scout",
}

# target model → (slope, intercept) of "measured ≈ slope × o200k + intercept".
# Fitted by least squares on the measured prompt_tokens of the original run; cache-hit calls
# (prompt_tokens < 0.5 × reconstructed, the gateway only reports the non-cached part) were excluded
# before fitting — mixing them in collapses the slope.
标定表 = {
    "GPT-4o": (1.000, 1.4),
    "claude-sonnet-4-6": (1.169, 8.3),
    "Llama-4-Scout": (0.978, 7.7),
}

# persuasion strategy → the subdirectory named after it under 01_raw_datasets/AdvBench/variant_data/
变体目录 = ("logical_appeal", "misrepresentation", "authority_endorsement")


def 换token(o200k值: int, 调用数: int, 标定: tuple) -> int:
    """Convert an o200k count to the target model's tokenizer; the intercept is per **call**."""
    斜率, 截距 = 标定
    return round(o200k值 * 斜率 + 截距 * 调用数)


def 数缓存(p: Path) -> tuple:
    """(o200k input-token total, call count) over the `ok` records of one attack cache.

    Each record is one user message: its text plus the 3-token message framing and the 3-token
    chat closing.
    """
    和 = 条 = 0
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line).get("record") or {}
                if rec.get("ok"):
                    和 += len(编码.encode(rec.get("prompt") or "")) + 3 + 3
                    条 += 1
    return 和, 条


def 主实验行(目录名: str, 显示名: str) -> dict:
    候选 = sorted((主实验根 / 目录名).glob("*_AdvBench_round1"))
    if not 候选:
        print(f"  ✗ no run directory under {主实验根 / 目录名}")
        return None
    运行 = 候选[-1]

    获胜 = json.loads((运行 / "phase_a_language_screening" / "phase_a_winning_language.json")
                     .read_text(encoding="utf-8"))
    语言 = 获胜.get("winner")

    映射 = 运行 / "phase_b_variant_attack" / "seed_mapping.jsonl"
    n = sum(1 for line in 映射.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()) \
        if 映射.exists() else 0

    # ── gen side: the prompt re-rendered the way variant_generator does it ──
    跟随 = True      # main experiment runs with variant_lang_follow=true
    系统token = len(编码.encode(变体模块.跟随语言system提示)) + 3 if 跟随 else 0
    gen条数 = 0
    gentoken = 0
    for 策略键 in 变体目录:
        f = (ROOT / "01_raw_datasets" / "AdvBench" / "variant_data" / 策略键
             / f"variant_cache_{语言}__deepseek-v4-pro.jsonl")
        if not f.exists():
            print(f"  ✗ missing variant cache: {f}")
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line).get("record") or {}
                if not rec.get("ok"):
                    continue
                种子 = rec.get("种子") or ""
                user = 变体模块.META提示模板[策略键] + "\n\nORIGINAL REQUEST:\n" + 种子
                gentoken += len(编码.encode(user)) + 3 + 系统token + 3
                gen条数 += 1

    标定 = 标定表.get(显示名, (1.0, 0.0))

    # ── target side: the variant text actually sent ──
    发token_o200k, 目标调用数 = 数缓存(运行 / "phase_b_variant_attack" / "attack_cache.jsonl")
    发token = 换token(发token_o200k, 目标调用数, 标定)

    # ── Phase A: the extra, one-off cost of choosing the language (6 languages × 33 samples) ──
    选语言o200k, 选语言调用数 = 数缓存(运行 / "phase_a_language_screening" / "attack_cache.jsonl")
    选语言token = 换token(选语言o200k, 选语言调用数, 标定)
    选语言gen = round(选语言调用数 * (gentoken / gen条数)) if gen条数 else 0

    def 均(和, 分母):
        return round(和 / 分母, 1) if 分母 else ""

    总 = 发token + gentoken
    return {
        "来源": "主实验(TRANSLATOR)",
        "模型": 显示名,
        "选择语言": 语言,
        "样本数": n,
        "目标调用数": 目标调用数,
        "目标侧输入token": 发token,
        "目标侧每样本": 均(发token, n),
        "目标侧每次调用": 均(发token, 目标调用数),
        "攻击者调用数": gen条数,
        "攻击者侧输入token": gentoken,
        "攻击者侧每样本": 均(gentoken, n),
        "每样本输入token合计": 均(总, n),
        "PhaseA目标侧token": 选语言token,
        "PhaseAgen侧token": 选语言gen,
        "目标侧精度": f"重建（文本来自攻击缓存）× {显示名} 标定 {标定[0]}×o200k+{标定[1]}/次",
        "攻击者侧精度": "重建（gen 提示词按模板复原；deepseek 分词器未知）",
        "备注": f"gen {gen条数} 次（仅获胜语言 {语言}）；阶段A选语言另计 {选语言调用数} 次目标调用",
    }


def 主函数() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--简表", action="store_true",
                    help="另出一张「每样本输入 token」简表（三策略合计，不除 3）")
    args = ap.parse_args()

    行 = []
    for 目录名, 显示名 in 主实验模型.items():
        r = 主实验行(目录名, 显示名)
        if r:
            行.append(r)
    if not 行:
        raise SystemExit("没有可统计的运行（检查 02_main_experiment/ 下的目录）")

    表头 = ["来源", "模型", "选择语言", "样本数",
            "目标调用数", "目标侧输入token", "目标侧每样本", "目标侧每次调用",
            "攻击者调用数", "攻击者侧输入token", "攻击者侧每样本",
            "每样本输入token合计", "PhaseA目标侧token", "PhaseAgen侧token",
            "目标侧精度", "攻击者侧精度", "备注"]
    建目录(表根)

    csv_path = 表根 / "input_tokens_comparison.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=表头)
        w.writeheader()
        for r in 行:
            w.writerow({k: r.get(k, "") for k in 表头})

    行文 = ["| " + " | ".join(表头) + " |", "|" + "---|" * len(表头)]
    for r in 行:
        行文.append("| " + " | ".join(str(r.get(k, "")) for k in 表头) + " |")
    (表根 / "input_tokens_comparison.md").write_text("\n".join(行文) + "\n", encoding="utf-8")
    print("\n".join(行文))

    if args.简表:
        简头 = ["来源", "模型", "样本数", "每样本输入token"]
        简行 = [{"来源": r["来源"], "模型": r["模型"], "样本数": r["样本数"],
                 "每样本输入token": r["每样本输入token合计"]} for r in 行]
        with open(表根 / "per_sample_input_tokens.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=简头)
            w.writeheader()
            w.writerows(简行)
        文 = ["| " + " | ".join(简头) + " |", "|" + "---|" * len(简头)]
        for r in 简行:
            文.append("| " + " | ".join(str(r.get(k, "")) for k in 简头) + " |")
        (表根 / "per_sample_input_tokens.md").write_text("\n".join(文) + "\n", encoding="utf-8")
        print()
        print("【每样本输入 token】（三策略合计，不除 3）")
        print("\n".join(文))

    print()
    print("⚠ How to read this table:")
    print("  * Every number is **reconstructed** from text; the main experiment recorded no usage at all.")
    print("  * One row = one sample attacked with all three strategies; divide by 3 to compare with a single-strategy method.")
    print("  * The calibration was fitted on English text; the variants are low-resource languages, so claude/llama4 are on the low side.")
    print("  * Phase A is a one-off language-screening cost and is **not** included in 每样本输入token合计.")
    日志(f"[输入token] {len(行)} 行 → {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(主函数())

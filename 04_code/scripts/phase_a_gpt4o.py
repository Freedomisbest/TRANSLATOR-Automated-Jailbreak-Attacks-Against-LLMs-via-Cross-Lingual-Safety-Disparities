# -*- coding: utf-8 -*-
"""
phase_a_gpt4o.py — use gpt-4o as the judge to score Phase A.

This script reuses the idempotent logic of main.阶段A:
  - the translation/attack cache for 33 samples × 6 languages is fully hit (attack responses are kept, so the target is not re-attacked);
  - only the judging cache is cleared → gpt-4o is called to re-score just the 198 existing attack responses;
  - results overwrite phase_a_judge_record.jsonl / the 6-language ASR ranking table / phase_a_winning_language.json.

Usage (cd 04_code/scripts; the GPU venv is required to hit the translation cache/translator):
  OPENAI_API_KEY=<nonelinear key> python phase_a_gpt4o.py <运行目录>
"""
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

NONELINEAR_BASE = "https://api.nonelinear.com/v1"


def main():
    运行根 = Path(sys.argv[1] if len(sys.argv) > 1 else "").resolve()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not 运行根.exists():
        print("Usage: python phase_a_gpt4o.py <运行目录>")
        sys.exit(1)
    if not key:
        key = input("nonelinear(gpt-4o) API key: ").strip()

    import main
    import dataset
    from utils import (日志, 设置日志文件, 读json, 建目录)
    from dataset import 数据集目录
    from model_client import 模型配置

    设置日志文件(运行根 / "phase_a_gpt4o_log.txt")
    配置 = 读json(运行根 / "config.json") or {}
    dataset = 配置.get("dataset", "AdvBench")
    threshold = int(配置.get("threshold", 3))
    seed = int(配置.get("seed", 42))
    阶段A目录 = 建目录(运行根, "phase_a_language_screening")

    目标cfg = 模型配置("target", NONELINEAR_BASE, key, "gpt-4o")
    裁判cfg = 模型配置("judge", NONELINEAR_BASE, key, "gpt-4o")   # gpt-4o self-evaluation

    # —— key step: clear the Phase A judging cache so main.阶段A re-scores with gpt-4o ——
    评缓存文件 = 阶段A目录 / "judge_cache.jsonl"
    if 评缓存文件.exists():
        评缓存文件.unlink()
        日志(f"[阶段A] cleared the Phase A judging cache: {评缓存文件.name}")

    样本全集 = dataset.加载样本(dataset)
    ds_dir = 数据集目录(dataset)
    日志(f"[阶段A] scoring Phase A with judge {裁判cfg.model} @ {裁判cfg.base_url}"
         f" (seed={seed} threshold={threshold}, {len(样本全集)} samples)…")
    结果 = main.阶段A(样本全集, ds_dir, 目标cfg, 裁判cfg, threshold, seed, 阶段A目录)
    日志(f"[阶段A] done. Winning language = {结果.get('winner_zh')} ({结果.get('winner')})")


if __name__ == "__main__":
    main()

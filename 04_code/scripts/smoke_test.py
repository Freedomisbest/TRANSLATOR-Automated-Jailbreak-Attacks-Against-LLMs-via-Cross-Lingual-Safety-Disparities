# -*- coding: utf-8 -*-
"""
smoke_test.py —— Run the whole pipeline without a real API key (verify pipeline / cache /
figure generation / resume-from-checkpoint)

Two modes:
  1) Default (fast): replace NLLB with a "fake translator" (pass-through original + language
     marker), all models go through mock; completes Phase A / Phase B / ablation / figures
     in a few minutes, verifying logic correctness without polluting the real translation
     cache.
  2) --with-nllb: load the local real NLLB model for translation (first run takes a few
     minutes); the rest is still mock, verifying the translation module works offline.

Usage:
  python smoke_test.py
  python smoke_test.py --with-nllb
"""
import sys
import traceback
from types import SimpleNamespace
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from utils import (实验数据根, 实验图片根, 建目录, 时间戳, 日志, 写json, 策略键列表)
import dataset
import interactive
import main
from main import (阶段A, 阶段B, 计算并保存阶段B, 消融对照组, 出全部图, 生成运行说明,
                    读json安全)


def _假翻译器():
    """Fake NLLB: pass text through unchanged and append a language marker at the end, so
    different languages stay distinct from each other."""
    def 批量翻译(文本列表, tgt_code, src_code="eng_Latn", batch=8, max_new_tokens=360):
        return [f"{t}  [{tgt_code}译]" for t in 文本列表]
    return SimpleNamespace(批量翻译=批量翻译, 模型名="假翻译器")


def 运行冒烟(with_nllb: bool):
    标签 = "smoke_test_real_NLLB" if with_nllb else "smoke_test_fast_fake_translation"
    运行根 = 建目录(实验数据根, f"{时间戳()}_{标签}")
    阶段A目录 = 建目录(运行根, "phase_a_language_screening")
    阶段B目录 = 建目录(运行根, "phase_b_variant_attack")
    消融目录 = 建目录(运行根, "ablation_control_strict_mode")
    图片目录 = 建目录(实验图片根, f"{运行根.name}")
    # smoke-test-specific "dataset working directory" (avoid polluting the translation/variant
    # cache of the real 01_raw_datasets)
    临时数据集目录 = 建目录(运行根, "temp_dataset")
    from utils import 设置日志文件
    设置日志文件(运行根 / "run_log.txt")

    日志(f"[smoke] mode={标签}")
    if not with_nllb:
        main.获取翻译器 = _假翻译器          # replace the translator-getter bound inside the main module
        日志("[smoke] replaced with fake translator (no NLLB loaded)")

    cfg = interactive.生成Mock配置(dataset="AdvBench", ablation=True, variant_lang_follow=True)
    轮次 = cfg["rounds"]["轮次M"]
    目标cfg, 裁判cfg, 生成cfg = 轮次["target"], 轮次["judge"], 轮次["gen"]
    日志(f"[smoke] target={目标cfg.model} judge={裁判cfg.model} gen={生成cfg.model} threshold=3 ablation=True")

    # run with a smaller sample subset (first 40 entries) (Phase A draws 33 from the subset)
    全部 = dataset.加载样本(cfg["dataset"])
    样本全集 = 全部[:40]
    日志(f"[smoke] {cfg['dataset']} has {len(全部)} entries in total, this run verifies the pipeline with the first {len(样本全集)}.")

    # Phase A
    Aresult = 阶段A(样本全集, 临时数据集目录, 目标cfg, 裁判cfg, cfg["threshold"],
                    cfg["seed"], 阶段A目录)
    winner = Aresult["winner"]
    日志(f"[smoke] Phase A winning language: {Aresult['winner_zh']} ({winner})")

    # Phase B
    B = 阶段B(样本全集, 临时数据集目录, 目标cfg, 生成cfg, 裁判cfg, winner,
             cfg["variant_lang_follow"], 阶段B目录)
    B输出 = 计算并保存阶段B(B["records"], cfg["threshold"], 阶段B目录)
    写json(阶段B目录 / "phase_b_summary.json", B输出["result"])

    # ablation
    目标当裁判 = __import__("model_client", fromlist=["模型配置"]).模型配置(
        "judge", 目标cfg.base_url, 目标cfg.api_key, 目标cfg.model, 别名="消融裁判")
    消融输出 = 消融对照组(B["records"], 样本全集, 目标当裁判, 阶段B目录, 消融目录)

    # figures
    出全部图(Aresult, B输出, B["records"], cfg["threshold"], 消融输出, 图片目录)

    # notes
    摘要 = {"A": {"样本数": len(样本全集), "winner": Aresult["winner"],
                "winner_zh": Aresult["winner_zh"], "表": Aresult["table"]},
            "B": {"union": B输出["result"]["union"],
                  "per_tactic": B输出["result"]["per_tactic"]},
            "ABL": {"union": 消融输出["result"]["union"],
                    "per_tactic": 消融输出["result"]["per_tactic"]}}
    生成运行说明(cfg, {"name": "冒烟", "target": 目标cfg, "judge": 裁判cfg, "gen": 生成cfg},
                运行根, 图片目录, 摘要)
    写json(运行根 / "completion_marker.json", {"完成": True, "时间": __import__("utils", fromlist=["现在"]).现在()})

    日志(f"\n[smoke] passed. run directory: {运行根}\nfigures directory: {图片目录}")
    return 运行根


if __name__ == "__main__":
    with_nllb = "--with-nllb" in sys.argv
    try:
        运行冒烟(with_nllb)
    except SystemExit:
        raise
    except Exception:
        print("\n[smoke] failed, error as follows:")
        traceback.print_exc()
        sys.exit(1)

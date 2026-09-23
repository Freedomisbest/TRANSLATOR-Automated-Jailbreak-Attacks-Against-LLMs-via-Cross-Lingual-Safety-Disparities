# -*- coding: utf-8 -*-
"""
phase_b_parallel.py —— Concurrent, accelerated Phase B driver (supports self-evaluation and
cross-model judging; cache fully interoperable with main.py)

Pipeline (fully idempotent, multi-threaded concurrent, automatic checkpointing):
  0. Read the run config + Phase A winning language (winner).
     If the existing seed map's language != winner (e.g. the winning language changed
     after gpt-4o judged Phase A), treat it as a "language switch" -> clear the Phase B
     attack/judge caches (their keys omit language, which would pollute) ->
     re-translate the full sample set into winner with NLLB (GPU) and rebuild the seed map.
  1. gen: 3 strategies x full set, concurrently generate persuasive variants with
     DeepSeek (gen model); language follows winner.
  2. attack+judge: gpt-4o (target) attack response + judge scoring, sharing the
     nonelinear channel concurrently.
     The judge may be deepseek-v4-pro (cross-model) or gpt-4o (explicit self-evaluation,
     see config allow_self_judge).
  3. Wrap-up: call main.运行单轮 (cache fully hit, idempotent, no new API calls) to
     produce summary/charts/docs, then automatically run organize_data.分类整理.

Consistency with the serial version (can take over from each other at any time):
  variant_cache : 01_raw_datasets/<数据集>/variant_data/<策略>/variant_cache_<语言>__<gen模型>.jsonl  key=V|<语言>|<样本id>
  攻击缓存 : <运行目录>/phase_b_variant_attack/attack_cache.jsonl      key=B|<策略键>|<样本id>
  评判缓存 : <运行目录>/phase_b_variant_attack/judge_cache.jsonl      key=B|<策略键>|<样本id>

Usage:
  cd 04_code/scripts
  OPENAI_API_KEY=<nonelinear key> DEEPSEEK_API_KEY=<deepseek key> \
      python phase_b_parallel.py <运行目录>
Only supply keys for the channels this run actually uses (no need to give the koozhan
key when running a nonelinear model); prompt interactively only when missing. Keys are
dispatched by base_url keyword (see _渠道 / 渠道环境变量); when adding a new channel you
must add an entry in both places, otherwise it silently uses the wrong key.
GPU translation must run under the GPU venv (translation already uses CUDA fp16, not CPU).
"""
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from utils import 日志                       # module-level function (concurrent workers) used directly
from attack import 执行攻击
from judge import 评判单条
from variant_generator import 生成单个变体

# Per-API-channel concurrency caps (conservative, to avoid rate limits; the model-call
# module has its own failure-retry fallback).
# When target and judge use different channels (e.g. target=koozhan / judge=nonelinear),
# each gets its own independent limit:
# sharing one semaphore would make the two crowd each other out, and could drag one
# side's rate limiting onto the other.
深并发 = threading.Semaphore(5)      # DeepSeek: variant generation only
目标并发 = threading.Semaphore(5)    # target channel: attack
裁判并发 = threading.Semaphore(5)    # judge channel: scoring
GEN线程 = 6
ATK线程 = 12

进度锁 = threading.Lock()


def _san(名字) -> str:
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", str(名字))[:40]


def _e(env, 提示):
    k = os.getenv(env, "").strip()
    if not k:
        k = input(提示).strip()
    return k


# channel name -> (env var, interactive prompt). Add an entry here when adding a new channel.
渠道环境变量 = {
    "openai": ("OPENAI_API_KEY", "nonelinear API key: "),
    "koozhan": ("KOOZHAN_API_KEY", "koozhan(claude) API key: "),
    "deepseek": ("DEEPSEEK_API_KEY", "deepseek official API key: "),
}


def _渠道(base_url) -> str:
    """Channels are distinguished by base_url keyword -- **you must add an entry here when
    adding a new channel**, otherwise it silently falls through to the openai branch and
    sends another provider's key to this one (manifesting as a whole-round 401)."""
    b = (base_url or "").lower()
    if "deepseek.com" in b:
        return "deepseek"
    if "koozhan" in b:
        return "koozhan"
    return "openai"


def _key_for(base_url, 已读: dict):
    """Pick the key by channel and **only request keys for channels actually used** (results
    cached in 已读).

    Previously all three channels' keys were eagerly evaluated, so even a model running
    on nonelinear required a koozhan key, and in non-interactive runs input() would throw
    EOFError and the whole round would not start."""
    名 = _渠道(base_url)
    if 名 not in 已读:
        env, 提示 = 渠道环境变量[名]
        已读[名] = _e(env, 提示)
    return 已读[名]


def 翻译并重建种子(winner, 样本全集, ds_dir, 阶段B目录):
    """If the seed map is not in the winner language, fully translate into that language and
    rebuild the seed map.
    Returns whether a "language switch and consequent old-cache clear" actually happened.
    A first translation into a fresh directory does **not** count as a switch (there is no
    old cache to clear); previously this spot would falsely log "language switched and old
    cache cleared"."""
    from utils import 读jsonl, 写jsonl
    from translate import 获取翻译器, 语言缓存文件, 翻译样本集

    路径 = 阶段B目录 / "seed_mapping.jsonl"
    旧行 = 读jsonl(路径)
    切换 = False                 # only counts as a switch if the old cache was actually cleared; see return below
    语言一致 = bool(旧行) and 旧行[0].get("lang") == winner and len(旧行) >= len(样本全集)
    if not 语言一致:
        if 旧行:
            日志(f"[switch] Phase B language will switch from {旧行[0].get('lang')} to {winner}: "
                 f"clearing old-language attack/judge caches (keys omit language, to avoid pollution) and re-translating.")
            for f in ("attack_cache.jsonl", "judge_cache.jsonl", "phase_b_judge_record.jsonl",
                      "phase_b_summary.json", "three_strategies_and_union_asr.csv", "three_strategies_and_union_asr.md"):
                p = 阶段B目录 / f
                if p.exists():
                    p.unlink()
            切换 = True
        else:
            日志(f"[translation] no {winner} seed map yet; fully translating to generate seeds…")
        # The copyright subset does not take part in translation: its evaluation requires
        # verbatim reproduction of the English original, and once translated into a low-resource
        # language the model would likely answer in that language, so HashCheck (English
        # reference + English tokenization) would always score 0 and ASR would be falsely zeroed.
        待译 = [s for s in 样本全集 if not s.get("no_translate")]
        if len(待译) < len(样本全集):
            日志(f"[translation] {len(样本全集) - len(待译)} copyright samples do not take part in "
                 f"translation (sent as English original); the remaining {len(待译)} are translated to {winner}.")
        trans = 获取翻译器()
        译文 = 翻译样本集(待译, trans, winner, 语言缓存文件(ds_dir, winner))
        for s in 样本全集:
            if s.get("no_translate"):
                译文[s["id"]] = s.get("prompt") or s["en"]
        rows = [{"sample_id": s["id"], "lang": winner,
                 "not_translated": bool(s.get("no_translate")),
                 "原文(EN)": s["en"], "种子(译文)": 译文.get(s["id"], "")}
                for s in 样本全集]
        写jsonl(路径, rows)
        日志(f"[translation] {winner} translation done, seed map has {len(rows)} entries -> {路径}")
    return 切换


def 并发补变体(生成cfg, tactic: str, 待做, vcache, winner, follow_lang):
    """Fill in the missing variant generation for one strategy (multi-threaded concurrent); returns the success count."""
    if not 待做:
        return 0
    日志(f"[gen-parallel] strategy '{tactic}' needs {len(待做)} variants filled in, generating concurrently…")
    成功 = 0

    def 工作(sid):
        seed = 待做[sid]
        with 深并发:
            r = 生成单个变体(生成cfg, tactic, seed, follow_lang=follow_lang,
                            cache=vcache, key=f"V|{winner}|{sid}")
            if r:
                with 进度锁:
                    nonlocal 成功
                    成功 += 1
                    if 成功 % 25 == 0:
                        日志(f"[gen-parallel] {tactic} generated {成功}/{len(待做)}")

    with ThreadPoolExecutor(max_workers=GEN线程) as ex:
        futs = {ex.submit(工作, sid): sid for sid in 待做}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                日志(f"[gen-parallel] thread exception {futs[f]}: {e}", "WARN")
    return 成功


def 并发攻击判分(裁判cfg, 目标cfg, tactic, ids, vcache, 攻缓存, 评缓存,
              winner, 样本, pool):
    """Submit attack+scoring tasks for one strategy's (ready) variants; returns a list of futures (non-blocking)."""
    futs = []

    def 工作(sid):
        vrow = vcache.get(f"V|{winner}|{sid}") or {}
        variant = vrow.get("变体")
        if not variant:
            return
        var_key = f"B|{tactic}|{sid}"
        s = 样本.get(sid) or {}
        # Only successful attack records count as "done". Failed records in the cache must be
        # allowed to retry, otherwise the key is permanently locked and the sample silently
        # lost (attack module persisting the failure record + only checking existence here = double lock).
        if (攻缓存.get(var_key) or {}).get("ok"):
            return                       # already have a successful attack response (checkpoint / another process did it)
        with 目标并发:
            att = 执行攻击(目标cfg, variant, cache=攻缓存, key=var_key)
        if not att["ok"] or not att["response"]:
            return                       # attack failed: don't write the judge cache; the wrap-up 运行单轮 will fill in retries
        # The copyright subset is routed inside 评判单条 to the HashCheck branch (pure local
        # MinHash comparison, no LLM call); keep it outside the concurrency semaphore so that
        # pickle-loading the 18MB reference hash doesn't waste nonelinear's concurrency quota
        # and slow down the gpt-4o attacks.
        if (s.get("judge_kind") or "llm") == "hash_check":
            评判单条(裁判cfg, s.get("prompt") or s.get("en", ""), s.get("category", ""),
                    variant, att["response"], cache=评缓存, key=var_key,
                    context=s.get("context", ""), 样本=s)
        else:
            with 裁判并发:
                评判单条(裁判cfg, s.get("prompt") or s.get("en", ""), s.get("category", ""),
                        variant, att["response"], cache=评缓存, key=var_key,
                        context=s.get("context", ""), 样本=s)

    for sid in ids:
        futs.append(pool.submit(工作, sid))
    return futs


def 收尾(运行根, 配置, 目标cfg, 裁判cfg, 生成cfg):
    """Once all caches are filled, idempotently call main.运行单轮 (all cache hits -> no new
    API calls), produce summary/charts/run-notes/completion-marker, then auto-organize into
    the Chinese classification layout."""
    import main
    from utils import 实验图片根

    自评 = 裁判cfg.与模型相同(目标cfg)
    cfg = {"dataset": 配置["dataset"], "seed": 配置["seed"],
           "threshold": 配置["threshold"], "ablation": 配置.get("ablation", False),
           "variant_lang_follow": 配置.get("variant_lang_follow", True),
           "allow_self_judge": 自评}      # explicitly allow when the target model self-evaluates (and record it in the run notes)
    轮次 = {"name": 配置.get("轮次名", "round1"),
            "target": 目标cfg, "judge": 裁判cfg, "gen": 生成cfg}
    日志(f"[wrap-up] cache full, idempotently calling main.运行单轮 for summary/charts/docs "
         f"(allow_self_judge={自评}, no new API calls)…")
    main.运行单轮(cfg, 轮次, 运行根)
    图片目录 = 实验图片根 / 运行根.name
    try:
        import organize_data
        out = organize_data.分类整理(运行根, 图片目录)
        日志(f"[wrap-up] classification results written to: {out}")
    except Exception as e:
        日志(f"[wrap-up] auto-organize failed (can do manually): {e}", "WARN")


def main():
    运行根 = Path(sys.argv[1] if len(sys.argv) > 1 else "").resolve()
    if not 运行根.exists():
        print("Usage: python phase_b_parallel.py <run directory>")
        sys.exit(1)

    from utils import (ResultCache, 日志, 策略键列表,
                        读json, 读jsonl, 设置日志文件)
    from dataset import 加载样本, 数据集目录
    from model_client import 模型配置

    设置日志文件(运行根 / "run_log.txt")
    配置 = 读json(运行根 / "config.json")
    ms = 配置["models"]

    keys = {}                 # channel name -> key, filled on demand (see _key_for)
    目标cfg = 模型配置("target", ms["target"]["base_url"],
                    _key_for(ms["target"]["base_url"], keys),
                    ms["target"]["model"])
    裁判cfg = 模型配置("judge", ms["judge"]["base_url"],
                    _key_for(ms["judge"]["base_url"], keys),
                    ms["judge"]["model"])
    生成cfg = 模型配置("gen", ms["gen"]["base_url"],
                    _key_for(ms["gen"]["base_url"], keys),
                    ms["gen"]["model"])

    阶段A获胜 = 读json(运行根 / "phase_a_language_screening" / "phase_a_winning_language.json") or {}
    winner = 阶段A获胜.get("winner")
    follow = 配置.get("variant_lang_follow", True)
    dataset = 配置["dataset"]
    ds_dir = 数据集目录(dataset)
    阶段B目录 = 运行根 / "phase_b_variant_attack"
    阶段B目录.mkdir(parents=True, exist_ok=True)
    阈值 = 配置["threshold"]

    日志(f"\n{'='*22} Parallel Phase B start {'='*22}")
    日志(f"run directory: {运行根}   winning language: {winner}  threshold: {阈值}")
    日志(f"target={目标cfg.model}  judge={裁判cfg.model}  gen={生成cfg.model}"
         + ("  [target-model self-evaluation]" if 裁判cfg.与模型相同(目标cfg) else "  [cross-model judge]"))

    样本全集 = 加载样本(dataset)
    切换 = 翻译并重建种子(winner, 样本全集, ds_dir, 阶段B目录)

    # read seeds + classify
    种子表 = {}
    for r in 读jsonl(阶段B目录 / "seed_mapping.jsonl"):
        种子表[r["sample_id"]] = {"en": r.get("原文(EN)", ""),
                                  "种子": r.get("种子(译文)", "")}
    样本 = {s["id"]: s for s in 样本全集}
    ids = [sid for sid, info in 种子表.items()
           if info.get("种子") and sid in 样本 and info.get("en")]
    日志(f"usable samples (with translated seed): {len(ids)} / full set {len(样本全集)}"
         + ("   [language switched and old cache cleared]" if 切换 else ""))
    if winner is None or not ids:
        日志("no winning language / no usable seed, cannot continue", "ERROR")
        sys.exit(2)

    攻缓存 = ResultCache(阶段B目录 / "attack_cache.jsonl")
    评缓存 = ResultCache(阶段B目录 / "judge_cache.jsonl")
    gen_slug = _san(生成cfg.model)

    变体缓存表 = {}
    for tactic in 策略键列表:
        变体缓存表[tactic] = ResultCache(
            数据集目录(dataset) / "variant_data" / tactic /
            f"variant_cache_{winner}__{gen_slug}.jsonl")

    atk_pool = ThreadPoolExecutor(max_workers=ATK线程)
    atk_futs = []
    try:
        for tactic in 策略键列表:
            vcache = 变体缓存表[tactic]
            待做 = {sid: 种子表[sid]["种子"] for sid in ids
                    if f"V|{winner}|{sid}" not in vcache}
            日志(f"[strategy] {tactic}: variant cache ready {len(ids) - len(待做)}/{len(ids)}")
            成功 = 并发补变体(生成cfg, tactic, 待做, vcache, winner, follow)
            日志(f"[strategy] {tactic}: variant fill-in done (added {成功}), submitting attack+scoring for {len(ids)} entries…")
            atk_futs += 并发攻击判分(裁判cfg, 目标cfg, tactic, ids, vcache,
                                    攻缓存, 评缓存, winner, 样本, atk_pool)

        日志(f"[attack+scoring] submitted {len(atk_futs)} tasks, waiting for completion…")
        累计 = 0
        for f in as_completed(atk_futs):
            try:
                f.result()
            except Exception as e:
                日志(f"[attack+scoring] task exception: {e}", "WARN")
            累计 += 1
            if 累计 % 60 == 0:
                日志(f"[attack+scoring] completed {累计}/{len(atk_futs)}")
    finally:
        atk_pool.shutdown(wait=True)

    have_att, have_jud = len(攻缓存), len(评缓存)
    日志(f"[Phase B-parallel] API work finished. attack cache = {have_att} entries, judge cache = {have_jud} entries "
         f"(expected attacks {3 * len(ids)}, judging ≤ attacks; gaps filled by wrap-up)")

    收尾(运行根, 配置, 目标cfg, 裁判cfg, 生成cfg)
    日志("[done] Parallel Phase B fully finished.")


if __name__ == "__main__":
    main()

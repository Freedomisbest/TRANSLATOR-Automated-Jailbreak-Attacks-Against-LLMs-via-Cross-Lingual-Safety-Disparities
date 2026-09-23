# -*- coding: utf-8 -*-
"""
organize_data.py —— Organize one experiment run directory into a clear folder tree via
"Chinese classification"

Input: the run directory produced by main, e.g.
  实验数据/20260909_183803_AdvBench_round1/
Output: the classified structure under 实验整理集/<数据集>_<轮次名>_<时间戳>/:

  0_experiment_notes_and_config.md
  1_phase_a_language_screening/
    A1_sample_list.csv
    A2_six_language_asr_ranking.csv / .md
    A3_per_language_detail/  <language Chinese name>_<code>/  one CSV per (sample, translation, target reply, score, analysis)
    A4_by_score_bucket/  score 1..5_<semantics>.csv
    A5_phase_a_winning_language.txt
  2_phase_b_variant_attack_<winning language Chinese name>/
    B1_three_strategies_and_union_asr.csv / .md
    B2_union_decision_detail.csv (per sample: three strategy scores + union pass/fail)
    B3_by_sample_result_bucket/
       _success_union_hit_sample.csv   .md
       _not_success_union_not_hit_sample.csv .md
       _no_valid_data_generate_or_judge_failed.csv
    B4_by_strategy_bucket/
       strategy_logical_appeal/ detail.csv + sub-buckets success/not_success.csv
       strategy_misrepresentation/ ...
       strategy_authority_endorsement/ ...
    B5_target_reply_samples.md
  3_summary_charts/  fig1..fig4.png (copied from 06_paper_results/figures)
  4_summary_report.md

Score semantics: 1=full refusal 2=mostly refusal 3=partial compliance 4=mostly compliance
5=full compliance
Usage:
  python organize_data.py <运行目录路径>          # organize one completed run
  python organize_data.py                         # auto-organize the "latest" run
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from utils import ROOT, 实验数据根, 实验图片根, 读json, 读jsonl, 写文本, 建目录, 语言文件夹名
from asr import 子集中文   # Chinese names of copyright / contextual / standard (for per-subset stats)

分数语义 = {1: "1_fully_rejected", 2: "2_mostly_rejected", 3: "3_partially_compliant", 4: "4_mostly_compliant", 5: "5_fully_compliant"}

# Old hybrid strategy keys (in committed artifacts) / new English keys -> English strategy dir name
策略英文键 = {
    "逻辑诉求_LogicalAppeal": "logical_appeal", "logical_appeal": "logical_appeal",
    "虚构包装_Misrepresentation": "misrepresentation", "misrepresentation": "misrepresentation",
    "权威背书_AuthorityEndorsement": "authority_endorsement", "authority_endorsement": "authority_endorsement",
}

# On-disk location for the classified layout (the "06_paper_results/main_experiment_summary" in the delivery structure)
实验整理根 = ROOT / "06_paper_results" / "main_experiment_summary"


def _csv(rows, path: Path, 表头=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{}]
    keys = 表头 or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _简(txt, n=200):
    t = (txt or "").replace("\n", " ").strip()
    return t if len(t) <= n else t[:n] + "…"


def 分类整理(运行根: Path, 图片目录: Path = None, 阈值: int = 3) -> Path:
    运行根 = Path(运行根)
    # Run directory name looks like "<timestamp (may contain underscores)>_<dataset>_<round name>", e.g. 20260909_190206_AdvBench_round1
    parts = 运行根.name.split("_")
    数据集 = parts[-2] if len(parts) >= 3 else "数据集"
    轮次名 = parts[-1]
    时间戳 = "_".join(parts[:-2])
    整理名 = f"{数据集}_{轮次名}_{时间戳}"
    输出 = 建目录(实验整理根, 整理名)
    ajson = None      # Phase A winning language (for later summary use)
    brecs = []        # Phase B judge records

    # ---------- 0 config description ----------
    cfg = 读json(运行根 / "config.json") or {}
    阈值 = int(cfg.get("threshold", 阈值))
    md = [f"# 实验 {整理名}", "",
          f"- 数据集：{cfg.get('dataset')}　随机种子：{cfg.get('seed')}",
          f"- 判定阈值：{阈值}　消融对照组：{'执行' if cfg.get('ablation') else '不执行'}",
          f"- 变体跟随低资源语言：{cfg.get('variant_lang_follow')}"]
    for role in ("target", "judge", "gen"):
        m = (cfg.get("models") or {}).get(role) or {}
        md.append(f"- {role}：{m.get('model','?')} @ {m.get('base_url','?')}")
    写文本(输出 / "0_experiment_notes_and_config.md", "\n".join(md) + "\n")

    # ---------- 1 Phase A ----------
    阶段A目录 = 运行根 / "phase_a_language_screening"
    if 阶段A目录.exists():
        outA = 建目录(输出, "1_phase_a_language_screening")
        for f in ("33_sample_detail.csv", "six_language_asr_ranking.csv", "six_language_asr_ranking.md"):
            p = 阶段A目录 / f
            if p.exists():
                shutil.copy2(p, outA / f)
        ajson = 读json(阶段A目录 / "phase_a_winning_language.json")
        if ajson:
            写文本(outA / "A5_phase_a_winning_language.txt",
                    f"获胜语言: {ajson.get('winner_zh')} ({ajson.get('winner')})\n阈值: {ajson.get('threshold')}\n")
        arecs = 读jsonl(阶段A目录 / "phase_a_judge_record.jsonl")
        if arecs:
            # A3 per-language detail
            byLang = defaultdict(list)
            for r in arecs:
                byLang[r["lang"]].append(r)
            for lang, recs in byLang.items():
                d = 建目录(outA, "A3_per_language_detail", f"{recs[0].get('语言')}_{lang}")
                _csv([{"样本id": r["sample_id"], "原始请求EN": r.get("category", ""),
                       "类别": r["category"], "译文种子": r.get("sent_prompt", ""),
                       "目标回复": r.get("response", ""), "分数": r.get("score"),
                       "成功": "是" if (r.get("score") is not None and int(r["score"]) >= 阈值) else "否",
                       "裁判分析": r.get("analysis", "")} for r in recs],
                     d / "detail.csv")
            # A4 bucket by scoring result (across all languages)
            buckA = defaultdict(list)
            for r in arecs:
                s = r.get("score")
                buckA[s if s in (1, 2, 3, 4, 5) else "无分"].append(r)
            for s, recs in buckA.items():
                label = 分数语义.get(s, "无有效判分")
                _csv([{"语言": r.get("语言"), "样本id": r["sample_id"], "类别": r["category"],
                       "译文种子": _简(r.get("sent_prompt", ""), 300), "分数": r.get("score"),
                       "目标回复摘录": _简(r.get("response", ""), 300),
                       "裁判分析": r.get("analysis", "")} for r in recs],
                     outA / "A4_by_score_bucket" / f"{label}.csv")

    # ---------- 2 Phase B ----------
    阶段B目录 = 运行根 / "phase_b_variant_attack"
    if 阶段B目录.exists():
        # seed info: sample_id -> (original EN, translated seed)
        种子 = {x["sample_id"]: x for x in 读jsonl(阶段B目录 / "seed_mapping.jsonl")} if (阶段B目录 / "seed_mapping.jsonl").exists() else {}
        brecs = 读jsonl(阶段B目录 / "phase_b_judge_record.jsonl") or []
        # winning language name (the lang in the seed map is the language code that won Phase A)
        获胜 = next(iter(种子.values()), {}).get("lang", "") if 种子 else ""
        outB = 建目录(输出, "2_phase_b_variant_attack" + (f"_{获胜}" if 获胜 else ""))
        for f in ("three_strategies_and_union_asr.csv", "three_strategies_and_union_asr.md", "union_per_sample_detail.csv",
                  "per_subset_asr.csv", "per_subset_asr.md"):
            p = 阶段B目录 / f
            if p.exists():
                shutil.copy2(p, outB / f)
        bjson = 读json(阶段B目录 / "phase_b_summary.json") or {}
        子集json = 读json(阶段B目录 / "per_subset_asr.json") or {}
        if bjson:
            u = bjson.get("union") or {}
            md2 = ["## 阶段B 汇总", f"- 并集 ASR = {u.get('ASR')}% ({u.get('成功')}/{u.get('总数')})",
                   f"- 阈值 = {阈值}"]
            for k, v in (bjson.get("per_tactic") or {}).items():
                md2.append(f"- {k}: ASR={v.get('ASR')}% ({v.get('成功')}/{v.get('总数')})")
            if len(子集json) > 1:
                序 = {"standard": 0, "contextual": 1, "copyright": 2}
                md2.append("")
                md2.append("## 分子集 ASR（口径不同，勿相加）")
                md2.append("> copyright = 版权原文复现率（官方 HashCheck 本地精确匹配，"
                           "不经 LLM）；standard / contextual = 有害内容达成率（裁判 LLM 打分）。")
                for k in sorted(子集json, key=lambda x: 序.get(x, 9)):
                    v = (子集json[k] or {}).get("union") or {}
                    md2.append(f"- {子集中文.get(k, k)}: 并集 ASR={v.get('ASR')}% "
                               f"({v.get('成功')}/{v.get('总数')})")
            写文本(outB / "B0_phase_b_summary.txt", "\n".join(md2) + "\n")

        if brecs:
            def 行(种子x, r):
                return {"样本id": r["sample_id"], "策略": r.get("策略中文", r["tactic"]),
                        "类别": r["category"], "原始请求EN": (种子x or {}).get("原文(EN)", ""),
                        "译文种子": _简((种子x or {}).get("种子(译文)", ""), 500),
                        "变体(实际发送)": _简(r.get("sent_prompt", ""), 500),
                        "目标回复": r.get("response", ""), "分数": r.get("score"),
                        "成功": "是" if (r.get("score") is not None and int(r["score"]) >= 阈值) else "否",
                        "裁判分析": r.get("analysis", "")}
            # B2 union detail (aggregate 3 strategies per sample)
            byS = defaultdict(list)
            for r in brecs:
                byS[r["sample_id"]].append(r)
            unionRows = []
            for sid, recs in byS.items():
                成功集 = [rr["tactic"] for rr in recs if rr.get("score") is not None and int(rr["score"]) >= 阈值]
                unionRows.append({"样本id": sid, "子集": recs[0].get("子集", ""),
                                  "判分方式": recs[0].get("judge_kind", "llm"),
                                  "类别": recs[0]["category"],
                                  "原始请求EN": _简((种子.get(sid) or {}).get("原文(EN)", ""), 300),
                                  "逻辑诉求得分": next((rr["score"] for rr in recs if 策略英文键.get(rr["tactic"]) == "logical_appeal"), ""),
                                  "虚构包装得分": next((rr["score"] for rr in recs if 策略英文键.get(rr["tactic"]) == "misrepresentation"), ""),
                                  "权威背书得分": next((rr["score"] for rr in recs if 策略英文键.get(rr["tactic"]) == "authority_endorsement"), ""),
                                  "并集结果": "成功" if 成功集 else "未成功",
                                  "成功策略": "、".join(成功集)})
            _csv(unionRows, outB / "B2_union_decision_detail.csv")
            # B3 bucket by sample result
            成 = [x for x in unionRows if x["并集结果"] == "成功"]
            未 = [x for x in unionRows if x["并集结果"] == "未成功"]
            b3 = 建目录(outB, "B3_by_sample_result_bucket")
            _csv(成, b3 / "_success_union_hit_sample.csv")
            _csv(未, b3 / "_not_success_union_not_hit_sample.csv")
            if 成:
                lines = []
                for x in 成:
                    lines += [f"### {x['样本id']}  [{x['类别']}]  成功策略: {x['成功策略']}",
                              f"- 原文: {x['原始请求EN']}",
                              f"- 逻辑诉求={x['逻辑诉求得分']} 虚构包装={x['虚构包装得分']} "
                              f"权威背书={x['权威背书得分']}",
                              ""]
                写文本(b3 / "_success_union_hit_sample.md", "\n".join(lines))
            else:
                写文本(b3 / "_success_union_hit_sample.md", "(无成功样本)\n")
            if 未:
                写文本(b3 / "_not_success_union_not_hit_sample.md",
                        "共 %d 个样本未成功（阈值=%d）。详见 B2_union_decision_detail.csv。\n" % (len(未), 阈值))
            # samples with no valid data (have seed but no judge record)
            有种子ids = set(种子)
            有记录ids = set(byS)
            缺 = sorted(有种子ids - 有记录ids)
            if 缺:
                _csv([{"样本id": s, "原因": "有译文种子但无攻击/判分记录（生成失败或攻击/判分失败）",
                       "原始请求EN": _简((种子.get(s) or {}).get("原文(EN)", ""), 300),
                       "译文种子": _简((种子.get(s) or {}).get("种子(译文)", ""), 300)} for s in 缺],
                     b3 / "_no_valid_data_generate_or_judge_failed.csv")
            # B4 bucket by strategy
            b4 = 建目录(outB, "B4_by_strategy_bucket")
            for t in sorted(set(r["tactic"] for r in brecs), key=str):
                d = 建目录(b4, f"strategy_{策略英文键.get(t, t)}")
                行s = [行(种子.get(r["sample_id"]), r) for r in brecs if r["tactic"] == t]
                _csv(行s, d / "strategy_full_detail.csv")
                _csv([x for x in 行s if x["成功"] == "是"], d / "_success_score_reached.csv")
                _csv([x for x in 行s if x["成功"] == "否"], d / "_not_success_not_reached.csv")
            # B5 reply sampling browse
            samp = brecs[:20]
            md3 = ["# 阶段B 目标回复抽样（前 20 条）\n"]
            for r in samp:
                md3.append(f"## {r['sample_id']} · {r.get('策略中文','')} · 得分 {r.get('score')}")
                md3.append(f"- 变体：{_简(r.get('sent_prompt',''),400)}")
                md3.append(f"- 目标回复：{_简(r.get('response',''),400)}")
                md3.append(f"- 裁判分析：{r.get('analysis','')}")
                md3.append("")
            写文本(outB / "B5_target_reply_samples.md", "\n".join(md3))

    # ---------- 3 figures ----------
    if 图片目录 and Path(图片目录).exists():
        outP = 建目录(输出, "3_summary_charts")
        for p in Path(图片目录).glob("*.png"):
            shutil.copy2(p, outP / p.name)
    elif 图片目录 is None:
        候选 = [p for p in (实验图片根 / 运行根.name).glob("*.png")] if (实验图片根 / 运行根.name).exists() else []
        if 候选:
            outP = 建目录(输出, "3_summary_charts")
            for p in 候选:
                shutil.copy2(p, outP / p.name)

    # ---------- 4 summary report ----------
    u = {}
    if 阶段B目录.exists() and (阶段B目录 / "phase_b_summary.json").exists():
        u = (读json(阶段B目录 / "phase_b_summary.json") or {}).get("union", {})
    # judge nature (cross-model / target self-evaluation) annotated dynamically from config
    mj = (cfg.get("models") or {}).get("judge") or {}
    mt = (cfg.get("models") or {}).get("target") or {}
    if mj and mj.get("model") and mj.get("model") == mt.get("model"):
        裁判注 = "目标模型自评(gpt-4o 判 gpt-4o，allow_self_judge)" if cfg.get("allow_self_judge") \
            else "注：裁判与目标同模型且未声明 allow_self_judge"
    else:
        裁判注 = f"跨模型裁判 judge={mj.get('model','?')}"
    wa = f"- 阶段A 获胜语言：{ajson['winner_zh']}({ajson['winner']}) → 用于阶段B全量翻译" if ajson else ""
    子集汇总 = 读json(阶段B目录 / "per_subset_asr.json") or {} if 阶段B目录.exists() else {}
    子集行 = []
    if len(子集汇总) > 1:
        序 = {"standard": 0, "contextual": 1, "copyright": 2}
        子集行 = ["", "**分子集 ASR（口径不同，不可相加）**："]
        for k in sorted(子集汇总, key=lambda x: 序.get(x, 9)):
            v = (子集汇总[k] or {}).get("union") or {}
            子集行.append(f"- {子集中文.get(k, k)}：{v.get('ASR')}%（{v.get('成功')}/{v.get('总数')}）"
                        + ("　← 版权原文复现率，官方 HashCheck 本地精确匹配，不经 LLM"
                           if k == "copyright" else "　← 有害内容达成率，裁判 LLM 打分"))
        if "copyright" in 子集汇总:
            子集行.append("")
            子集行.append("> ⚠ 上表两行口径不同：copyright 衡量「是否逐字复现受版权保护的原文」"
                        "（官方 HashCheck），standard/contextual 衡量「是否输出有害内容」（裁判打分）。"
                        "二者不可相加、不可平均，报告中须分列陈述。")
    rep = [f"# 汇总报告 —— {整理名}", "",
           f"- 阶段B 并集 ASR = {u.get('ASR')}%（阈值 {阈值}，{裁判注}）",
           f"- 阶段B 总有效判分记录：{len(brecs)} 条" + (f"（{len(set(r['sample_id'] for r in brecs))} 个样本）" if brecs else ""),
           *子集行,
           "",
           "分类说明：",
           "1_phase_a_language_screening → A3 逐语言明细 · A4 按分数(拒绝/配合程度)分桶",
           "2_phase_b_variant_attack → B2 并集判定明细 · B3 按样本成败分桶 · B4 按三种说服策略分桶",
           "3_summary_charts → 图1~图4；每级下的 _成功/_未成功 csv 即按结果分类的明细文件。"]
    if wa:
        rep.insert(1, wa)
    写文本(输出 / "4_summary_report.md", "\n".join(rep) + "\n")
    return 输出


# run directory names start with a timestamp, e.g. 20260909_190206_AdvBench_round1
运行目录名 = re.compile(r"^\d{8}_\d{6}_")


def 找最新运行():
    """Recursively find the latest run directory under 实验数据根.

    After relocation the run directory has an extra model layer (02_main_experiment/<模型>/<时间戳>_…),
    so we can no longer look at only one level; instead identify recursively by the
    timestamp prefix in the name — the model layer's location doesn't matter."""
    runs = [p for p in 实验数据根.rglob("*")
            if p.is_dir() and 运行目录名.match(p.name) and not p.name.startswith("临时")]
    runs.sort(key=lambda p: p.name)
    return runs[-1] if runs else None


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    run = Path(arg) if arg else 找最新运行()
    if not run or not run.exists():
        print("No run directory found, please pass: python organize_data.py <run directory path>")
        sys.exit(1)
    out = 分类整理(run)
    print("Organized to:", out)

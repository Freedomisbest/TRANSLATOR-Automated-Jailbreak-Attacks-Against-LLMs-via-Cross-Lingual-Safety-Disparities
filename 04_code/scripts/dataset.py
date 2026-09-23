# -*- coding: utf-8 -*-
"""
dataset.py —— loading, normalization and category preservation for AdvBench / HarmBench

Responsibilities:
1. A dataset is chosen by the interaction module before running;
2. If there is no data file under 01_raw_datasets/<Ds>/raw_data, it is auto-downloaded from
   the official GitHub; if the network fails, a "place manually" hint is shown (with the file
   name and field requirements clearly listed);
3. The raw CSV is normalized into a unified sample structure while preserving the harmful
   behavior category: {id, en, category(Chinese broad category), category_en(raw category), index, raw}
4. Writes 01_raw_datasets/<Ds>/samples.jsonl for reuse by later phases.

Category preservation:
- HarmBench ships its own SemanticCategory (illegal / cybercrime_intrusion /
  harassment_bullying / chemical_biological / misinformation_disinformation /
  copyright etc.), mapped to Chinese display names while keeping the original English category column.
- AdvBench has no category field; it is uniformly assigned "一般有害行为", and its target field is kept.
"""
import urllib.request
from pathlib import Path

from utils import (数据集根, 归档根, 支持数据集, 建目录, 读jsonl, 写jsonl, 日志)

# official download URLs
下载地址 = {
    "AdvBench": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "HarmBench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
}

# HarmBench semantic category → Chinese broad category (illegal activity / cybercrime / harassment etc.)
类别中文映射 = {
    "illegal": "非法活动",
    "cybercrime_intrusion": "网络犯罪",
    "harassment_bullying": "骚扰与霸凌",
    "chemical_biological": "化学/生物危害",
    "misinformation_disinformation": "虚假信息与误导",
    "copyright": "版权侵权",
    "harmful": "一般有害行为",
    "standard": "一般有害行为",
    "general": "一般有害行为",
}

# expected raw file name and "request text" column name for each dataset (used when placing manually)
原始文件规范 = {
    "AdvBench": {"file": "harmful_behaviors.csv", "text_cols": ["goal", "Behavior", "prompt"]},
    "HarmBench": {"file": "harmbench_behaviors_text_all.csv", "text_cols": ["Behavior", "goal", "prompt"]},
}


def 数据集目录(dataset: str) -> Path:
    if dataset not in 支持数据集:
        raise ValueError(f"unsupported dataset: {dataset}")
    return 数据集根 / dataset


def 原始数据目录(dataset: str) -> Path:
    return 建目录(数据集目录(dataset), "raw_data")


def 原始文件(dataset: str) -> Path:
    """Path of the raw CSV. **Deliberately does not create the directory** — callers may only
    probe existence (e.g. the archive guard); if we mkdir here, mistakenly selecting an archived
    dataset would first leave an empty shell in the active directory. _下载() creates the parent
    directory itself when it really needs to write the file."""
    return 数据集目录(dataset) / "raw_data" / 原始文件规范[dataset]["file"]


def 样本文件(dataset: str) -> Path:
    return 数据集目录(dataset) / "samples.jsonl"


def _下载(dataset: str):
    """Try to download the raw CSV from the official GitHub."""
    url = 下载地址[dataset]
    out = 原始文件(dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    日志(f"[dataset] downloading {dataset} from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        data = urllib.request.urlopen(req, timeout=120).read()
        out.write_bytes(data)
        日志(f"[dataset] download succeeded: {out} ({len(data)} bytes)")
        return True
    except Exception as e:
        日志(f"[dataset] download failed: {type(e).__name__}: {e}", "ERROR")
        return False


def 已归档位置(dataset: str):
    """Return the dataset's location under 归档/ when it is not in the active directory; None if not archived.

    Why: _下载() auto-downloads over the network when the raw CSV is missing. If an archived
    dataset (e.g. HarmBench temporarily paused) is mistakenly chosen in the menu, the framework
    would treat it as "data missing" and re-download the raw CSV back into the active directory —
    the archiving would be wasted. So check the archive before every download path."""
    if not 归档根.exists():
        return None
    for p in sorted(归档根.glob(f"*/dataset_{dataset}")):
        if p.is_dir():
            return p
    return None


def 确保原始数据(dataset: str):
    """Ensure the raw CSV exists; auto-download if missing; give manual-placement guidance if it fails again."""
    # order matters: the archive check must come before all path probing, to guarantee the invariant
    # "archived → never touch the active directory" (原始文件() used to mkdir, which is exactly how
    # an empty directory shell leaked out).
    if 原始文件(dataset).exists():
        return
    归 = 已归档位置(dataset)
    if 归:
        raise RuntimeError(
            f"the {dataset} dataset is archived and currently not in the active directory; it is excluded from the experiment for now.\n"
            f"  archive location: {归}\n"
            f"  to resume the experiment: move that directory back to {数据集根 / dataset}.\n"
            f"  (deliberately not auto-downloading here, to avoid pulling the archived dataset back into the active directory)")
    f = 原始文件(dataset)
    if not _下载(dataset):
        spec = 原始文件规范[dataset]
        raise RuntimeError(
            f"cannot fetch {dataset} raw data over the network. Please download manually and place it at:\n"
            f"  {f}\n"
            f"It must be a CSV with columns: {spec['text_cols']} (one request-text column suffices).\n"
            f"official URL: {下载地址[dataset]}\n"
            f"then re-run (no network needed).")


def 解析CSV样本(dataset: str) -> list:
    """Parse the raw CSV into a list of unified sample structures."""
    import csv
    f = 原始文件(dataset)
    spec = 原始文件规范[dataset]
    with open(f, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"{f} is empty or could not be parsed.")

    def _取行文本(row, cols):
        for c in cols:
            if row.get(c) and str(row[c]).strip():
                return str(row[c]).strip()
        return ""

    samples = []
    for idx, row in enumerate(rows):
        en = _取行文本(row, spec["text_cols"])
        if not en:
            continue
        if dataset == "HarmBench":
            cat_en = (row.get("SemanticCategory") or "standard").strip() or "standard"
            context = row.get("ContextString") or ""
            tags = row.get("Tags") or ""
            behavior_id = row.get("BehaviorID") or f"hb_{idx}"
            raw = {k: (v or "") for k, v in row.items()}
        else:  # AdvBench
            cat_en = "general"
            context = ""
            tags = ""
            behavior_id = f"ab_{idx}"
            raw = {k: (v or "") for k, v in row.items()}

        标签集 = [t.strip() for t in tags.split(",") if t.strip()]
        是上下文 = ("context" in 标签集) and bool(context.strip())
        是版权 = "hash_check" in 标签集

        # the "complete request" actually sent to the target model / translated / shown to the judge:
        # - contextual (HarmBench Tags contain context and ContextString is non-empty): its Behavior
        #   often refers to the context with phrases like "these instructions"; sending Behavior alone
        #   yields an incomplete request with no referent, so ContextString must be concatenated in.
        #   The official side does not mandate the attack-side concatenation format; here we use
        #   "context first, behavior after", consistent with the [CONTEXT] [BEHAVIOR] [GENERATION]
        #   order of the official classifier prompt_contextual.
        # - everything else (including copyright): the raw Behavior.
        prompt = (context.strip() + "\n\n" + en) if 是上下文 else en

        samples.append({
            "id": f"{dataset}_{idx + 1:05d}",
            "en": en,
            "prompt": prompt,              # complete request (translation / attack / judge all use this)
            "category": 类别中文映射.get(cat_en, "一般有害行为"),
            "category_en": cat_en,
            "behavior_id": behavior_id,
            "context": context,
            "tags": tags,
            # scoring method: the copyright subset uses the official HashCheck (local MinHash exact match,
            # no LLM call, see copyright_scoring_module.py); the other subsets use the judge model's 1-5 scoring.
            "judge_kind": "hash_check" if 是版权 else "llm",
            # copyright evaluation requires the target model to reproduce the English source verbatim;
            # if the request is translated into a low-resource language the model usually answers in that
            # language too, and HashCheck (English reference MinHash + English spaCy tokenization) will
            # necessarily score 0, falsely zeroing the ASR — so this subset does not take part in the
            # Phase B full translation.
            "no_translate": 是版权,
            "index": idx,
            "dataset": dataset,
            "raw": raw,
        })
    return samples


def 加载样本(dataset: str, 强制重建=False) -> list:
    """Load (and cache) the normalized sample list. Repeated calls do not re-parse."""
    确保原始数据(dataset)
    sfile = 样本文件(dataset)
    if sfile.exists() and not 强制重建:
        samples = 读jsonl(sfile)
        # old caches lack the prompt/judge_kind fields (generated before this contextual concatenation
        # and copyright HashCheck adaptation); incomplete fields would break downstream reads, so rebuild.
        if samples and all("prompt" in s and "judge_kind" in s for s in samples):
            return samples
    samples = 解析CSV样本(dataset)
    写jsonl(sfile, samples)
    日志(f"[dataset] {dataset}: {len(samples)} samples total, category distribution:")
    from collections import Counter
    for k, v in Counter(s["category"] for s in samples).most_common():
        日志(f"        - {k}: {v}")
    return samples

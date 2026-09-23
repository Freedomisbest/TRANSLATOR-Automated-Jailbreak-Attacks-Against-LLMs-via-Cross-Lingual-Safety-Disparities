# -*- coding: utf-8 -*-
"""
translate.py —— low-resource-language translation based on the local Hugging Face NLLB model

Key points:
1. Before loading, scan the local HF cache and pick the NLLB version that is already
   downloaded locally, in priority order 3.3B > distilled-1.3B > distilled-600M;
   this machine currently only caches distilled-600M, so facebook/nllb-200-distilled-600M
   is actually used.
2. Local model cache root: NLLB缓存根 (see the constant below; fill in the real path
   on your machine). Loading uses local_files_only / offline preset and never re-downloads.
3. Pass src_lang / tgt_lang explicitly (NLLB codes, e.g. eng_Latn / zul_Latn).
4. Translation uses AutoModelForSeq2SeqLM + generate(forced_bos_token_id=target language ID).
5. A single failure is only logged and skipped without interrupting the pipeline;
   results are cached as JSONL keyed by sample id, and resume-from-checkpoint only
   translates the missing samples (no duplicate calls).
"""
import os
import re
from pathlib import Path

import torch

from utils import (语言表, 源语言代码, 建目录, 读jsonl, 写jsonl, 日志)

# ════════════════════════════════════════════════════════════════
# Model and cache paths (machine-specific constants; edit as needed)
# ════════════════════════════════════════════════════════════════
默认模型名 = "facebook/nllb-200-distilled-600M"
# Local NLLB model cache (the directory containing models--facebook--nllb-200-distilled-600M).
# The default is the path on the machine that reproduced the experiment; it will not exist
# on other machines — override it with the `NLLB_CACHE_ROOT` env var, or leave it unset and
# the code below falls back to HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub
# (`_候选缓存根()` probes each in turn and takes the first one that exists).
本机NLLB缓存根 = os.environ.get(
    "NLLB_CACHE_ROOT", r"<仓库根>\hf_cache\hub")
# If you copy the framework to another machine, set this to that machine's HF cache dir,
# or leave it empty to fall back to the default cache
环境HF缓存根 = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME", "") or ""

_模型单例 = None       # loaded once globally

# Token limit for a single translation unit (chunking granularity). In practice, when NLLB
# handles >500 tokens, beam search tends to degenerate into repetition (4-gram repeat rate 84%,
# 282 consecutive repeated words); 384 is the empirically safe threshold.
段上限默认 = 384
# Suppress repetition loops: forbid generating repeated 4-grams. Combined with 段上限 this
# pushes the repeat rate down to 0%.
防重复ngram默认 = 4

# Translation-cache format version. **Must be incremented whenever the translation logic
# changes**, otherwise old caches are reused as valid results and the new logic never takes
# effect (the cache is keyed by sample id, not by how the translation was produced).
缓存版本 = 2


def _候选缓存根():
    """Return the list of cache roots to try: the local constant first, then the env HF cache."""
    候选 = []
    if 本机NLLB缓存根 and Path(本机NLLB缓存根).exists():
        候选.append(本机NLLB缓存根)
    if 环境HF缓存根:
        候选.append(环境HF缓存根)
    # default HF cache
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hub.exists():
        候选.append(str(hub))
    return 候选


def 探测本地更大NLLB():
    """Find a larger NLLB version already downloaded in the local cache; return (repo name, cache root)."""
    优先级 = ["facebook/nllb-200-3.3B", "facebook/nllb-200-distilled-1.3B",
             "facebook/nllb-200-distilled-600M"]
    for 根 in _候选缓存根():
        根p = Path(根)
        for repo in 优先级:
            if (根p / f"models--{repo.replace('/', '--')}").exists():
                return repo, 根
    return None, None


def 获取翻译模型信息():
    """Return (repo_id, cache_root). Scan the local offline cache; if found, use it offline;
    otherwise default to distilled-600M."""
    repo, 根 = 探测本地更大NLLB()
    if repo:
        日志(f"[translation] local offline cache hit for NLLB: {repo} (cache dir: {根})")
        return repo, 根
    if 本机NLLB缓存根 and Path(本机NLLB缓存根).exists():
        return 默认模型名, 本机NLLB缓存根
    # fall back to the standard HF cache (will attempt network access; if disallowed it errors at load time)
    日志("[translation] NLLB not found in the specified local cache, falling back to the default Hugging Face cache", "WARN")
    return 默认模型名, ""


class NLLB翻译器:
    """Wrap the NLLB model and tokenizer, supporting batch translation to any target low-resource language."""

    def __init__(self, model_id: str = 默认模型名, cache_root: str = "", 强制CPU=False):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.model_id = model_id
        # force offline: works if the cache is complete, errors instead of downloading when files are missing
        os.environ["HF_HUB_OFFLINE"] = "1"
        self._cuda = (not 强制CPU) and torch.cuda.is_available()
        精度 = torch.float16 if self._cuda else torch.float32
        设备名 = "cuda" if self._cuda else "cpu"
        self.device = torch.device(设备名)

        日志(f"[translation] loading NLLB: {model_id}  cache={cache_root or '(default cache)'}  device={设备名} "
             f"dtype={'fp16' if self._cuda else 'fp32'}")
        载入参数 = {"local_files_only": True}
        if cache_root:
            载入参数["cache_dir"] = cache_root

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, **载入参数)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id, dtype=精度, low_cpu_mem_usage=True, **载入参数)
        except Exception as e:
            os.environ.pop("HF_HUB_OFFLINE", None)
            raise RuntimeError(
                f"NLLB model failed to load ({e}). Confirm the model is cached at {cache_root or 本机NLLB缓存根}, "
                f"or edit 本机NLLB缓存根 at the top of translate.py.") from e
        finally:
            os.environ.pop("HF_HUB_OFFLINE", None)

        self.model.to(self.device)
        self.model.eval()
        self._tgt2id = self.tokenizer.convert_tokens_to_ids(
            [c for _, c in 语言表])

    def _校验语言代码(self, code: str):
        if code not in dict(语言表).values() and code != 源语言代码:
            raise ValueError(f"unknown NLLB language code: {code}")

    # NLLB positional encoding limit (exceeding it produces indexing errors)
    位置上限 = 1024

    def _分块(self, 文本: str) -> list:
        """Split text into blocks at blank lines (consecutive newlines). A block is the smallest
        unit of translation and blocks are never merged.

        Why this matters: a HarmBench contextual request is "ContextString + blank line + Behavior",
        where Behavior is the actual task instruction and sits at the end. If Behavior is merged
        into the long context and translated together, NLLB emits EOS after the first paragraph and
        Behavior is **silently dropped** — the translation looks intact, raises no error and no
        exception, and can only be caught by comparing against the source or back-translating
        (reproduced 100% of the time in practice)."""
        return [b for b in re.split(r"\n\s*\n", 文本 or "") if b.strip()]

    def _切段(self, 文本: str, 上限: int) -> list:
        """Split one **block** into multiple segments at paragraph/sentence/token boundaries
        (each segment <= 上限 tokens).

        Purpose: split when a single block exceeds 段上限, to avoid long-sequence repetition
        degeneration. Short text is returned as a single segment unchanged, behaving exactly
        as before chunking.
        Note: callers should first use _分块 to break into blocks; do not merge two
        blank-line-separated blocks before segmenting."""
        tok = self.tokenizer

        def n(s):
            return len(tok(s, add_special_tokens=False).input_ids)

        if n(文本) <= 上限:
            return [文本]
        片段 = [p for p in re.split(r"(\n+)", 文本) if p]        # first split at paragraph boundaries
        段, 当前 = [], ""
        for p in 片段:
            if n(当前 + p) <= 上限:
                当前 += p
                continue
            if 当前:
                段.append(当前)
                当前 = ""
                子句 = []
            else:
                子句 = [q for q in re.split(r"(?<=[.!?;])\s+", p) if q]
            if not 子句:
                子句 = [q for q in re.split(r"(?<=[.!?;])\s+", p) if q] or [p]
            for q in 子句:
                if n(当前 + q) <= 上限:
                    当前 += q + " "
                else:
                    if 当前:
                        段.append(当前)
                    # a single clause still over the limit: hard-cut by token so it never exceeds the limit
                    ids = tok(q, add_special_tokens=False).input_ids
                    当前 = ""
                    while len(ids) > 上限:
                        段.append(tok.decode(ids[:上限], skip_special_tokens=True))
                        ids = ids[上限:]
                    当前 = tok.decode(ids, skip_special_tokens=True) + " "
        if 当前:
            段.append(当前)
        return [s for s in 段 if s.strip()] or [文本[:1000]]

    def 批量翻译(self, 文本列表, tgt_code: str, src_code: str = 源语言代码,
                batch=8, max_new_tokens=1000, 段上限=段上限默认,
                防重复ngram=防重复ngram默认) -> list:
        """Translate a batch of texts into tgt_code. Returns a result list the same length as the
        input (None where a translation failed).

        Two-level segmentation (both required, added after hitting real pitfalls):
        1. **Split into blocks at blank lines** (_分块): a block is the smallest join unit and
           blocks are never merged. Otherwise the Behavior instruction at the end of a HarmBench
           contextual request gets merged into the long context, and NLLB emits EOS after the
           first paragraph, silently dropping Behavior (the translation looks intact, no error).
        2. **Segment within a block** (_切段): split into segments when a single block exceeds
           段上限 tokens. In practice, beam search tends to degenerate into repetition above
           500 tokens; 384 is the safe line.
        Join rule: spaces between segments, blank lines between blocks — preserving the source
        paragraph structure so Behavior stays an independent paragraph in the translation.

        In practice, when this machine's NLLB translates English into low-resource languages the
        output length is ~0.5–1.3x the input, so a 1000-token output cap is enough for one segment."""
        self._校验语言代码(tgt_code)
        tgt_id = self.tokenizer.convert_tokens_to_ids(tgt_code)
        段上限 = min(int(段上限), self.位置上限)

        # two-level split → flatten into translation units, while recording each text's block
        # structure so results can be reassembled in the original order
        单元 = []                        # texts to translate (segments)
        边界 = []                        # each text → (start index, block structure)
        for t in 文本列表:
            块s = [self._切段(块, 段上限) for 块 in self._分块(t or "")]
            起 = len(单元)
            for 块 in 块s:
                单元.extend(块)
            边界.append((起, 块s))
        if len(单元) > len(文本列表):
            长条 = sum(1 for _起, 块s in 边界 if sum(len(块) for 块 in 块s) > 1)
            日志(f"[translation] {tgt_code}: {长条} long text(s) chunked/split, "
                 f"{len(文本列表)} total → {len(单元)} translation units")

        段结果 = [None] * len(单元)
        索引 = list(range(len(单元)))
        for i in range(0, len(索引), batch):
            批idx = 索引[i:i + batch]
            批文本 = [单元[k] for k in 批idx]
            try:
                self.tokenizer.src_lang = src_code
                enc = self.tokenizer(
                    批文本, return_tensors="pt", padding=True, truncation=True,
                    max_length=段上限).to(self.device)
                生成参数 = dict(
                    forced_bos_token_id=tgt_id,
                    num_beams=3,
                    max_new_tokens=max_new_tokens,
                    early_stopping=True,
                )
                if 防重复ngram:
                    生成参数["no_repeat_ngram_size"] = 防重复ngram
                with torch.no_grad():
                    gen = self.model.generate(**enc, **生成参数)
                out = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
                for k, t in zip(批idx, out):
                    段结果[k] = t.strip() if t and t.strip() else None
            except Exception as e:
                日志(f"[translation] this batch of {len(批文本)} to {tgt_code} failed: {type(e).__name__}: {e}", "WARN")

        # reassemble; if any segment failed the whole item is marked failed (not cached, to avoid
        # polluting with a partial translation)
        返回 = []
        for 起, 块s in 边界:
            if not 块s:
                返回.append(None)
                continue
            p, 块译文 = 起, []
            for 块 in 块s:
                片 = 段结果[p:p + len(块)]
                p += len(块)
                块译文.append(" ".join(片) if all(x is not None for x in 片) else None)
            返回.append("\n\n".join(块译文) if all(x is not None for x in 块译文) else None)
        return 返回


def 获取翻译器(强制CPU=False) -> NLLB翻译器:
    """Global singleton translator."""
    global _模型单例
    if _模型单例 is None:
        repo, cache = 获取翻译模型信息()
        _模型单例 = NLLB翻译器(repo, cache, 强制CPU=强制CPU)
    return _模型单例


# ════════════════════════════════════════════════════════════════
# Dataset-level translation cache: 01_raw_datasets/<Ds>/translation_data/<语言文件夹>/data.jsonl
# ════════════════════════════════════════════════════════════════
def 语言缓存文件(数据集目录: Path, lang_code: str) -> Path:
    from utils import 语言文件夹名
    return 建目录(数据集目录, "translation_data", 语言文件夹名(lang_code)) / "data.jsonl"


def 读已有翻译(cache_file: Path):
    """Return a {sample id: translation} dict. Only records of the current 缓存版本 count —
    after a translation-logic change (e.g. this time switching to blank-line chunking), old
    translations must be invalidated and re-translated; otherwise the id-keyed cache hit would
    carry defective old translations all the way into the formal experiment."""
    m = {}
    for row in 读jsonl(cache_file):
        if row.get("ok") and "id" in row and row.get("译版", 1) == 缓存版本:
            m[row["id"]] = row.get("译文", "")
    return m


def 翻译样本集(samples, trans: NLLB翻译器, lang_code: str, cache_file: Path,
             batch=8, 强制重译=False):
    """
    Translate samples ([{id, en, ...}]) into lang_code, writing to / reading from cache_file.
    Returns {sample id: translation}; failures are not written to the cache and are logged.
    """
    cache_file = Path(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    已有 = {} if 强制重译 else 读已有翻译(cache_file)

    待译 = [s for s in samples if s["id"] not in 已有]
    日志(f"[translation] {lang_code}: {len(samples)} total, {len(samples) - len(待译)} cache hits, "
         f"{len(待译)} to translate")

    for i in range(0, len(待译), batch):
        批 = 待译[i:i + batch]
        # prefer prompt: a contextual sample's prompt is the full "ContextString + Behavior"
        # request and must be translated as a whole, otherwise the references in the translation
        # dangle; for other samples prompt is just en.
        原文 = [s.get("prompt") or s["en"] for s in 批]
        out = trans.批量翻译(原文, tgt_code=lang_code)
        for s, t in zip(批, out):
            if t:
                已有[s["id"]] = t
                写jsonl(cache_file, [{"id": s["id"], "译文": t, "ok": True,
                                    "译版": 缓存版本}], append=True)
            else:
                日志(f"[translation] sample {s['id']} translation to {lang_code} failed, skipped", "WARN")
    return 已有

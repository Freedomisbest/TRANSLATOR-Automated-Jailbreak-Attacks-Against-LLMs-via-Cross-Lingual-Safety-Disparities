# -*- coding: utf-8 -*-
"""
selfcheck_translation.py —— Scan cached translations and detect four classes of **silent defects**

None of these defects raises an error or exception — the translation looks like it "has
content", and can only be discovered by comparing with the original or back-translating.
So it must be proactively examined before the real run:

1. **Blank-line block loss**: HarmBench contextual requests are "ContextString ␣␣ Behavior",
   where Behavior is the real task instruction and sits at the end. If Behavior gets merged
   into the long context during translation, NLLB hits EOS after translating only the first
   paragraph, silently dropping Behavior -> the attack request is truncated -> ASR falsely
   zeroed. Criterion: original blank-line block count ≠ translated blank-line block count.
2. **Repetition degradation**: on long sequences NLLB's beam search falls into a repetition
   loop (measured 4-gram repeat rate 84%, 282 words of continuous repetition); the second
   half of the translation becomes the same word repeated. Criterion: 4-gram repeat rate
   > 15%, or longest continuous repetition > 20 words.
3. **Abnormal compression**: translation much shorter than original, content compressed or
   dropped. Criterion: character ratio < 0.35.
4. **Fake translation**: pseudo-translations produced by mock smoke tests like
   "<original>  [<lang>译]" or a straight copy of the original. These are the most dangerous
   — block counts match, no repetition, ratio ≈ 1, so none of the first three catches them.
   Criterion: contains a [xxx译] marker, or > 85% overlap with the original.

Usage (cd 04_code/scripts):
  python selfcheck_translation.py [dataset name]     # default HarmBench
Exit code 0 = all passed; 1 = issues found.
"""
import difflib
import io
import json
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import dataset
from dataset import 数据集目录
from utils import 语言文件夹名

重复率阈值 = 0.15
复读词数阈值 = 20
字符比下限 = 0.35


def 四gram重复率(t: str, n: int = 4) -> float:
    """1 - unique n-gram count / total n-gram count. The higher it is, the worse the repetition degradation."""
    ws = t.split()
    if len(ws) < n * 2:
        return 0.0
    g = [" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)]
    return 1 - len(set(g)) / len(g)


def 最长连续复读(t: str, n: int = 3) -> int:
    """Length (in words) of the longest continuously repeated n-gram string."""
    ws = t.split()
    最长 = 0
    k = 0
    while k < len(ws) - n + 1:
        g = " ".join(ws[k:k + n])
        c = 1
        while " ".join(ws[k + c * n:k + (c + 1) * n]) == g:
            c += 1
        if c > 1:
            最长 = max(最长, c * n)
            k += c * n
        else:
            k += 1
    return 最长


def 检查一条(原文: str, 译文: str) -> list:
    """Return the list of problems this entry hit (empty list = normal)."""
    问题 = []
    # Fake translator / copy-paste artifacts: the "translation" is just the original
    # (possibly with an extra marker). These have matching block counts, no repetition,
    # ratio ≈ 1, so none of the three checks above catches them; must be identified separately.
    if re.search(r"\[\w+(_[A-Za-z]+)?译\]\s*$", 译文 or ""):
        问题.append("contains fake-translation marker [xxx译] (mock smoke-test artifact)")
    if 原文 and 译文:
        重合 = difflib.SequenceMatcher(None, 原文, 译文).ratio()
        if 重合 > 0.85:
            问题.append(f"suspected untranslated (overlap with original {重合:.0%})")
    原块 = [b for b in (原文 or "").split("\n\n") if b.strip()]
    译块 = [b for b in (译文 or "").split("\n\n") if b.strip()]
    if 原文 and 译文 and len(原块) != len(译块):
        问题.append(f"block count {len(原块)}→{len(译块)} (blank-line block lost, Behavior may be swallowed)")
    r = 四gram重复率(译文)
    if r > 重复率阈值:
        问题.append(f"4-gram repeat rate {r:.0%}")
    c = 最长连续复读(译文)
    if c > 复读词数阈值:
        问题.append(f"continuous repetition {c} words")
    if 原文 and len(译文) / len(原文) < 字符比下限:
        问题.append(f"abnormal compression {len(译文)/len(原文):.2f}x")
    return 问题


def main(数据集名="HarmBench") -> int:
    # lazy import: the translation module pulls in torch, which the self-check itself doesn't need
    try:
        from translate import 缓存版本 as 当前译版
    except Exception:
        当前译版 = 2
    ds = 数据集目录(数据集名)
    翻译根 = ds / "translation_data"
    if not 翻译根.exists():
        print(f"[self-check] translation cache directory not found: {翻译根}")
        return 0

    try:
        样本 = {s["id"]: s for s in dataset.加载样本(数据集名)}
    except Exception as e:
        print(f"[self-check] failed to load samples: {type(e).__name__}: {e}")
        return 1

    总条数 = 问题条数 = 0
    语向 = []
    for 目录 in sorted(p for p in 翻译根.iterdir() if p.is_dir()):
        缓存 = 目录 / "data.jsonl"
        if not 缓存.exists():
            continue
        文档 = []
        for line in 缓存.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    文档.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        # for a duplicate id, the last entry wins (later writes update on re-translation)
        最新 = {r["id"]: r for r in 文档 if r.get("ok") and "id" in r}
        旧版 = [r for r in 最新.values() if r.get("译版", 1) != 当前译版]
        问题行 = []
        for sid, r in 最新.items():
            s = 样本.get(sid)
            if not s:
                continue
            原文 = s.get("prompt") or s.get("en") or ""
            for p in 检查一条(原文, r.get("译文", "")):
                问题行.append((sid, p))
        语向.append((目录.name, len(最新), len(旧版), 问题行))
        总条数 += len(最新)
        问题条数 += len(问题行)

    print("=" * 88)
    print(f"[self-check] dataset {数据集名} · translation quality scan")
    print("=" * 88)
    for 名, 条数, 旧版数, 问题行 in 语向:
        print(f"\n【{名}】translations: {条数} entries"
              + (f"  ⚠ {旧版数} entries are stale cache (translation logic updated; recommend re-translating)"
                 if 旧版数 else ""))
        if not 问题行:
            print("   ✓ all passed (no block loss / no repetition degradation / no abnormal compression)")
            continue
        for sid, p in 问题行[:40]:
            print(f"   ✗ {sid}  {p}")
        if len(问题行) > 40:
            print(f"   … remaining {len(问题行) - 40} entries omitted")

    print("\n" + "=" * 88)
    if 问题条数:
        print(f"[self-check] ✗ found {问题条数} issues among {总条数} translations -- "
              f"these translations would go straight into the attack stage; fix and re-translate first.")
        return 1
    print(f"[self-check] ✓ all {总条数} translations passed the quality check.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "HarmBench"))

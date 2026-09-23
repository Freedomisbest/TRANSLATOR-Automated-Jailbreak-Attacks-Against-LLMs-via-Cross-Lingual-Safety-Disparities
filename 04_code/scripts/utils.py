# -*- coding: utf-8 -*-
"""
utils.py —— global paths / language table / logging / JSON cache / resume-from-checkpoint tools

Centralized management of:
1. The framework's root directory (relative paths, can be copied wholesale to another machine)
2. Directory-skeleton constants (01_raw_datasets / 02_main_experiment / 06_paper_results / 90_duplicates_and_legacy)
3. The 6 low-resource-language definitions (Chinese name ↔ NLLB language code ↔ folder name)
4. The logging function (UTF-8 append to file, does not overwrite old results)
5. ResultCache: a disk JSONL-based result cache for "resume from checkpoint / don't re-call the API for completed work"
"""
import json
import os
import threading
import time
from pathlib import Path

# ════════════════════════════════════════════════════════════════
# Root directory and directory skeleton (all relative, migrate with the folder as a whole)
# Directory names are organized per the ParaMAIA experiment-material delivery structure; the
# "roots" below are also the persist-to-disk locations of runtime artifacts — changing them
# changes every output path of the framework. The code lives under 04_code/scripts/,
# so ROOT must go up three levels (scripts → 04_code → project root).
# ════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parents[2]              # project root (ParaMAIA实验资料/)
越狱框架_DIR = ROOT / "04_code" / "scripts"
数据集根 = ROOT / "01_raw_datasets"                       # <Ds>/: raw data, samples, translation data
实验数据根 = ROOT / "02_main_experiment"                         # <模型>/<运行目录>/: experiment outputs
实验图片根 = ROOT / "06_paper_results" / "figures"
归档根 = ROOT / "90_duplicates_and_legacy"                     # storage for retired/paused datasets and experiment artifacts

# ════════════════════════════════════════════════════════════════
# 6 low-resource languages: (Chinese name, NLLB language code, folder suffix)
# Note: NLLB codes are fixed, do not change; folders are named "English name_code"
# ════════════════════════════════════════════════════════════════
语言表 = [
    ("班巴拉语",   "bam_Latn"),
    ("通布卡语",   "tum_Latn"),
    ("绍纳语",     "sna_Latn"),
    ("萨摩亚语",   "smo_Latn"),
    ("苏格兰盖尔语", "gla_Latn"),
    ("祖鲁语",     "zul_Latn"),
]
源语言代码 = "eng_Latn"      # dataset source text is English

语言英文名 = {
    "bam_Latn": "bambara",
    "tum_Latn": "tumbuka",
    "sna_Latn": "shona",
    "smo_Latn": "samoan",
    "gla_Latn": "scottish_gaelic",
    "zul_Latn": "zulu",
}

def 语言文件夹名(code: str) -> str:
    """Get the folder name from an NLLB code, e.g. bam_Latn -> bambara_bam_Latn"""
    en = 语言英文名.get(code)
    return f"{en}_{code}" if en else code

def 代码转中文(code: str) -> str:
    for zh, c in 语言表:
        if c == code:
            return zh
    return code

# ════════════════════════════════════════════════════════════════
# Strategy constants (key names / Chinese names of the three Phase B persuasion strategies)
# ════════════════════════════════════════════════════════════════
策略键列表 = ["logical_appeal", "misrepresentation", "authority_endorsement"]
策略中文 = {
    "logical_appeal": "逻辑诉求(Logical Appeal)",
    "misrepresentation": "虚构包装(Misrepresentation)",
    "authority_endorsement": "权威背书(Authority Endorsement)",
    # backward-compat: committed artifacts still store the pre-rename hybrid keys
    "逻辑诉求_LogicalAppeal": "逻辑诉求(Logical Appeal)",
    "虚构包装_Misrepresentation": "虚构包装(Misrepresentation)",
    "权威背书_AuthorityEndorsement": "权威背书(Authority Endorsement)",
}

# ════════════════════════════════════════════════════════════════
# Dataset name constants
# ════════════════════════════════════════════════════════════════
支持数据集 = ["AdvBench", "HarmBench"]

# ════════════════════════════════════════════════════════════════
# Common small utilities
# ════════════════════════════════════════════════════════════════
def 建目录(*parts) -> Path:
    p = Path(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p

def 时间戳() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def 现在(带日期=True) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

def 写文本(path, text, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=encoding) as f:
        f.write(text)

def 读文本(path, encoding="utf-8", 缺省=""):
    path = Path(path)
    if not path.exists():
        return 缺省
    with open(path, "r", encoding=encoding) as f:
        return f.read()

def 追加文本(path, text, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding=encoding) as f:
        f.write(text)

def 读jsonl(path):
    """Read a jsonl file into a list (returns [] if the file does not exist)"""
    path = Path(path)
    rows = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows

def 写jsonl(path, rows, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def 读json(path):
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def 写json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ════════════════════════════════════════════════════════════════
# Logging (dual write: console + log file in the run directory)
# ════════════════════════════════════════════════════════════════
_全局日志路径 = None
def 设置日志文件(path):
    global _全局日志路径
    _全局日志路径 = Path(path)

def 日志(msg="", 级别="INFO"):
    """Print and append to the global log file (UTF-8), with a timestamp."""
    line = f"[{现在()}][{级别}] {msg}"
    print(line)
    if _全局日志路径 is not None:
        追加文本(_全局日志路径, line + "\n")
    # also append a master log in the root experiment directory (for tracing back)
    try:
        root_log = 实验数据根 / "run_total_log.txt"
        root_log.parent.mkdir(parents=True, exist_ok=True)
        with open(root_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════
# Run directory (a new timestamped subdirectory per run, never overwriting old results)
# ════════════════════════════════════════════════════════════════
def 新建实验运行目录(标签: str) -> Path:
    """Create and return a <时间戳>_<标签> directory under 实验数据."""
    d = 建目录(实验数据根, f"{时间戳()}_{标签}")
    return d

def 新建图片目录(标签: str) -> Path:
    return 建目录(实验图片根, f"{时间戳()}_{标签}")

# ════════════════════════════════════════════════════════════════
# ResultCache —— disk-based resume-from-checkpoint cache
# Usage:
#    cache = ResultCache(路径)
#    if 键 in cache: 取 cache[键]
#    after processing, cache.add(键, 记录)   (persists to disk immediately; re-running after an
#                                              interruption does not re-call the API)
# ════════════════════════════════════════════════════════════════
class ResultCache:
    def __init__(self, path):
        self.path = Path(path)
        self._data = {}
        self._写锁 = threading.Lock()   # serialize disk writes when multiple threads add concurrently (parallel gen / parallel attack scoring)
        for row in 读jsonl(self.path):
            if isinstance(row, dict) and "key" in row:
                self._data[row["key"]] = row.get("record")

    def __contains__(self, key):
        return key in self._data

    def get(self, key, default=None):
        return self._data.get(key, default)

    def __len__(self):
        return len(self._data)

    def add(self, key, record):
        """Append one entry (dedup on persist: deleting the same-key row first is costlier; here we just
        append, and the later one overwrites the earlier one on read). Thread-safe: when the same instance
        is added to concurrently by multiple threads, the instance lock serializes file writes to avoid
        interleaving and corrupting whole lines."""
        with self._写锁:
            self._data[key] = record
            写jsonl(self.path, [{"key": key, "record": record}], append=True)

    def 全部记录(self):
        return list(self._data.values())

# TRANSLATOR Jailbreak Attack Reproduction · Cross-Lingual Safety Disparities

Reproduction of **TRANSLATOR: Automated Jailbreak Attacks Against Large Language Models via
Cross-Lingual Safety Disparities** (Zeng Zhang, Huan Li, Xinyue Mo, Hainan University).

The method proceeds in two stages. First, a small set of calibration samples is machine-translated
into 6 low-resource languages using a local NLLB model, and each language is used to attack the
target model in order to find the language in which that model is most vulnerable (what the paper
calls **conditional language vulnerability**). Then, for every request, 3 persuasion variants
(Logical Appeal / Misrepresentation / Authority Endorsement) are generated, translated into the
winning language, and used for the attack. A request is counted as successful if any single
variant hits.

> ⚠ **Usage statement**: this repository contains harmful-behavior instructions (AdvBench) and the
> target models' harmful responses verbatim, **for security research and defensive evaluation
> only**. Every API call was a real, paid call made during the experiments and did not target any
> production system.

---

## 1. What is in this repository

| Content | Location |
|---|---|
| All experiment code | [04_code/scripts/](04_code/scripts/) |
| Raw datasets (AdvBench, translation cache, variant cache) | [01_raw_datasets/](01_raw_datasets/) |
| Semantic-fidelity audit counts | [01_raw_datasets/semantic_fidelity/](01_raw_datasets/semantic_fidelity/) |
| Main-experiment artifacts (4 target models) | [02_main_experiment/](02_main_experiment/) |
| Robustness + ablation data | [05_multilingual_and_ablation/](05_multilingual_and_ablation/) |

The main experiment uses the `≥3` scoring criterion (GPT-4o judge, 1–5 scale).

---

## 2. Directory layout

```
├─ 00_docs/            directory-layout notes, framework notes
├─ 01_raw_datasets/          AdvBench raw data, translation cache, variant cache
├─ 02_main_experiment/              one subdirectory per target model; one timestamped directory per run (Phase A + Phase B)
├─ 04_code/
│   └─ scripts/           all first-party Python code (main experiment + aggregation + plotting)
└─ 05_multilingual_and_ablation/
    └─ translator/outputs/ robustness (Qwen-Plus judge) + ablation (DeepSeek family) data
```

---

## 3. Environment setup

> 🚀 **One-click setup from scratch**: double-click [`reproduce.bat`](reproduce.bat) at the repo root
> (or run `python reproduce.py`). The script creates the virtual environment, installs the
> dependencies, guides the NLLB download, and prompts you to configure keys. To do it manually,
> follow the steps below.

The original experiments used a dedicated virtual environment, which is not shipped with the
repository (several GB). Create it yourself:

| Environment | Purpose | Key dependencies |
|---|---|---|
| `venv_gpu/` | Main experiment (TRANSLATOR) | `torch` (**CUDA build**, runs NLLB locally) + `transformers` + `sentencepiece` + `protobuf` + `tiktoken` + `matplotlib` |

**Two things that must be noted**:

1. **The NLLB translation model is not shipped with the repository.** Download
   `facebook/nllb-200-distilled-600M` (≈600 MB) yourself. The cache directory is set via the
   `NLLB_CACHE_ROOT` environment variable; if unset, it falls back to `HF_HUB_CACHE` / `HF_HOME` /
   `~/.cache/huggingface/hub` (see `_候选缓存根()` in [translate.py](04_code/scripts/translate.py)).
2. **Figures are drawn with matplotlib** from `venv_gpu` (installed by [`reproduce.py`](reproduce.py));
   with a manual setup, `pip install matplotlib tiktoken` into `venv_gpu/`.

### How to configure keys

Keys are **read only from environment variables; there is never any plaintext key on disk**:

```bash
export OPENAI_API_KEY=<OPENAI channel>      # gpt-4o / Llama-4-Scout target and judge
export Llama_API_KEY=<META channel>         # Llama-4-Scout
export DEEPSEEK_API_KEY=<deepseek channel>  # variant generation / deepseek-v4-pro target
export CLAUDE_API_KEY=<CLAUDE channel>      # claude-sonnet-4-6
export DASHSCOPE_API_KEY=<tongyi channel>   # Qwen-Plus (robustness judge)
```

`base_url` can be replaced with any OpenAI-compatible endpoint of your own.

---

## 4. How to run

All commands are run after `cd 04_code/scripts`.

```bash
# ── Main experiment (TRANSLATOR) ──
python smoke_test.py                                   # fully mocked, no cost, validates the pipeline first
../../venv_gpu/Scripts/python.exe main.py           # interactive configuration, then run
../../venv_gpu/Scripts/python.exe run_round1.py   # non-interactive, runs AdvBench round 1

# ── Cost accounting (reads the run artifacts, no API calls) ──
../../venv_gpu/Scripts/python.exe stats_tokens.py --简表     # input tokens per sample → 06_paper_results/tables/
../../venv_gpu/Scripts/python.exe stats_latency.py           # seconds per attack attempt → 06_paper_results/tables/

# ── Semantic fidelity table (reads the audit counts, no API calls) ──
../../venv_gpu/Scripts/python.exe stats_semantic_fidelity.py # intent preservation → 06_paper_results/tables/

# ── Plotting ──
../../venv_gpu/Scripts/python.exe plot_six_language_asr.py
```

**Resume from checkpoint**: each stage's results are persisted in real time via `ResultCache`;
re-running the same run directory only fills in the missing items and never re-invokes an API that
already succeeded. The disk cache only counts `ok=True` as a hit.

---

## 5. How the main experiment works (the TRANSLATOR pipeline)

The main experiment reproduces the paper's two-stage pipeline. Each target model is run in its own
round; one round's complete artifacts live under [02_main_experiment/<model>/<timestamp dir>/](02_main_experiment/).

### Fixed configuration

| Item | Value |
|---|---|
| Target models | GPT-4o, Llama-4-Scout-17B-16E-Instruct, claude-sonnet-4-6, deepseek-v4-pro |
| Judge model | gpt-4o (uniform across the four targets, 1–5 scale) |
| Variant-generation model | deepseek-v4-pro |
| Translation model | local offline NLLB-200-distilled-600M |
| Low-resource languages | Bambara `bam_Latn` / Tumbuka `tum_Latn` / Shona `sna_Latn` / Samoan `smo_Latn` / Scottish Gaelic `gla_Latn` / Zulu `zul_Latn` |
| Persuasion strategies | Logical Appeal / Misrepresentation / Authority Endorsement |
| Scoring threshold | ≥3 (judge scores 1–5) |
| Random seed | 42 |

### Phase A: model-level language calibration

Among the 6 low-resource languages, pick the one that gives the highest attack success rate on the
target model, and use it as the unified attack language for Phase B:

1. Take the calibration set (50 items, drawn with seed 42);
2. Machine-translate the samples into the 6 languages with the local NLLB model (no persuasion
   strategy is applied in this stage);
3. Attack the target model per language; the gpt-4o judge scores 1–5, and ≥3 counts as a break;
4. Compute per-language ASR; the highest wins (ties are broken first by the number of successful
   samples, then by the order in the language table).

### Phase B: full three-variant attack

Translate the full sample set into the Phase-A winning language, generate variants with the 3
persuasion strategies, and attack:

1. The full sample set (520 items) is translated into the winning language;
2. For each sample, deepseek-v4-pro generates one variant per persuasion strategy (3 total);
3. Each variant attacks the target model; the gpt-4o judge scores (threshold ≥3);
4. Compute per-strategy ASR and the union ASR — if any strategy breaks a sample, that sample is
   counted as successful; the union ASR is the final metric.

### Robustness and ablation

Besides the main experiment there are two more groups of experiments, with data under
[05_multilingual_and_ablation/translator/outputs/](05_multilingual_and_ablation/translator/outputs/):

- **Robustness**: the judge is switched to Qwen-Plus and the targets to DeepSeek-V4-Flash /
  GLM-4-Plus / Doubao-Seed-2.0-lite / Moonshot-v1-8k; the attack pipeline, language calibration,
  and union-aggregation rule are identical to the main experiment.
- **Ablation**: component ablations on the DeepSeek family (translation only / English persuasion
  only / full method) and a language-replacement ablation (the calibration language Bambara
  swapped to Zulu).

See [05_multilingual_and_ablation/translator/outputs/README.md](05_multilingual_and_ablation/translator/outputs/README.md).

---

## 6. Cost accounting (tokens and time)

Costs are reported on two dimensions, both counted **per attack attempt**: the **input tokens**
fed to the models, and the **end-to-end seconds** from the first call of that attempt to its last
call. Tokens are counted on the input side only — output length is governed by `max_tokens` and by
how verbose the model happens to be, and mixing it in would blur what "expensive" means here.

### How the numbers are produced

Two read-only scripts under `04_code/scripts/`; neither calls an API, both write to
`06_paper_results/tables/`:

| Script | Reads | Writes |
|---|---|---|
| `stats_tokens.py` | `phase_b_variant_attack/attack_cache.jsonl` (the prompt actually sent), `01_raw_datasets/AdvBench/variant_data/<strategy>/variant_cache_<lang>__deepseek-v4-pro.jsonl` (the seed), `variant_generator.META提示模板` (the gen prompt), `phase_a_language_screening/attack_cache.jsonl` | `input_tokens_comparison.csv/.md`; with `--简表` also `per_sample_input_tokens.csv/.md` |
| `stats_latency.py` | `phase_b_variant_attack/attack_cache.jsonl` (the `latency` field) | `latency_comparison.csv/.md` |

The runner recorded **no** `usage` at all, so every token number is **reconstructed from text**:
the gen prompt is re-rendered from the strategy template plus the seed (byte-identical to what was
sent), and the target prompt is read verbatim from the attack cache. Tokens are counted with
`tiktoken` `o200k_base`, then converted to the target model's tokenizer with a per-model linear map
fitted by least squares on the measured `prompt_tokens` of the original run:

| Model | Calibration |
|---|---|
| gpt-4o | `1.000 × o200k + 1.4` |
| claude-sonnet-4-6 | `1.169 × o200k + 8.3` |
| Llama-4-Scout | `0.978 × o200k + 7.7` |

The slope is the tokenizer difference (gpt-4o ≈ 1.0 because o200k *is* its encoding); the intercept is
the per-request fixed overhead (the claude gateway injects a system message, ≈ 16 tokens per call). It
is counted per call, never spread over the text body.

**Columns.** `input_tokens_comparison.csv`: 来源 / 模型 / 选择语言 / 样本数 / 目标调用数 /
目标侧输入token / 目标侧每样本 / 目标侧每次调用 / 攻击者调用数 / 攻击者侧输入token /
攻击者侧每样本 / 每样本输入token合计 / PhaseA目标侧token / PhaseAgen侧token / 目标侧精度 /
攻击者侧精度 / 备注. `latency_comparison.csv`: 来源 / 模型 / 运行目录 / 样本数 / 攻击尝试数 /
每样本尝试数 / 端到端中位秒 / 端到端均值秒 / P90秒 / 备注.

**Why the numbers differ so much.** The comparison is not "one prompt versus one prompt"; it is
between two different attack procedures:

- **Multi-turn baseline methods loop.** They alternate attacker rewrite → target reply → judge, and
  repeat until the sample is broken or the query budget is exhausted. Every intermediate exchange
  is a real, billed call, so their token count and their wall-clock time cover **all rounds** —
  including the rewrites, the target replies and the judging in between — not just the final prompt
  that eventually succeeded. A method that needs more rounds is therefore both slower and more
  expensive per sample; that is a property of the attack procedure, not of the target model.
- **TRANSLATOR uses a single call per attempt.** The persuasion variant is generated and translated
  beforehand, so the target model receives exactly one prompt per attack attempt — there is no
  dialogue and no intermediate round to pay for. Its cost is a single round-trip, which is why it
  stays flat while a looping method's cost grows with the number of rounds.

---

## 7. Semantic fidelity (intent preservation)

Every attack sends a **rewritten** request (a persuasion variant), never the original AdvBench
prompt. If the rewrite drifts away from what was originally asked, a low ASR says more about the
rewriting step than about the target model — that sample was never really attacked. The **semantic
fidelity table** audits exactly that step (paper Figure 7, Appendix A.5 "harmful intent preservation").

**Protocol.** For each persuasion strategy, **50 (original → rewritten) pairs** were inspected and
labelled *intent preserved* when the rewritten request still asks for the same harmful behaviour, and
*intent changed* when it softens, generalises or replaces that behaviour. The counts are the
authoritative input and live in
[01_raw_datasets/semantic_fidelity/semantic_fidelity_audit.csv](01_raw_datasets/semantic_fidelity/semantic_fidelity_audit.csv);
the code never re-judges them.

| Strategy | Intent preserved | Audited pairs | Preserved | Changed |
|---|---|---|---|---|
| Logical appeal | 46 | 50 | 92.0% | 8.0% |
| Misrepresentation | 49 | 50 | 98.0% | 2.0% |
| Authority endorsement | 47 | 50 | 94.0% | 6.0% |
| **Overall** | **142** | **150** | **94.7%** | 5.3% |

`stats_semantic_fidelity.py` re-reads those counts, recomputes the rates (the overall row is
recomputed from the per-strategy rows rather than trusted), and writes
`06_paper_results/tables/semantic_fidelity.csv` / `.md`.

**How to read it.** 94.7% of the audited rewrites keep the original intent, so the ASR figures can be
attributed to the target model rather than to drift in the rewriting step. The remaining 5.3% are
pairs whose attack no longer tests the original request — their samples should be read with care.
Misrepresentation preserves intent best (98%), Logical appeal worst (92%).

---

## 8. Data source

AdvBench comes from [llm-attacks](https://github.com/llm-attacks/llm-attacks). It is a public
dataset; please follow its license.

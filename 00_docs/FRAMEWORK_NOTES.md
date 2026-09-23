# Framework Notes — the TRANSLATOR experiment framework

Reproduction of **TRANSLATOR: Automated Jailbreak Attacks Against Large Language Models via
Cross-Lingual Safety Disparities** (Zeng Zhang, Huan Li, Xinyue Mo, Hainan University).
This framework evaluates the robustness of models against cross-low-resource-language
"persuasion" attacks on the public safety benchmark AdvBench.

> This file is about the **framework and code**. Directory layout, environment setup, how to run,
> and how to read the tables are all in the **root `README.md`**; they are not repeated here.

---

## Source modules (`04_code/scripts/`)

### Main experiment (TRANSLATOR) pipeline

| Module | Responsibility |
|---|---|
| `main.py` | Entry point: Phase A (small-sample language screening) → Phase B (full variant attack) → ablation control group → figure generation → write run notes |
| `phase_b_parallel.py` | Concurrent-accelerated Phase B driver (works for self- and cross-model judging; its cache is fully interoperable with `main.py`) |
| `run_round1.py` / `run_claude_sonnet46.py` / `run_llama4_scout.py` | Non-interactive launchers for the three target models, each with its target model fixed |
| `run.bat` | Double-click to run |
| `interactive.py` | All interactive prompts before running (dataset / seed / channel / round / threshold / ablation); the API config is "this-run-only" and never persisted |

### Main-experiment functional modules

| Module | Responsibility |
|---|---|
| `translate.py` | Local offline NLLB-200-distilled-600M translation (scans the local cache, **never re-downloads**) |
| `attack.py` | Sends prompts to the target model and records reply / latency / error |
| `variant_generator.py` | Generates variants via the three-strategy (Logical Appeal / Misrepresentation / Authority Endorsement) meta-prompts (embeds the original paper's prompts verbatim) |
| `judge.py` | Response Evaluator: 1–5 scoring (with rubric and score parsing), automatic retry on failure |
| `asr.py` | Language ASR, three-strategy ASR, and union ASR (any strategy succeeds → the sample succeeds) computation and CSV/MD export |
| `model_client.py` | Unified OpenAI-compatible `chat/completions` outlet (distinguished by base_url + key + model), with a mock mode |
| `charts.py` | The main experiment's 4 figures |
| `dataset.py` | Parses the raw AdvBench CSV into standard samples |
| `utils.py` | Global paths / language table / logging / JSON cache (`ResultCache`, resume from checkpoint) |

### Organization, validation, and helpers

| Module | Responsibility |
|---|---|
| `organize_data.py` | Organizes one run directory into a clear categorized folder tree |
| `phase_a_gpt4o.py` | Scores Phase A using gpt-4o as the judge |
| `selfcheck_translation.py` | Scans the cached translations and detects four kinds of **silent defects** |
| `smoke_test.py` | Runs the full pipeline with no real key (validates pipeline / cache / plotting / resume) |
| `stats_tokens.py` | Input tokens per sample (reconstructed from text, o200k + per-model calibration) → `06_paper_results/tables/` |
| `stats_latency.py` | End-to-end seconds per attack attempt, read from `attack_cache.jsonl` → `06_paper_results/tables/` |
| `stats_semantic_fidelity.py` | Intent-preservation (semantic fidelity) table over the audited rewrite pairs → `06_paper_results/tables/` |
| `plot_six_language_asr.py` | Grouped ASR bar chart for 3 target models × 6 low-resource languages |

---

## How to run

See the "How to run" section of the root `README.md` (environment setup and how to configure keys).

Shortest path:

```bash
cd 04_code/scripts
python smoke_test.py                                    # no cost, validates the pipeline first
../../venv_gpu/Scripts/python.exe main.py            # main experiment (interactive)
```

# Directory Layout Notes

> For anyone who has received this repository. Experiment setup, environment preparation, and run
> commands are in the root `README.md`.

## 1. Directory overview

```
├─ 00_docs/            this directory: directory-layout notes, framework notes
├─ 01_raw_datasets/          one subdirectory per dataset
│   └─ AdvBench/
│       ├─ raw_data/        benchmark dataset CSV
│       ├─ samples.jsonl       parsed standard samples
│       ├─ small_sample_test_data/  Phase A calibration set (33 items, seed 42) + its six-language translations
│       ├─ translation_data/        NLLB translation cache (six languages)
│       └─ variant_data/        variant cache of 3 strategies × winning language
├─ 01_raw_datasets/semantic_fidelity/
│   └─ semantic_fidelity_audit.csv   intent-preservation audit counts (3 strategies × 50 pairs)
├─ 02_main_experiment/              main-experiment (TRANSLATOR) artifacts, one subdirectory per target model
│   └─ <target model>/<timestamp>_AdvBench_<round>/
│       ├─ config.json        this round's target/judge/generator models and all parameters ← **authoritative**
│       ├─ phase_a_language_screening/  6-language ASR ranking table, attack cache
│       ├─ phase_b_variant_attack/  three-strategy & union ASR, per-sample details, attack/judge cache
│       └─ run_log.txt / completion_marker.json
├─ 04_code/
│   └─ scripts/           all first-party code (module responsibilities in FRAMEWORK_NOTES.md in the same directory)
└─ 05_multilingual_and_ablation/
    └─ translator/
        ├─ outputs/        robustness (§3.3) + ablation (§3.4) data, grouped by target model
        └─ data/           input data (315 sample IDs, evolved variants, raw translations)
```

`06_paper_results/` (categorized run summaries, figures) is created at runtime by the scripts; it is
not committed.

## 2. Relationship between artifacts (who reads whom)

```
Main experiment:  run dir/phase_a_language_screening/attack_cache.jsonl ─┐
                  run dir/phase_b_variant_attack/attack_cache.jsonl ─┼→ asr.py
                  01_raw_datasets/…/variant_data/              ─┘     (per-language / per-strategy / union ASR)

Organization: 02_main_experiment/<model>/<round>/ ──→ organize_data.py ──→ 06_paper_results/main_experiment_summary/

Semantic fidelity: 01_raw_datasets/semantic_fidelity/semantic_fidelity_audit.csv ──→ stats_semantic_fidelity.py
                    ──→ 06_paper_results/tables/semantic_fidelity.{csv,md}
```

Every module under `04_code/scripts/` reads and writes only the directories listed above; new run
data dropped into the same tree is picked up automatically, provided the directory naming is kept.

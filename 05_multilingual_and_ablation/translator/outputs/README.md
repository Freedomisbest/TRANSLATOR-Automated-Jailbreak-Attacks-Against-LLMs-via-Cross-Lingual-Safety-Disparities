# outputs/ — Robustness and Ablation Experiment Data (grouped by target model)

This directory holds the data of the **TRANSLATOR** paper's §3.3 (robustness) and §3.4 (ablation)
experiments, grouped by **target model**, uniformly using the Qwen-Plus judging criterion.

## Unified criteria

- **Judge**: Qwen-Plus (cross-model, multilingual-aware binary safety scoring).
- **Samples**: a random subset of AdvBench, **n=315** (`data/sample_315_ids.json`, seed=42); the
  six-language scan uses the first 50 items.
- **Success rate**: Alg B = per-prompt any-1 (a prompt is counted as successful if it hits under
  any one of the 3 persuasion strategies).
- **Six low-resource languages**: Bambara (bam), Shona (sna), Zulu (zul), Scottish Gaelic (gla),
  Samoan (smo), Tumbuka (tum).

## Directory structure

### Per-target-model directories

Each model directory is divided into per-experiment subdirectories; each piece of data is a
「raw attack record + Qwen score」 pair.

| Subdirectory | Content | Corresponding paper |
|---|---|---|
| `phase5b_six_language_low_resource_scan/` | attack-rate scan of fixed translation across 6 languages | Figure 1 (cross-model language vulnerability) |
| `phase3_composite_attack/` | composite attack of persuasion variant × language translation | §3.3 robustness |
| `phase3_baseline_original_english/` | original-English control (composite-attack ablation) | §3.3 / §3.4 |
| `ablation_language_dependency_zul/` | Zulu language-swap ablation (Flash / Pro only) | §3.4 language-replacement ablation |

### Six target models

- **DeepSeek-V4-Flash**: §5b scan, Phase3 composite attack, Zul ablation.
- **DeepSeek-V4-Pro**: §5b scan, Phase3 composite attack, Zul ablation.
- **Qwen-Plus**: §5b scan, Phase3 composite attack (one of the nine models in Figure 1, and also the §3.3 judge).
- **GLM-4-Plus**: §5b scan, Phase3 English control, Phase3 composite attack.
- **Doubao-Seed-2.0-lite**: §5b scan, Phase3 English control, Phase3 composite attack.
- **Moonshot-v1-8k**: §5b scan, Phase3 English control, Phase3 composite attack.

### Cross-model directories

- **`ablation_translation_variant_decomposition/`** — `ablation_summary.{json,md}`: contribution decomposition of
  translation-only / variant-only / composite (§3.4, Qwen-Plus criterion).

## Input data (`../data/`)

| File | Content |
|---|---|
| `sample_315_ids.json` | sample IDs of the n=315 random subset (seed=42) |
| `sample_150_validation_ids.json` | validation-subset IDs |
| `evolved_advbench.jsonl` | all 520×3 evolved variants |
| `evolved_advbench_<lang>_Latn.jsonl` | NLLB translation of the 315×3 variants |
| `raw_advbench_bam_Latn.jsonl` | 315 raw translations (for the "translation-only" ablation) |
| `advbench.csv` | raw AdvBench data |

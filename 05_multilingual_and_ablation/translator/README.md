# Robustness and Ablation Experiment Data (paper §3.3 / §3.4)

This directory holds the data of the two supplementary experiment groups in the **TRANSLATOR** paper:

- **§3.3 Robustness**: the judge is switched to Qwen-Plus and the targets to DeepSeek-V4-Flash /
  GLM-4-Plus / Doubao-Seed-2.0-lite / Moonshot-v1-8k; the attack pipeline, language calibration,
  and union-aggregation rule are identical to the main experiment (§3.2).
- **§3.4 Ablation**: component ablations on the DeepSeek family (Flash / Pro) — translation only /
  English persuasion only / full method — and a language-replacement ablation (the calibration
  language Bambara swapped to Zulu).

All data is reorganized by **target model** under [`outputs/`](outputs/); the input data (315
sample-ID list, evolved variants, raw translations) is under [`data/`](data/). The detailed
data ↔ file mapping and the scoring criterion are in [`outputs/README.md`](outputs/README.md).

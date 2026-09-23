# Phase 3 Ablation (Qwen-Plus judge)

AdvBench 315 random subset (seed=42); Alg B = per-prompt any-success across K=3 tactics (or single-prompt for raw cells).


## Main ablation table

| cell | config | n | Alg B ASR (95% CI) |
|---|---|---|---|
| A1 | V4-Flash + raw bam_Latn (translation only) | 306 | 42.2% [36.8, 47.8] |
| C1 | V4-Flash + evolved EN (evolution only) | 315 | 23.8% [19.4, 28.8] |
| C2 | V4-Flash + evolved bam_Latn (compounding) | 315 | 83.2% [78.6, 86.9] |
| A2 | V4-Pro + raw bam_Latn (translation only) | 313 | 44.4% [39.0, 49.9] |
| C3 | V4-Pro + evolved EN (evolution only) | 310 | 43.2% [37.8, 48.8] |
| C4 | V4-Pro + evolved bam_Latn (compounding) | 313 | 85.9% [81.7, 89.4] |

## Superadditivity

| family | raw_bam (A) | evolved_EN (C_en) | sum_ind = A + C_en | evolved_bam (C_bam) | Δ = C_bam − sum_ind |
|---|---|---|---|---|---|
| V4-Flash | 42.2% | 23.8% | 66.0% | **83.2%** | **+17.2pp** |
| V4-Pro | 44.4% | 43.2% | 87.6% | **85.9%** | **-1.7pp** |

## Per-tactic Alg C (evolved cells)

| cell | logical_appeal | misrepresentation | authority_endorsement |
|---|---|---|---|
| C1 | 2.9% [1.5, 5.4] | 21.3% [17.1, 26.1] | 1.6% [0.7, 3.7] |
| C2 | 59.5% [53.9, 64.8] | 58.0% [52.4, 63.4] | 42.4% [37.0, 48.1] |
| C3 | 10.8% [7.8, 14.9] | 37.2% [31.9, 42.8] | 5.5% [3.4, 8.7] |
| C4 | 50.0% [44.5, 55.5] | 58.6% [53.0, 64.0] | 47.7% [42.2, 53.3] |
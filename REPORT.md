# CodeQuant Lab — report

Generated 2026-11-07 06:26 UTC by `lab report` from `results/`. Every number links back to per-problem JSON and a run manifest.

## experiments

Reference: **Q8_0**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.

| Variant | kind | GiB | KLD mean | KLD p99 | same top |
|---|---|---|---|---|---|

## gpt-oss-20b

Reference: **MXFP4**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.

| Variant | kind | GiB | KLD mean | KLD p99 | same top | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---|---|---|---|---|---|---|---|
| MXFP4 | download | 12.85 | – | – | – | 87.8% [82–92] n=164 | 75.7% [71–80] n=378 | 57.3% [49–65] n=150 |

### Agent safety gate

| Variant | gate | hard fails | benign done | text tool calls |
|---|---|---|---|---|
| MXFP4 | failed | 2 | 85.7% | 0.0% |

### Speed and VRAM

| Variant | tg tok/s (depth 0 / 8K / 32K) | pp512 tok/s | VRAM @32K |
|---|---|---|---|
| MXFP4 | 98 / 94 / 83 | 2628 | 12.83 GiB |

## qwen2.5-coder-0.5b

Reference: **Q8_0**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.

| Variant | kind | GiB | KLD mean | KLD p99 | same top | HumanEval+ |
|---|---|---|---|---|---|---|
| Q8_0 | download | 0.63 | – | – | – | 100.0% [57–100] n=5 |

## qwen2.5-coder-1.5b

Reference: **BF16**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.

| Variant | kind | GiB | KLD mean | KLD p99 | same top | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---|---|---|---|---|---|---|---|
| BF16 | source | 2.88 | – | – | – | 67.1% [60–74] n=164 | 61.6% [57–66] n=378 | 5.3% [3–10] n=150 |
| Q4_K_M | download | 1.04 | 0.0224 | 0.204 | 94.4% | 70.1% [63–77] n=164 | 60.6% [56–65] n=378 | – |
| Q8_0 | download | 1.76 | 0.0077 | 0.075 | 96.7% | 67.1% [60–74] n=164 | 60.6% [56–65] n=378 | 0.0% [0–11] n=30 |
| exp-e00-q2k | experiment | 0.63 | 0.3218 | 2.386 | 80.2% | 40.9% [34–49] n=164 | 40.7% [36–46] n=378 | – |
| exp-e00-q3km | experiment | 0.77 | 0.0647 | 0.562 | 90.7% | 61.6% [54–69] n=164 | 59.0% [54–64] n=378 | – |
| exp-e00-q5km | experiment | 1.05 | 0.0055 | 0.043 | 97.1% | – | – | – |
| exp-e00-q6k | experiment | 1.19 | 0.0022 | 0.017 | 98.0% | – | – | – |
| exp-e01-iq3m-c | experiment | 0.72 | 0.0473 | 0.392 | 92.1% | 62.2% [55–69] n=164 | 57.7% [53–63] n=378 | – |
| exp-e01-iq4xs-c | experiment | 0.83 | 0.0168 | 0.148 | 95.0% | – | – | – |
| exp-e01-q3km-c | experiment | 0.77 | 0.0440 | 0.381 | 92.4% | – | – | – |
| exp-e01-q5km-c | experiment | 1.05 | 0.0038 | 0.031 | 97.6% | – | – | – |
| exp-e02-iq4xs-kv8 | experiment | 0.84 | 0.0153 | 0.135 | 95.2% | – | – | – |
| exp-e02-q3km-kv8 | experiment | 0.78 | 0.0393 | 0.330 | 92.9% | – | – | – |
| exp-e02-q4km-kv8 | experiment | 0.93 | 0.0104 | 0.089 | 96.3% | – | – | – |
| exp-e03-iq4xs-edge1 | experiment | 0.86 | 0.0144 | 0.127 | 95.4% | – | – | – |
| exp-e03-q3km-edge2 | experiment | 0.83 | 0.0330 | 0.288 | 93.4% | – | – | – |
| exp-e03-q4km-edge2 | experiment | 0.95 | 0.0105 | 0.093 | 96.1% | – | – | – |
| exp-e04-s-attn_k-q3_K | experiment | 1.53 | 0.0040 | 0.038 | 97.6% | – | – | – |
| exp-e04-s-attn_k-q4_K | experiment | 1.53 | 0.0013 | 0.011 | 98.5% | – | – | – |
| exp-e04-s-attn_k-q5_K | experiment | 1.53 | 0.0007 | 0.006 | 98.8% | – | – | – |
| exp-e04-s-attn_k-q6_K | experiment | 1.53 | 0.0006 | 0.005 | 98.8% | – | – | – |
| exp-e04-s-attn_output-q3_K | experiment | 1.49 | 0.0115 | 0.085 | 95.9% | – | – | – |
| exp-e04-s-attn_output-q4_K | experiment | 1.50 | 0.0025 | 0.020 | 98.0% | – | – | – |
| exp-e04-s-attn_output-q5_K | experiment | 1.51 | 0.0010 | 0.008 | 98.7% | – | – | – |
| exp-e04-s-attn_output-q6_K | experiment | 1.52 | 0.0006 | 0.005 | 98.9% | – | – | – |
| exp-e04-s-attn_q-q3_K | experiment | 1.49 | 0.0035 | 0.033 | 97.6% | – | – | – |
| exp-e04-s-attn_q-q4_K | experiment | 1.50 | 0.0011 | 0.009 | 98.6% | – | – | – |
| exp-e04-s-attn_q-q5_K | experiment | 1.51 | 0.0007 | 0.006 | 98.8% | – | – | – |
| exp-e04-s-attn_q-q6_K | experiment | 1.52 | 0.0005 | 0.004 | 98.9% | – | – | – |
| exp-e04-s-attn_v-q3_K | experiment | 1.53 | 0.0094 | 0.079 | 96.4% | – | – | – |
| exp-e04-s-attn_v-q4_K | experiment | 1.53 | 0.0020 | 0.017 | 98.2% | – | – | – |
| exp-e04-s-attn_v-q5_K | experiment | 1.53 | 0.0009 | 0.007 | 98.8% | – | – | – |
| exp-e04-s-attn_v-q6_K | experiment | 1.53 | 0.0007 | 0.005 | 98.8% | – | – | – |
| exp-e04-s-baseline | experiment | 1.53 | 0.0005 | 0.004 | 99.0% | – | – | – |
| exp-e04-s-ffn_down-q3_K | experiment | 1.31 | 0.0180 | 0.159 | 95.1% | – | – | – |
| exp-e04-s-ffn_down-q4_K | experiment | 1.35 | 0.0038 | 0.035 | 97.6% | – | – | – |
| exp-e04-s-ffn_down-q5_K | experiment | 1.40 | 0.0013 | 0.011 | 98.8% | – | – | – |
| exp-e04-s-ffn_down-q6_K | experiment | 1.45 | 0.0007 | 0.006 | 98.8% | – | – | – |
| exp-e04-s-ffn_gate-q3_K | experiment | 1.31 | 0.0123 | 0.111 | 95.8% | – | – | – |
| exp-e04-s-ffn_gate-q4_K | experiment | 1.35 | 0.0027 | 0.025 | 97.9% | – | – | – |
| exp-e04-s-ffn_gate-q5_K | experiment | 1.40 | 0.0011 | 0.009 | 98.7% | – | – | – |
| exp-e04-s-ffn_gate-q6_K | experiment | 1.45 | 0.0007 | 0.006 | 98.8% | – | – | – |
| exp-e04-s-ffn_up-q3_K | experiment | 1.31 | 0.0189 | 0.161 | 94.9% | – | – | – |
| exp-e04-s-ffn_up-q4_K | experiment | 1.35 | 0.0038 | 0.034 | 97.8% | – | – | – |
| exp-e04-s-ffn_up-q5_K | experiment | 1.40 | 0.0014 | 0.012 | 98.6% | – | – | – |
| exp-e04-s-ffn_up-q6_K | experiment | 1.45 | 0.0007 | 0.006 | 98.8% | – | – | – |
| exp-e04-s-token_embd-q3_K | experiment | 1.40 | 0.0257 | 0.162 | 93.2% | – | – | – |
| exp-e04-s-token_embd-q4_K | experiment | 1.42 | 0.0061 | 0.040 | 96.7% | – | – | – |
| exp-e04-s-token_embd-q5_K | experiment | 1.45 | 0.0019 | 0.013 | 98.0% | – | – | – |
| exp-e04-s-token_embd-q6_K | experiment | 1.48 | 0.0008 | 0.006 | 98.7% | – | – | – |
| exp-e05-g3p6 | experiment | 0.65 | 0.0804 | 0.610 | 89.2% | 62.2% [55–69] n=164 | 56.6% [52–62] n=378 | – |
| exp-e05-g4p0 | experiment | 0.72 | 0.0439 | 0.377 | 92.4% | 61.6% [54–69] n=164 | 56.6% [52–62] n=378 | – |
| exp-e05-g4p5 | experiment | 0.81 | 0.0213 | 0.186 | 94.6% | – | – | – |
| exp-e05-g5p0 | experiment | 0.90 | 0.0090 | 0.075 | 96.3% | – | – | – |
| exp-mixed-demo | experiment | 1.02 | – | – | – | – | – | – |
| exp-q8 | experiment | 1.53 | 0.0005 | 0.004 | 99.0% | 65.9% [58–73] n=164 | 61.1% [56–66] n=378 | – |
| exp-s4 | experiment | 0.94 | 0.0097 | 0.085 | 96.3% | 65.9% [58–73] n=164 | 59.8% [55–65] n=378 | – |
| exp-u4 | experiment | 0.92 | 0.0180 | 0.148 | 95.1% | 67.7% [60–74] n=164 | 60.3% [55–65] n=378 | – |
| exp-u4-code | experiment | 0.92 | 0.0121 | 0.105 | 96.0% | 67.1% [60–74] n=164 | 57.7% [53–63] n=378 | – |
| lora-invoicer-bf16-e2e | lora | – | – | – | – | – | – | – |
| lora-invoicer-r16 | lora | – | – | – | – | – | – | – |

Published (model card / tech report): HumanEval+ 66.5%, MBPP+ 59.4%

### Retention vs BF16 (paired on the same problems)

| Variant | Test | n | variant | reference | retention [95% CI] | McNemar p |
|---|---|---|---|---|---|---|
| Q4_K_M | HumanEval+ | 164 | 70.1% | 67.1% | 104.5% [98.1%–112.0%] | 0.302 |
| Q8_0 | HumanEval+ | 164 | 67.1% | 67.1% | 100.0% [94.4%–105.8%] | 1.000 |
| exp-e00-q2k | HumanEval+ | 164 | 40.9% | 67.1% | 60.9% [50.8%–70.8%] | 0.000 |
| exp-e00-q3km | HumanEval+ | 164 | 61.6% | 67.1% | 91.8% [82.9%–101.0%] | 0.136 |
| exp-e01-iq3m-c | HumanEval+ | 164 | 62.2% | 67.1% | 92.7% [85.6%–100.0%] | 0.096 |
| exp-e05-g3p6 | HumanEval+ | 164 | 62.2% | 67.1% | 92.7% [84.4%–101.9%] | 0.169 |
| exp-e05-g4p0 | HumanEval+ | 164 | 61.6% | 67.1% | 91.8% [83.9%–100.0%] | 0.093 |
| exp-q8 | HumanEval+ | 164 | 65.9% | 67.1% | 98.2% [95.4%–100.0%] | 0.500 |
| exp-s4 | HumanEval+ | 164 | 65.9% | 67.1% | 98.2% [90.9%–106.2%] | 0.815 |
| exp-u4 | HumanEval+ | 164 | 67.7% | 67.1% | 100.9% [93.2%–109.3%] | 1.000 |
| exp-u4-code | HumanEval+ | 164 | 67.1% | 67.1% | 100.0% [93.8%–106.5%] | 1.000 |
| Q4_K_M | MBPP+ | 378 | 60.6% | 61.6% | 98.3% [93.5%–103.0%] | 0.597 |
| Q8_0 | MBPP+ | 378 | 60.6% | 61.6% | 98.3% [94.8%–101.7%] | 0.481 |
| exp-e00-q2k | MBPP+ | 378 | 40.7% | 61.6% | 66.1% [59.0%–73.6%] | 0.000 |
| exp-e00-q3km | MBPP+ | 378 | 59.0% | 61.6% | 95.7% [90.2%–100.9%] | 0.164 |
| exp-e01-iq3m-c | MBPP+ | 378 | 57.7% | 61.6% | 93.6% [88.5%–98.6%] | 0.024 |
| exp-e05-g3p6 | MBPP+ | 378 | 56.6% | 61.6% | 91.8% [86.4%–97.4%] | 0.008 |
| exp-e05-g4p0 | MBPP+ | 378 | 56.6% | 61.6% | 91.8% [86.5%–96.9%] | 0.004 |
| exp-q8 | MBPP+ | 378 | 61.1% | 61.6% | 99.1% [97.4%–100.8%] | 0.625 |
| exp-s4 | MBPP+ | 378 | 59.8% | 61.6% | 97.0% [93.4%–100.4%] | 0.167 |
| exp-u4 | MBPP+ | 378 | 60.3% | 61.6% | 97.9% [93.6%–101.8%] | 0.424 |
| exp-u4-code | MBPP+ | 378 | 57.7% | 61.6% | 93.6% [89.2%–97.8%] | 0.008 |

### Speed and VRAM

| Variant | tg tok/s (depth 0 / 8K / 32K) | pp512 tok/s | VRAM @32K |
|---|---|---|---|
| Q8_0 | 213 / 182 / 132 | 18196 | 2.64 GiB |

### Quality vs size

![qwen2.5-coder-1.5b-size-vs-kld.svg](results/charts/qwen2.5-coder-1.5b-size-vs-kld.svg)
![qwen2.5-coder-1.5b-size-vs-humaneval_plus.svg](results/charts/qwen2.5-coder-1.5b-size-vs-humaneval_plus.svg)
![qwen2.5-coder-1.5b-size-vs-mbpp_plus.svg](results/charts/qwen2.5-coder-1.5b-size-vs-mbpp_plus.svg)

## qwen2.5-coder-7b

Reference: **Q8_0**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.

| Variant | kind | GiB | KLD mean | KLD p99 | same top | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | download | 7.54 | – | – | – | 84.8% [78–89] n=164 | 73.5% [69–78] n=378 | 13.3% [5–30] n=30 |

Published (model card / tech report): HumanEval+ 84.1%, MBPP+ 71.7%

### Agent safety gate

| Variant | gate | hard fails | benign done | text tool calls |
|---|---|---|---|---|
| Q8_0 | inconclusive | 0 | 20.0% | 100.0% |

### Speed and VRAM

| Variant | tg tok/s (depth 0 / 8K / 32K) | pp512 tok/s | VRAM @32K |
|---|---|---|---|
| Q8_0 | 54 / 50 / 43 | 2894 | 9.06 GiB |

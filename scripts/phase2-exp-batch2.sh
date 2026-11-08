#!/usr/bin/env bash
# Experiment Bench end-to-end on Qwen2.5-Coder-1.5B (sequential GPU/heavy jobs; each takes the GPU lock; resumable).
set -u
cd "$(dirname "$0")/.."
M=qwen2.5-coder-1.5b
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
[ -f models/$M/$M-BF16.gguf ] || run convert $M
run kld-base $M BF16
[ -f models/$M/imatrix-bringup.gguf ] || run imatrix $M BF16
grep -q 'exp-u4:' configs/variants.yaml 2>/dev/null || run quantize $M u4 --source BF16 --recipe '{"base":"Q4_K_M"}'
grep -q 'exp-s4:' configs/variants.yaml 2>/dev/null || run quantize $M s4 --source BF16 --recipe \
  '{"base":"IQ4_XS","imatrix":"imatrix-bringup.gguf","token_embd":"q6_K","output":"q6_K","groups":{"attn_k":"q8_0","attn_v":"q8_0","ffn_down":"q5_K"},"layers":[{"first":2,"type":"q6_K"},{"last":2,"type":"q6_K"}]}'
for V in Q8_0 Q4_K_M exp-u4 exp-s4; do run kld $M $V --ref BF16 --force; done
for V in exp-u4 exp-s4; do run bench $M $V -s humaneval_plus; done
[ -d work/train/invoicer-r16/adapter ] || run train $M --run invoicer-r16 --dataset invoicer-api --base-variant Q8_0 \
  --params '{"r":16,"alpha":32,"epochs":3,"batch":4,"grad_accum":2,"lr":0.0002}'
run bench $M Q8_0 -s ft_heldout@invoicer-r16
run bench $M lora-invoicer-r16 -s ft_heldout@invoicer-r16
echo "=== batch done $(date -u +%FT%TZ)"

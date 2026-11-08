#!/usr/bin/env bash
# Batch 4: re-run HumanEval+ on self-converted variants with the sampler-default fix; add U4-code (imatrix only)
# so U4 / U4-code / S4-code separate imatrix vs selective allocation (plan §7.1). Waits for batch 3.
set -u
cd "$(dirname "$0")/.."
until grep -q '^=== batch done' logs/phase2-gpu-batch3.log 2>/dev/null; do sleep 30; done
M=qwen2.5-coder-1.5b
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
grep -q 'exp-u4-code:' configs/variants.yaml || run quantize $M u4-code --source BF16 --recipe '{"base":"Q4_K_M","imatrix":"imatrix-bringup.gguf"}'
run kld $M exp-u4-code --ref BF16 --force
for V in exp-u4 exp-u4-code exp-s4 exp-q8; do run bench $M $V -s humaneval_plus -s mbpp_plus; done
echo "=== batch done $(date -u +%FT%TZ)"

#!/usr/bin/env bash
# After campaign 1's first pass: add out-of-domain KLD everywhere (resumable), run the benchmark gate, rebuild report.
set -u
cd "$(dirname "$0")/.."
while pgrep -f 'bin/la[b] exp run e00-uniform-frontier' > /dev/null; do sleep 30; done
echo "=== $(date -u +%FT%TZ) second pass (out-of-domain KLD)"
uv run lab exp run e00-uniform-frontier e01-code-imatrix e02-protect-attention e03-edge-layers e04-sensitivity e05-greedy-allocation
echo "=== $(date -u +%FT%TZ) confirmation gate"
LAB_GPU_WAIT=1 uv run lab exp confirm qwen2.5-coder-1.5b --top 3
LAB_GPU_WAIT=1 uv run lab report
uv run lab exp leaderboard qwen2.5-coder-1.5b
echo "=== campaign done $(date -u +%FT%TZ)"

#!/usr/bin/env bash
# Phase 2 batch 3: own-Q8_0 check, LiveCodeBench + SWE-bench bring-up. Waits for batch 2 (GPU lock is per-command).
set -u
cd "$(dirname "$0")/.."
until grep -q '^=== batch done' logs/phase2-exp-batch2.log 2>/dev/null; do sleep 30; done
M=qwen2.5-coder-1.5b
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
grep -q 'exp-q8:' configs/variants.yaml || run quantize $M q8 --source BF16 --recipe '{"base":"Q8_0"}'
run kld $M exp-q8 --ref BF16 --force
run bench $M Q8_0 -s livecodebench --limit 30
run bench qwen2.5-coder-7b Q8_0 -s livecodebench --limit 30
run swe-fetch bringup3
run bench qwen2.5-coder-7b Q8_0 -s swebench_bringup3
echo "=== batch done $(date -u +%FT%TZ)"

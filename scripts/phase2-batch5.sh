#!/usr/bin/env bash
# Batch 5: REF (BF16) scores for retention, layer-9 reliability bring-up, Aider bring-up. Waits for batch 4.
set -u
cd "$(dirname "$0")/.."
until grep -q '^=== batch done' logs/phase2-exp-batch4.log 2>/dev/null; do sleep 30; done
M=qwen2.5-coder-1.5b
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run bench $M BF16 -s humaneval_plus -s mbpp_plus -s livecodebench --limit 999
run bench $M exp-q8 -s humaneval_plus --repeat 3 --limit 40
run bench qwen2.5-coder-7b Q8_0 -s aider_bringup6
run report
echo "=== batch done $(date -u +%FT%TZ)"

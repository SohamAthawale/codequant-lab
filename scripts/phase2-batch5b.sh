#!/usr/bin/env bash
# Batch 5 again: the first attempt failed instantly on the GPU lock (no LAB_GPU_WAIT). Now waits its turn.
set -u
cd "$(dirname "$0")/.."
export LAB_GPU_WAIT=1
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run bench qwen2.5-coder-1.5b BF16 -s humaneval_plus -s mbpp_plus -s livecodebench
run bench qwen2.5-coder-1.5b exp-q8 -s humaneval_plus --repeat 3 --limit 40
run bench qwen2.5-coder-7b Q8_0 -s aider_bringup6
run report
echo "=== batch done $(date -u +%FT%TZ)"

#!/usr/bin/env bash
# Phase 2 bring-up batch 1 (sequential GPU jobs; each takes the GPU lock). Resumable: re-run skips done work.
set -u
cd "$(dirname "$0")/.."
run() { echo "=== $(date -u +%FT%TZ) $*"; uv run lab "$@"; echo "=== exit $?"; }
run kld-base qwen2.5-coder-1.5b Q8_0
run kld qwen2.5-coder-1.5b Q4_K_M --ref Q8_0
run kld qwen2.5-coder-1.5b Q8_0 --ref Q8_0           # self-check: must be ~0 KLD, 100% same top
run bench qwen2.5-coder-1.5b Q4_K_M -s humaneval_plus -s mbpp_plus
run bench qwen2.5-coder-7b Q8_0 -s humaneval_plus -s mbpp_plus -s agent_safety -s code_needle
run perf qwen2.5-coder-7b Q8_0
echo "=== batch done $(date -u +%FT%TZ)"

#!/usr/bin/env bash
# Phase 5 gate, gpt-oss-20b finalists vs REF (MXFP4). User approved ("conitue") 2026-11-08.
set -u
cd "$(dirname "$0")/.."
export LAB_GPU_WAIT=1
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run bench gpt-oss-20b exp-e13-out8 -s humaneval_plus -s mbpp_plus
run bench gpt-oss-20b exp-e13-out5 -s humaneval_plus -s mbpp_plus
run bench gpt-oss-20b exp-e13-out8 -s code_needle -s code_needle_hard --limit 20
run bench gpt-oss-20b exp-e13-out8 -s agent_safety
run perf gpt-oss-20b exp-e13-out8 --ctxs 32768,65536
run report
echo "=== batch done $(date -u +%FT%TZ)"

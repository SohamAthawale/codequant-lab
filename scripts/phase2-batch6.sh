#!/usr/bin/env bash
# Batch 6: does the hard needle discriminate where code_needle ceilinged? Waits for batch 5.
set -u
cd "$(dirname "$0")/.."
until grep -q '^=== batch done' logs/phase2-batch5.log 2>/dev/null; do sleep 30; done
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run bench qwen2.5-coder-7b Q8_0 -s code_needle_hard --limit 20
run bench qwen2.5-coder-1.5b exp-q8 -s code_needle_hard --limit 20
run report
echo "=== batch done $(date -u +%FT%TZ)"

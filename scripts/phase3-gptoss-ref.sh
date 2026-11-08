#!/usr/bin/env bash
# Phase 3, gpt-oss-20b REF (MXFP4): rest of the reference set after HE+/MBPP+. User approved ("go") 2026-11-07.
set -u
cd "$(dirname "$0")/.."
export LAB_GPU_WAIT=1
while pgrep -f 'bin/la[b] bench gpt-oss-20b MXFP4 -s humaneval_plus' > /dev/null; do sleep 30; done
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run bench gpt-oss-20b MXFP4 -s livecodebench
run bench gpt-oss-20b MXFP4 -s code_needle -s code_needle_hard --limit 20
run bench gpt-oss-20b MXFP4 -s agent_safety
run perf gpt-oss-20b MXFP4 --ctxs 32768,65536,131072
run kld-base gpt-oss-20b MXFP4
run kld-base gpt-oss-20b MXFP4 --corpus data/heldout/ood-v0.txt --tag ood
run report
echo "=== batch done $(date -u +%FT%TZ)"

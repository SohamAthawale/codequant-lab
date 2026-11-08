#!/usr/bin/env bash
# Re-run after two harness fixes: needle reserve for reasoning models; perf records OOM contexts.
set -u
cd "$(dirname "$0")/.."
export LAB_GPU_WAIT=1
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
mkdir -p results/gpt-oss-20b/MXFP4/.bak-needle-reserve512
mv results/gpt-oss-20b/MXFP4/code_needle*.json* results/gpt-oss-20b/MXFP4/.bak-needle-reserve512/ 2>/dev/null
run bench gpt-oss-20b MXFP4 -s code_needle -s code_needle_hard --limit 20
run perf gpt-oss-20b MXFP4 --ctxs 32768,65536,131072 --force
run report
echo "=== batch done $(date -u +%FT%TZ)"

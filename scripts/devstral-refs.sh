#!/usr/bin/env bash
# After the BF16 download verifies: build the two Devstral references locally (CPU), queued on the GPU lock.
set -u
cd "$(dirname "$0")/.."
export LAB_GPU_WAIT=1
until grep -q FETCH_OK logs/fetch-devstral.log; do
  pgrep -f 'scripts/fetch-devstr[a]l.sh' > /dev/null || { echo "fetch ended without FETCH_OK"; exit 1; }; sleep 60; done
run() { echo "=== $(date -u +%FT%TZ) lab $*"; uv run lab "$@"; echo "=== exit $?"; }
run quantize devstral-small-2 ref-q8_0 --source BF16 --recipe '{"base": "Q8_0"}'
run quantize devstral-small-2 ref-q6_k --source BF16 --recipe '{"base": "Q6_K"}'
echo "=== refs done $(date -u +%FT%TZ)"

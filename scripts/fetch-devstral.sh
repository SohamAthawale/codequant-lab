#!/usr/bin/env bash
# Devstral Small 2 BF16 GGUF, pinned. User approved the download 2026-11-08.
set -eu
cd "$(dirname "$0")/.."
R=bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF
REV=027695770ae1de77c2f6fb19f8e1ba9d65fcd15d
F=mistralai_Devstral-Small-2-24B-Instruct-2512-bf16.gguf
SHA=1d871a868df57f0515106891f23dcff5daa8675b2a9bb746606f9df689964013
OUT=models/devstral-small-2/devstral-small-2-BF16.gguf
curl -L --fail --retry 20 --retry-delay 10 -C - -o "$OUT.part" "https://huggingface.co/$R/resolve/$REV/$F"
echo "$SHA  $OUT.part" | sha256sum -c - && mv "$OUT.part" "$OUT" && echo "$SHA" > "$OUT.sha256" && echo FETCH_OK

# CodeQuant Lab

Docker lab that quantizes ~20B-class open coding models *selectively* (mixed precision per tensor,
code-calibrated importance, optional expert pruning) to run in 16 GB VRAM with ≥ 32K context, and
proves the result against uniform quantization with a 10-layer, reproducible test system.

- Plan: the master plan (pasted into the first session). Progress, decisions and rulings: [`JOURNAL.md`](JOURNAL.md)
- Results: `results/<model>/<variant>/<suite>.json` + `manifest.json`; final write-up: `REPORT.md`

## Host
RTX 5060 Ti 16 GB (sm_120), driver ≥ 570, Docker + NVIDIA Container Toolkit. See JOURNAL Phase 0.

## Quick start (Phase 1 state)
```bash
cp .env.example .env            # set HOST_LAB_DIR to this repo's absolute path
docker compose build llm        # llama.cpp b12144, CUDA 12.8.1, sm_120a
docker compose --profile monitor up -d monitor     # GPU telemetry -> results/gpu.csv
docker compose up -d llm        # serves $MODEL_FILE on 127.0.0.1:8080 (OpenAI-compatible /v1)
```

## Rules that keep results honest
- **One GPU job at a time** (`llm` | `tools` | `prune`); 16 GB can't hold two.
- **Identical server flags for every variant**: `configs/server.yaml`. `--fit off` (no silent
  offload), `--cache-ram 0`, `GGML_CUDA_MMQ_PREC=q8` (no 4-bit activations on Blackwell).
- **Fetch, then run offline** (`HF_HUB_OFFLINE=1`); everything pinned by tag/commit/digest/SHA-256.

## ⚠️ Security
- The `bench` container mounts `/var/run/docker.sock`. **That is root on this host.** It's acceptable
  only because this is a dedicated desktop. Never expose the socket, the `bench` container, or this
  compose project over the network.
- All ports bind to `127.0.0.1`. Don't change that except for the Tailscale interface, and only
  with intent.
- Model-written code runs only in `sandbox-*` containers: `--network none --read-only --cap-drop ALL`,
  non-root, pids/memory/CPU limits, plus a hard timeout.

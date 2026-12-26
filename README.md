# CodeQuant Lab

**Which parts of a 20B coding model can you compress before it starts changing its answers?**

This lab compresses open coding models one group of layers at a time, then tests each version against the original on coding benchmarks. Everything runs on one 16 GB GPU (RTX 5060 Ti).

## Main result: gpt-oss-20b

The model's expert layers already ship in a 4-bit format (MXFP4), so I left them untouched and compressed the remaining layers to 8-bit, one group at a time.

| Compressed to 8-bit | Same top token as the original | KL divergence |
|---|---|---|
| Output head only | **99.6%** | 0.00005 |
| Attention only | 92.8% | 0.0566 |
| Token embeddings only | 91.0% | 0.0776 |

*Measured on held-out text outside the calibration data. Lower KL divergence means closer to the original.*

**So only the output head was safe to compress.** That saves 0.5 GiB of GPU memory. Benchmark scores stayed within the margin of error:

| Benchmark | Original | Compressed output head |
|---|---|---|
| HumanEval+ (164 problems) | 87.8% [82–92] | 88.4% [83–92] |
| MBPP+ (378 problems) | 75.7% [71–80] | 76.5% [72–80] |

*Brackets are 95% Wilson intervals.*

With the KV cache also stored in 8-bit, the compressed model fits a 128K context on the 16 GB card. The original with a 16-bit cache runs out of memory. I haven't yet tested the original with an 8-bit cache, or answer quality at 128K.

## What didn't work

- **Going below 4-bit on the experts:** their tensor width isn't supported by llama.cpp's smaller formats, so every fallback is larger than the original.
- **Beating standard compression on a 1.5B model:** my layer-by-layer method clearly beat Q2_K, a weak baseline. Against Q3_K_M, a stronger and larger one, it showed no significant gain.
- **Agent safety:** the original gpt-oss-20b failed two of the lab's safety checks, and failed the same two on a re-run.

## How the comparisons stay fair

- Every version runs with identical server settings.
- Versions are compared on the same problems, using paired McNemar tests.
- Models, datasets and tools are pinned by version or SHA-256.
- Code written by a model runs only in containers with no network access.

## Where to look

| Path | Contents |
|---|---|
| [`REPORT.md`](REPORT.md) | Generated results tables |
| [`JOURNAL.md`](JOURNAL.md) | Decisions, bugs and failed attempts, in order |
| `configs/experiments/` | The hypothesis and recipe for each experiment |
| `results/` | Per-problem results and run manifests |
| `harness/` | The test system |

## Run it

You need an NVIDIA GPU with 16 GB of memory, driver 570 or newer, Docker and the NVIDIA Container Toolkit.

```bash
cp .env.example .env            # set HOST_LAB_DIR to this repo's absolute path
docker compose build llm
docker compose up -d llm        # serves $MODEL_FILE on 127.0.0.1:8080
```

**Security:** the `bench` container mounts the Docker socket, which gives it root access to the host. Use a dedicated machine, and never expose that container, the socket or this compose project to a network.

## AI assistance

I used Claude Code to help build and run this lab. The journal records the decisions made along the way.

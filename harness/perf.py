"""Layer 8 — performance: llama-bench (pp/tg at several depths), measured VRAM per context, TTFT.

llama-bench runs in the server image with the same GGML_CUDA_MMQ_PREC as the protocol. VRAM is the
llama-server process's own usage from nvidia-smi (not total GPU memory, which includes the desktop).
"""
from __future__ import annotations

import json
import random
import subprocess
from typing import Callable, Sequence

from . import config, dockrun, gpu

SERVER_IMAGE = "codequant/llamacpp:server-b12144"


def llama_bench_args(model_file: str, *, p: Sequence[int], n: int, depths: Sequence[int], reps: int,
                     kv: str = "f16") -> list[str]:
    return ["-m", f"/models/{model_file}", "-ngl", "999", "-fa", "1",
            "-p", ",".join(map(str, p)), "-n", str(n), "-d", ",".join(map(str, depths)),
            "-ctk", kv, "-ctv", kv, "-r", str(reps), "-o", "json"]


def parse_llama_bench(stdout: str) -> list[dict]:
    start, end = stdout.find("["), stdout.rfind("]")
    rows = json.loads(stdout[start:end + 1])
    out = []
    for r in rows:
        test = f"pp{r['n_prompt']}" if r["n_prompt"] and not r["n_gen"] else f"tg{r['n_gen']}"
        out.append({"test": test, "depth": r.get("n_depth", 0), "tps": r["avg_ts"], "tps_std": r["stddev_ts"],
                    "type_k": r.get("type_k"), "type_v": r.get("type_v"), "build_commit": r.get("build_commit")})
    return out


def run_llama_bench(model_file: str, *, mmq_prec: str, p=(512, 4096), n=128, depths=(0, 8192, 32768),
                    reps=3, kv="f16", timeout_s=3600) -> list[dict]:
    name = dockrun.new_name("cq-bench")
    args = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "-e", f"GGML_CUDA_MMQ_PREC={mmq_prec}",
            "-v", f"{config.MODELS}:/models:ro", "--entrypoint", "/app/llama-bench", SERVER_IMAGE,
            *llama_bench_args(model_file, p=p, n=n, depths=depths, reps=reps, kv=kv)]
    r = dockrun.run_owned(args, name, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({r.returncode}): {r.stderr[-2000:]}")
    return parse_llama_bench(r.stdout)


def build_prompt(pool: Sequence[str], n_tokens: int, tokenize: Callable[[str], int], *, seed: int = 0
                 ) -> tuple[str, int]:
    """Concatenate pool items (seeded order) up to n_tokens as counted by the server's tokenizer."""
    # Token counts are not additive across concatenation (BPE merges at the seams), so over-collect by
    # a cheap estimate, then binary-search the cut on the joined text against the real tokenizer.
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    parts: list[str] = []
    chars = 0
    target_chars = None
    for i in order * 50:
        parts.append(pool[i])
        chars += len(pool[i])
        if target_chars is None and chars > 20_000:
            ratio = chars / max(1, tokenize("".join(parts)))  # chars per token on this pool
            target_chars = int(n_tokens * ratio * 1.3) + 1000
        if target_chars is not None and chars >= target_chars:
            break
    text = "".join(parts)
    if tokenize(text) <= n_tokens:
        return text, tokenize(text)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokenize(text[:mid]) <= n_tokens:
            lo = mid
        else:
            hi = mid - 1
    text = text[:lo]
    return text, tokenize(text)


def llama_server_vram_mib() -> int | None:
    procs = [p for p in gpu.query_compute_apps() if p["name"].endswith("llama-server")]
    return max((p["mib"] for p in procs), default=None)

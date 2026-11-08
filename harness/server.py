"""Serve ONE variant at a time with the ONE set of flags (configs/server.yaml), and prove it.

start() recreates the compose `llm` service for a GGUF, waits for /health, then checks the startup
log (needs -lv 4) and /props: every layer on the GPU (unless explicitly allowed for a reference),
flash attention on, the requested ctx / slots / KV types, the pinned llama.cpp commit.
Any mismatch raises; a benchmark never runs on a server that differs from the protocol.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import httpx

from . import config

_BUF = re.compile(r"(?:load_tensors|llama_kv_cache|sched_reserve|llama_context):\s+(\S+)\s+(model|KV|compute|output) buffer size =\s+([\d.]+) MiB")
_KV = re.compile(r"llama_kv_cache: size =\s+([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers.*K \((\w+)\):.*V \((\w+)\):")
_OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_INFO = re.compile(r"print_info: ([\w ]+?)\s+=\s+(.+)$")
_SLOTS = re.compile(r"n_slots = (\d+), n_ctx_slot = (\d+)")
_SPLITS = re.compile(r"graph: nodes = \d+, splits = (\d+)")

INT_FIELDS = {"n_layer", "n_head", "n_head_kv", "n_embd", "n_embd_head_k", "n_embd_head_v", "n_swa", "n_vocab",
              "n_ctx_train", "n_expert", "n_expert_used"}


class ServerMismatch(RuntimeError):
    pass


class ServerStartError(RuntimeError):
    pass


def parse_startup_log(text: str) -> dict:
    info: dict = {"buffers_mib": {}, "kv": [], "arch": {}, "system_info": {}}
    for line in text.splitlines():
        if m := _OFFLOAD.search(line):
            info["layers_offloaded"], info["layers_total"] = int(m[1]), int(m[2])
        elif m := _BUF.search(line):
            key = f"{m[1]} {m[2]}"
            info["buffers_mib"][key] = info["buffers_mib"].get(key, 0.0) + float(m[3])
        elif m := _KV.search(line):
            info["kv"].append({"size_mib": float(m[1]), "cells": int(m[2]), "layers": int(m[3]),
                               "k_type": m[4], "v_type": m[5]})
        elif m := _INFO.search(line):
            k, v = m[1].strip(), m[2].strip()
            if k not in info["arch"]:
                info["arch"][k] = int(v) if k in INT_FIELDS and v.lstrip("-").isdigit() else v
        elif "llama_context: flash_attn" in line:
            info["flash_attn"] = line.rsplit("=", 1)[1].strip()
        elif m := _SLOTS.search(line):
            if "n_slots" not in info:
                info["n_slots"], info["n_ctx_slot"] = int(m[1]), int(m[2])
        elif m := _SPLITS.search(line):
            info["graph_splits"] = int(m[1])
        elif "system_info:" in line:
            for part in line.split("system_info:", 1)[1].split("|"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    k = k.strip().split(":")[-1].strip()
                    info["system_info"][k] = v.strip().split()[0] if v.strip() else ""
    info["vram_mib_est"] = round(sum(v for k, v in info["buffers_mib"].items() if k.startswith("CUDA0")), 2)
    return info


def verify_startup(info: dict, *, ctx: int, parallel: int, kv_k: str, kv_v: str,
                   allow_cpu_offload: bool = False) -> None:
    problems = []
    off, tot = info.get("layers_offloaded"), info.get("layers_total")
    if off is None:
        problems.append("no offload line in log (is the server running with -lv 4?)")
    elif off != tot and not allow_cpu_offload:
        problems.append(f"CPU offload: only {off}/{tot} layers on GPU")
    if info.get("flash_attn") != "enabled":
        problems.append(f"flash attention is {info.get('flash_attn')!r}, expected 'enabled'")
    want_slot = ctx // parallel
    if info.get("n_ctx_slot") != want_slot or info.get("n_slots") != parallel:
        problems.append(f"ctx/slots mismatch: got n_slots={info.get('n_slots')} n_ctx_slot={info.get('n_ctx_slot')}, "
                        f"want {parallel} x {want_slot}")
    if not info.get("kv"):
        problems.append("no KV cache line in log")
    for kv in info.get("kv", []):
        if (kv["k_type"], kv["v_type"]) != (kv_k, kv_v):
            problems.append(f"KV types {kv['k_type']}/{kv['v_type']} != requested {kv_k}/{kv_v}")
    if problems:
        raise ServerMismatch("; ".join(problems))


# Server-side sampler defaults the protocol pins on the command line (compose.yaml). A GGUF's general.sampling.*
# metadata overrides any default NOT given on the CLI (common/common.cpp), so un-pinned defaults would differ by
# where a file came from (our converted files carry Qwen's repeat_penalty 1.1; Qwen's downloads carry none).
NEUTRAL_SAMPLING = {"repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0, "dry_multiplier": 0.0,
                    "mirostat": 0.0, "xtc_probability": 0.0, "top_k": 40.0, "top_p": 0.95, "min_p": 0.05}
_SAMP = re.compile(r"\b(repeat_last_n|repeat_penalty|frequency_penalty|presence_penalty|dry_multiplier|top_k|top_p|min_p|"
                   r"xtc_probability|typical_p|top_n_sigma|temp|mirostat)\s*=\s*(-?[\d.]+)")


def parse_sampler_params(log: str) -> dict:
    """Sampler params of the LAST request in a -lv 4 server log."""
    i = log.rfind("sampler params:")
    if i < 0:
        return {}
    block = log[i:i + 1200]
    return {k: float(v) for k, v in _SAMP.findall(block)}


def verify_neutral_sampling(p: dict) -> None:
    if not p:
        raise ServerMismatch("no sampler params in the server log (probe request missing?)")
    bad = [f"{k}={p.get(k)} (want {v})" for k, v in NEUTRAL_SAMPLING.items() if k not in p or abs(p[k] - v) > 1e-6]
    if bad:
        raise ServerMismatch("server sampler defaults are not the protocol's (GGUF general.sampling metadata?): "
                             + ", ".join(bad))


def _compose(*args: str, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "compose", *args], cwd=config.LAB_DIR, env=env, capture_output=True,
                          text=True, check=check)


def container_id() -> str | None:
    out = _compose("ps", "-q", "llm", check=False).stdout.strip()
    return out or None


def stop() -> None:
    _compose("stop", "llm", check=False)
    _compose("rm", "-f", "llm", check=False)


def start(model_file: str, *, alias: str = "model", ctx: int | None = None, parallel: int | None = None,
          kv_k: str | None = None, kv_v: str | None = None, ngl: str = "all", mmq_prec: str | None = None,
          extra_args: str = "", allow_cpu_offload: bool = False, health_timeout_s: int = 1200,
          log_dir: Path | None = None) -> dict:
    srv = config.load_yaml("server.yaml")
    flags, fenv = srv["flags"], srv.get("env", {})
    ctx = ctx or flags["ctx_size"]
    parallel = parallel or flags["parallel"]
    kv_k = kv_k or flags["cache_type_k"]
    kv_v = kv_v or flags["cache_type_v"]
    mmq_prec = mmq_prec or fenv.get("GGML_CUDA_MMQ_PREC", "q8")
    if ngl != "all" and not allow_cpu_offload:
        raise ValueError("partial -ngl requires allow_cpu_offload=True (references only)")
    if not (config.MODELS / model_file).exists():
        raise FileNotFoundError(config.MODELS / model_file)

    launch = {"MODEL_FILE": model_file, "MODEL_ALIAS": alias, "CTX": str(ctx), "PARALLEL": str(parallel),
              "KV_K": kv_k, "KV_V": kv_v, "NGL": ngl, "GGML_CUDA_MMQ_PREC": mmq_prec, "LLM_EXTRA_ARGS": extra_args}
    env = {**os.environ, **launch}
    t0 = time.time()
    _compose("up", "-d", "--force-recreate", "--no-deps", "llm", env=env)
    cid = container_id()
    deadline = time.monotonic() + health_timeout_s
    while True:
        st = json.loads(subprocess.run(["docker", "inspect", "-f", "{{json .State}}", cid], capture_output=True,
                                       text=True, check=True).stdout)
        if st.get("Health", {}).get("Status") == "healthy":
            break
        if not st.get("Running"):
            logs = subprocess.run(["docker", "logs", "--tail", "60", cid], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True).stdout  # llama.cpp logs to stderr
            raise ServerStartError(f"llm exited (code {st.get('ExitCode')}):\n{logs}")
        if time.monotonic() > deadline:
            raise ServerStartError(f"llm not healthy after {health_timeout_s}s")
        time.sleep(2)
    load_s = round(time.time() - t0, 1)

    logs = subprocess.run(["docker", "logs", cid], capture_output=True, text=True).stdout + \
        subprocess.run(["docker", "logs", cid], capture_output=True, text=True).stderr
    info = parse_startup_log(logs)
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"server-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.log").write_text(logs)
    verify_startup(info, ctx=ctx, parallel=parallel, kv_k=kv_k, kv_v=kv_v, allow_cpu_offload=allow_cpu_offload)

    # probe: one greedy token, then check the sampler defaults the server actually used
    httpx.post(config.base_url() + "/chat/completions", headers={"Authorization": f"Bearer {config.api_key()}"},
               json={"model": "model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                     "temperature": 0.0}, timeout=120)
    plog = subprocess.run(["docker", "logs", "--tail", "60", cid], capture_output=True, text=True)
    sampler = parse_sampler_params(plog.stdout + plog.stderr)
    verify_neutral_sampling(sampler)
    info["sampler_defaults"] = sampler
    props = httpx.get(config.base_url().removesuffix("/v1") + "/props",
                      headers={"Authorization": f"Bearer {config.api_key()}"}, timeout=30).json()
    commit = subprocess.run(["docker", "exec", cid, "cat", "/app/LLAMA_CPP_COMMIT"], capture_output=True,
                            text=True).stdout.strip()
    if not commit or commit[:7] not in props.get("build_info", ""):
        raise ServerMismatch(f"llama.cpp commit {commit!r} not in build_info {props.get('build_info')!r}")
    image = subprocess.run(["docker", "inspect", "-f", "{{.Image}}", cid], capture_output=True,
                           text=True).stdout.strip()
    return {"launch": launch, "load_s": load_s, "startup": info, "llama_cpp_commit": commit, "image": image,
            "props": {k: props.get(k) for k in ("build_info", "model_path", "total_slots", "chat_template_caps")}
            | {"n_ctx": props.get("default_generation_settings", {}).get("n_ctx")}}

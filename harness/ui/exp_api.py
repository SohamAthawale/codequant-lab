"""Experiment Bench endpoints: Quantize (inventory / estimate / exact dry-run), Runtime & sampling (playground),
Fine-tune (datasets, runs, live log, stop). Each takes validated input and returns JSON-able dicts."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import httpx

from .. import config, gguf_info, gpu, recipe as recipe_mod
from ..finetune import validate_dataset
from . import api, playground

SAFE = re.compile(r"^[A-Za-z0-9._-]{1,60}$")


def _safe(v, what):
    if not isinstance(v, str) or not SAFE.match(v) or ".." in v:
        raise ValueError(f"invalid {what}")
    return v


def all_variants(model: str) -> dict:
    m = (config.load_yaml("models.yaml").get("models") or {}).get(model) or {}
    out = {k: dict(v, kind=v.get("kind", "download")) for k, v in (m.get("variants") or {}).items()}
    out.update((config.load_yaml("variants.yaml").get(model) or {}))
    return {k: v for k, v in out.items() if (config.MODELS / v["file"]).exists()}


def models_info() -> list[dict]:
    models = config.load_yaml("models.yaml").get("models") or {}
    out = []
    for name, m in models.items():
        vs = all_variants(name)
        if not vs and not m.get("hf_source"):
            continue
        hf = m.get("hf_source")
        im = sorted(p.name for p in (config.MODELS / name).glob("imatrix-*.gguf")) if (config.MODELS / name).exists() else []
        out.append({"model": name, "variants": list(vs), "published": m.get("published") or {},
                    "kinds": {k: v.get("kind") for k, v in vs.items()},
                    "sizes": {k: (config.MODELS / v["file"]).stat().st_size for k, v in vs.items()},
                    "loras": {k: v.get("run") for k, v in vs.items() if v.get("lora")},
                    "has_hf": bool(hf and (config.LAB_DIR / "hf" / hf["dir"]).exists()),
                    "converted": "BF16" in vs, "imatrices": im,
                    "reference": m.get("reference") or ("Q8_0" if "Q8_0" in vs else "BF16")})
    return out


# ---------------------------------------------------------------- quantize --------------------------------------
@lru_cache(maxsize=16)
def _inv_cached(path: str, mtime: float) -> dict:
    return gguf_info.read_gguf(path)


def _inventory(model: str, variant: str) -> tuple[dict, dict]:
    vs = all_variants(_safe(model, "model"))
    if variant not in vs:
        raise ValueError("unknown variant")
    p = config.MODELS / vs[variant]["file"]
    return _inv_cached(str(p), p.stat().st_mtime), vs[variant]


def _compute_mib(model: str) -> float:
    """CUDA0 compute buffer from the most recent verified server start of any variant of this model."""
    best = None
    for man in sorted((config.RESULTS / model).glob("*/manifest.json"), key=lambda p: p.stat().st_mtime):
        for run in json.loads(man.read_text()).get("runs", []):
            b = ((run.get("server") or {}).get("startup") or {}).get("buffers_mib") or {}
            if "CUDA0 compute" in b:
                best = b["CUDA0 compute"]
    return float(best) if best else 500.0


def inventory(model: str, variant: str) -> dict:
    inv, v = _inventory(model, variant)
    groups: dict[str, dict] = {}
    for t in inv["tensors"]:
        if not t["quantizable"]:
            continue
        g = groups.setdefault(t["group"], {"group": t["group"], "tensors": 0, "params": 0, "per_layer": t["layer"] is not None})
        g["tensors"] += 1
        g["params"] += t["n"]
    src_types = sorted({t["type"] for t in inv["tensors"] if t["quantizable"]})
    return {"arch": inv["arch"], "groups": sorted(groups.values(), key=lambda g: (not g["per_layer"], g["group"])),
            "source_types": src_types, "requantize": any(x not in ("f16", "bf16", "f32") for x in src_types),
            "compute_mib": _compute_mib(model), "ftypes": list(recipe_mod.FTYPES), "rule_types": recipe_mod.RULE_TYPES,
            "bits": {t: round(gguf_info.bits_per_weight(t), 3) for t in recipe_mod.RULE_TYPES + ["f32"]}}


def estimate(body: dict) -> dict:
    inv, v = _inventory(body.get("model"), body.get("source"))
    rec = body.get("recipe") or {}
    comp = recipe_mod.compile_recipe(rec, inv)
    ctx = int(body.get("ctx") or 32768)
    kv = body.get("kv") or "f16"
    if kv not in recipe_mod.KV_BYTES or not 512 <= ctx <= 262144:
        raise ValueError("bad ctx/kv")
    e = recipe_mod.estimate_vram(comp["plan"], inv["arch"], ctx=ctx, kv=kv, compute_mib=_compute_mib(body["model"]))
    return {"estimate": e, "needs_imatrix": comp["needs_imatrix"], "budget_mib": float(body.get("budget_mib") or 15360),
            "cells": [{"n": p["name"], "g": p["group"], "l": p["layer"], "t": p["type"], "s": p["source"],
                       "mib": round(p["bytes"] / 2**20, 3)} for p in comp["plan"] if p["source"] != "kept"]}


def dryrun(body: dict) -> dict:
    from .. import lab
    rec = body.get("recipe") or {}
    cmd, info = lab._quantize_cmd(_safe(body.get("model"), "model"), _safe(body.get("source"), "source"), rec, None)
    r = lab._tools_cpu(cmd, timeout_s=600)
    d = recipe_mod.parse_dry_run(r.stdout + r.stderr)
    if r.returncode != 0 or d["quant_mib"] is None:
        tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
        raise ValueError("dry run failed: " + " | ".join(tail))
    return d | {"requantize": info["requantize"]}


# ---------------------------------------------------------------- runtime ---------------------------------------
def play(body: dict, llm_state: dict) -> tuple[int, dict]:
    try:
        # Hold the same lock as benchmarks for the entire request. A probe alone permits a
        # benchmark to start after the check and mix its measurements with this generation.
        with gpu.gpu_lock(config.GPU_LOCK, "runtime prompt"):
            return _play_locked(body, llm_state)
    except gpu.GpuBusy as e:
        return 409, {"error": f"{e}. Prompts are paused; try again when it finishes."}


def _play_locked(body: dict, llm_state: dict) -> tuple[int, dict]:
    if not llm_state.get("running") or llm_state.get("health") != "healthy":
        return 409, {"error": "No model is loaded. Pick one under Load a model and press Load."}
    v = playground.validate_play(body)
    try:
        r = httpx.post(config.base_url() + "/chat/completions", json=playground.build_request(v), timeout=600,
                       headers={"Authorization": f"Bearer {config.api_key()}"})
    except httpx.HTTPError as e:
        return 502, {"error": f"model server unreachable: {e}"}
    if r.status_code != 200:
        return 502, {"error": f"model server returned HTTP {r.status_code}: {r.text[:300]}"}
    from ..perf import llama_server_vram_mib
    return 200, playground.parse_response(r.json()) | {"vram_mib": llama_server_vram_mib(),
                                                       "model_file": llm_state.get("model_file"),
                                                       "ctx": llm_state.get("ctx"), "kv": llm_state.get("kv")}


# ---------------------------------------------------------------- fine-tune -------------------------------------
FT_DIR = config.DATA / "finetune"
RUNS = config.LAB_DIR / "work" / "train"


def datasets() -> list[dict]:
    out = []
    for p in sorted(FT_DIR.glob("*.jsonl")):
        try:
            st = validate_dataset(p.read_text())
        except ValueError as e:
            st = {"error": str(e)}
        out.append({"name": p.stem, **st})
    return out


def save_dataset(body: dict) -> dict:
    name = _safe(body.get("name"), "dataset name")
    text = body.get("content")
    if not isinstance(text, str):
        raise ValueError("content must be the JSONL text")
    st = validate_dataset(text)
    path = FT_DIR / f"{name}.jsonl"
    if path.exists() and not body.get("replace"):
        raise ValueError(f"a dataset named {name!r} exists; choose another name")
    FT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return {"name": name, **st}


def dataset_preview(name: str) -> dict:
    p = FT_DIR / f"{_safe(name, 'dataset')}.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()[:400] if line.strip()]
    return {"name": name, "examples": rows[:3], "stats": validate_dataset(p.read_text())}


def _read_log(run: str) -> list[dict]:
    p = RUNS / _safe(run, "run") / "log.jsonl"
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ft_runs() -> list[dict]:
    out = []
    if not RUNS.exists():
        return out
    for d in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not SAFE.match(d.name):
            continue
        log = _read_log(d.name)
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        kinds = [x.get("kind") for x in log]
        status = ("done" if "done" in kinds else "error" if "error" in kinds else "stopped" if "stopped" in kinds
                  else "running" if log else "starting")
        out.append({"run": d.name, "status": status, "model": cfg.get("model"), "dataset": cfg.get("dataset_name"),
                    "base_variant": cfg.get("base_variant"), "params": cfg.get("params"),
                    "has_gguf": (config.MODELS / (cfg.get("model") or "-") / f"lora-{d.name}.gguf").exists()})
    return out


def ft_log(run: str) -> dict:
    return {"run": run, "entries": _read_log(run)}


def ft_stop(run: str) -> dict:
    d = RUNS / _safe(run, "run")
    if not d.exists():
        raise ValueError("unknown run")
    (d / "STOP").write_text("stop requested from the Experiment Bench\n")
    return {"ok": True}


# ---------------------------------------------------------------- experiments ------------------------------------
def experiments(model: str | None) -> dict:
    from .. import experiments as ex
    out, models = [], set()
    for spec in ex.all_specs():
        models.add(spec["model"])
        if model and spec["model"] != model:
            continue
        p = ex.OUT / f"{spec['id']}.json"
        r = json.loads(p.read_text()) if p.exists() else {"id": spec["id"], "title": spec["title"], "model": spec["model"],
                                                           "hypothesis": spec["hypothesis"], "status": "not run",
                                                           "frontier": bool(spec.get("frontier")), "variants": {}}
        r["conclusion"] = spec.get("conclusion") or r.get("conclusion")
        log = ex.OUT / f"{spec['id']}.log"
        r["log_tail"] = api.tail(log, 6) if log.exists() else ""
        out.append(r)
    model = model or (sorted(models)[0] if models else None)
    cf = ex.OUT / f"confirm-{model}.json"
    return {"model": model, "models": sorted(models), "experiments": out,
            "leaderboard": ex.leaderboard(model) if model else [],
            "frontier": sorted(ex.frontier_points(model)) if model else [],
            "frontier_ood": sorted(ex.frontier_points(model, "kld_ood_mean")) if model else [],
            "confirm": json.loads(cf.read_text()) if cf.exists() else None, "generalizes_below": ex.GENERALIZES}

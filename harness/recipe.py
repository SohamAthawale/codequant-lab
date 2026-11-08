"""Selective-quantization recipes (plan §7.3) for the Experiment Bench.

A recipe = a llama-quantize base mix + per-group and per-layer-range type rules. Every tensor's type is resolved
HERE (highest precision of all matching rules wins) and emitted as one exact, anchored pattern per tensor in a
--tensor-type-file. Reason: llama-quantize applies the FIRST matching --tensor-type regex, so overlapping rules
would silently depend on order. Tensors no rule touches are left to llama-quantize's own base-mix logic; the
estimate shows them at the base's main type and `--dry-run` reports the exact result.
"""
from __future__ import annotations

import re

from .gguf_info import BY_NAME, bits_per_weight, tensor_bytes

# llama-quantize base ftypes -> main tensor type used for unruled tensors in the estimate
FTYPES = {
    "Q8_0": "q8_0", "Q6_K": "q6_K", "Q5_K_M": "q5_K", "Q5_K_S": "q5_K", "Q4_K_M": "q4_K", "Q4_K_S": "q4_K",
    "IQ4_XS": "iq4_xs", "IQ4_NL": "iq4_nl", "Q3_K_L": "q3_K", "Q3_K_M": "q3_K", "Q3_K_S": "q3_K", "IQ3_M": "iq3_s",
    "IQ3_S": "iq3_s", "IQ3_XXS": "iq3_xxs", "Q2_K": "q2_K", "IQ2_M": "iq2_s", "IQ2_XS": "iq2_xs", "MXFP4_MOE": "mxfp4",
}
RULE_TYPES = ["f16", "bf16", "q8_0", "q6_K", "q5_K", "q4_K", "iq4_xs", "iq4_nl", "q3_K", "iq3_s", "iq3_xxs", "q2_K",
              "iq2_s", "iq2_xs", "mxfp4",
              # 32-element-block types: the only ones that fit rows not divisible by 256 (gpt-oss: 2880 wide)
              "q5_1", "q5_0", "q4_1", "q4_0"]
NEEDS_IMATRIX = {"iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m", "iq3_xxs"}
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
MIB = 2**20


def _check_type(t: str) -> str:
    if t not in RULE_TYPES:
        raise ValueError(f"unsupported tensor type {t!r}")
    return t


def resolve(recipe: dict, inv: dict) -> list[dict]:
    base = recipe.get("base")
    if base not in FTYPES:
        raise ValueError(f"unknown base type {base!r}")
    main = FTYPES[base]
    groups = {g: _check_type(t) for g, t in (recipe.get("groups") or {}).items() if t}
    n_layer = inv["arch"]["n_layer"]
    layer_rules = []
    for r in recipe.get("layers") or []:
        t = _check_type(r["type"])
        if "first" in r:
            rng = range(0, int(r["first"]))
        elif "last" in r:
            rng = range(n_layer - int(r["last"]), n_layer)
        else:
            rng = range(int(r["from"]), int(r["to"]) + 1)
        gs = set(r.get("groups") or [])
        layer_rules.append((set(rng), gs, t))
    special = {"token_embd": recipe.get("token_embd"), "output": recipe.get("output")}
    plan = []
    for t in inv["tensors"]:
        row = {"name": t["name"], "group": t["group"], "layer": t["layer"], "n": t["n"], "from": t["type"]}
        if not t["quantizable"]:
            row.update(type=t["type"], source="kept")
        elif t["group"] in special:
            s = special[t["group"]]
            row.update(type=_check_type(s) if s else main, source="rule" if s else "base")
        else:
            cands = []
            if t["group"] in groups:
                cands.append(groups[t["group"]])
            for layers, gs, typ in layer_rules:
                if t["layer"] in layers and (not gs or t["group"] in gs):
                    cands.append(typ)
            if cands:
                row.update(type=max(cands, key=bits_per_weight), source="rule")
            else:
                row.update(type=main, source="base")
        row["bytes"] = tensor_bytes(row["type"], t["n"]) if row["type"] in BY_NAME else 0
        plan.append(row)
    return plan


def compile_recipe(recipe: dict, inv: dict) -> dict:
    plan = resolve(recipe, inv)
    args = []
    if recipe.get("token_embd"):
        args += ["--token-embedding-type", _check_type(recipe["token_embd"])]
    if recipe.get("output"):
        args += ["--output-tensor-type", _check_type(recipe["output"])]
    im = recipe.get("imatrix")
    if im:
        if not re.match(r"^[A-Za-z0-9._-]+\.gguf$", im):
            raise ValueError("bad imatrix file name")
        args += ["--imatrix", im]
    lines = [f"^{re.escape(p['name'])}$={p['type']}" for p in plan
             if p["source"] == "rule" and p["group"] not in ("token_embd", "output")]
    needs_im = sorted({p["type"] for p in plan if p["type"] in NEEDS_IMATRIX})
    return {"ftype": recipe["base"], "args": args, "tensor_type_file": "\n".join(lines) + ("\n" if lines else ""),
            "plan": plan, "needs_imatrix": needs_im if not im else []}


def estimate_vram(plan: list[dict], arch: dict, *, ctx: int, kv: str = "f16", compute_mib: float = 500.0,
                  overhead_mib: float = 150.0) -> dict:
    file_b = sum(p["bytes"] for p in plan)
    embd_b = sum(p["bytes"] for p in plan if p["group"] == "token_embd")  # llama.cpp keeps it in host RAM
    n_full = arch["n_layer"] - arch.get("swa_layers", 0)
    per_tok = 2 * arch["n_head_kv"] * arch["head_dim"] * KV_BYTES[kv]
    kv_b = per_tok * (n_full * ctx + arch.get("swa_layers", 0) * min(ctx, arch.get("swa_window") or ctx))
    n_w = sum(p["n"] for p in plan if p["layer"] is not None or p["group"] in ("token_embd", "output"))
    w_gpu = (file_b - embd_b) / MIB
    return {"file_mib": file_b / MIB, "weights_gpu_mib": w_gpu, "kv_mib": kv_b / MIB, "compute_mib": compute_mib,
            "overhead_mib": overhead_mib, "total_mib": w_gpu + kv_b / MIB + compute_mib + overhead_mib,
            "bpw": file_b * 8 / max(1, n_w)}


_DRY = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[[^\]]*\],\s+type\s+=\s+(\S+),\s+size\s+=\s+([\d.]+)\s+MiB"
                  r"(?:\s+->\s+([\d.]+)\s+MiB\s+\((\S+)\))?")


def parse_dry_run(text: str) -> dict:
    tensors = []
    for line in text.splitlines():
        m = _DRY.match(line.strip())
        if m:
            name, frm, size, new_size, new_type = m.groups()
            tensors.append({"name": name, "from": frm, "type": new_type or frm,
                            "mib": float(new_size if new_size else size)})
    q = re.search(r"quant size\s+=\s+([\d.]+) MiB \(([\d.]+) BPW\)", text)
    o = re.search(r"model size\s+=\s+([\d.]+) MiB \(([\d.]+) BPW\)", text)
    return {"tensors": tensors, "quant_mib": float(q.group(1)) if q else None, "bpw": float(q.group(2)) if q else None,
            "source_mib": float(o.group(1)) if o else None}

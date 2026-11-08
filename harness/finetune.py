"""Fine-tune tab (host side): dataset + parameter validation. Training itself runs in codequant/train
(harness/train/train_lora.py) under the GPU lock; adapters are converted to GGUF and served with --lora."""
from __future__ import annotations

import hashlib
import json

ROLES = {"system", "user", "assistant"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_LINES = 20_000
MAX_BYTES = 50 * 2**20
BOUNDS = {"r": (1, 256, int), "alpha": (1, 512, int), "dropout": (0.0, 0.5, float), "lr": (1e-6, 1e-2, float),
          "epochs": (1, 20, int), "batch": (1, 64, int), "grad_accum": (1, 64, int), "max_len": (128, 8192, int),
          "eval_frac": (0.0, 0.5, float), "seed": (0, 2**31 - 1, int), "warmup_frac": (0.0, 0.5, float)}
DEFAULTS = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 2e-4, "epochs": 3, "batch": 4, "grad_accum": 4,
            "max_len": 1024, "eval_frac": 0.1, "seed": 0, "warmup_frac": 0.05, "quant": "none",
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def validate_dataset(text: str) -> dict:
    if len(text.encode()) > MAX_BYTES:
        raise ValueError("dataset larger than 50 MB")
    rows = []
    for k, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            ex = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"line {k}: not valid JSON") from None
        msgs = ex.get("messages") if isinstance(ex, dict) else None
        if not isinstance(msgs, list) or not msgs:
            raise ValueError(f"line {k}: needs a non-empty \"messages\" list")
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                raise ValueError(f"line {k}: each message needs role system/user/assistant and text content")
        if not any(m["role"] == "assistant" for m in msgs):
            raise ValueError(f"line {k}: no assistant reply to learn from")
        rows.append(ex)
    if not rows:
        raise ValueError("dataset is empty")
    if len(rows) > MAX_LINES:
        raise ValueError(f"more than {MAX_LINES} examples")
    chars = sum(len(m["content"]) for ex in rows for m in ex["messages"])
    n_check = sum(1 for ex in rows if ex.get("check"))
    explicit_heldout = sum(ex.get("split") == "heldout" for ex in rows)
    n_heldout = explicit_heldout or (round(len(rows) * DEFAULTS["eval_frac"]) if len(rows) >= 10 else 0)
    if n_heldout == len(rows):
        raise ValueError("dataset has no training examples")
    return {"n": len(rows), "chars": chars, "avg_chars": round(chars / len(rows)), "n_with_check": n_check,
            "n_heldout": n_heldout,
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


def validate_params(p: dict) -> dict:
    out = dict(DEFAULTS)
    for k, v in (p or {}).items():
        if k in BOUNDS:
            lo, hi, typ = BOUNDS[k]
            try:
                val = typ(v)
            except (TypeError, ValueError):
                raise ValueError(f"{k} must be a number") from None
            if not lo <= val <= hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            out[k] = val
        elif k == "quant":
            if v not in ("none", "4bit"):
                raise ValueError("quant must be none or 4bit")
            out[k] = v
        elif k == "targets":
            if not isinstance(v, list) or not v or any(t not in TARGETS for t in v):
                raise ValueError(f"targets must be a non-empty subset of {TARGETS}")
            out[k] = list(v)
        else:
            raise ValueError(f"unknown training setting {k!r}")
    return out

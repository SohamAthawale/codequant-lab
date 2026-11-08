"""Runtime & sampling playground: validated requests to the running llama-server, with token probabilities.

The UI never talks to llama-server directly (it holds the API key server-side). Requests are refused while a
benchmark holds the GPU lock, so experimenting can never disturb a measured run.
"""
from __future__ import annotations

import math

SAMPLING_BOUNDS = {
    "temperature": (0.0, 2.0, float), "top_p": (0.0, 1.0, float), "top_k": (0, 500, int), "min_p": (0.0, 1.0, float),
    "repeat_penalty": (0.5, 2.0, float), "presence_penalty": (-2.0, 2.0, float),
    "frequency_penalty": (-2.0, 2.0, float), "seed": (0, 2**31 - 1, int),
}
ROLES = {"system", "user", "assistant"}
MAX_CHARS = 300_000


def validate_sampling(s: dict | None) -> dict:
    out = {}
    for k, v in (s or {}).items():
        if k not in SAMPLING_BOUNDS:
            raise ValueError(f"unsupported sampling setting {k!r}")
        lo, hi, typ = SAMPLING_BOUNDS[k]
        try:
            val = typ(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be a number") from None
        if not lo <= val <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}")
        out[k] = val
    return out


def validate_play(body: dict) -> dict:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages must be a non-empty list")
    total = 0
    clean = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise ValueError("each message needs role system/user/assistant and text content")
        total += len(m["content"])
        clean.append({"role": m["role"], "content": m["content"]})
    if total > MAX_CHARS:
        raise ValueError(f"prompt too long ({total} chars, max {MAX_CHARS})")
    mt = body.get("max_tokens", 512)
    if not isinstance(mt, int) or not 1 <= mt <= 8192:
        raise ValueError("max_tokens must be 1..8192")
    tl = body.get("top_logprobs", 5)
    if not isinstance(tl, int) or not 1 <= tl <= 10:
        raise ValueError("top_logprobs must be 1..10")
    return {"messages": clean, "max_tokens": mt, "sampling": validate_sampling(body.get("sampling")),
            "logprobs": bool(body.get("logprobs", True)), "top_logprobs": tl}


def build_request(v: dict) -> dict:
    req = {"model": "model", "messages": v["messages"], "max_tokens": v["max_tokens"], **v["sampling"]}
    if v["logprobs"]:
        req["logprobs"] = True
        req["top_logprobs"] = v["top_logprobs"]
    return req


def parse_response(data: dict) -> dict:
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    toks = []
    for t in ((ch.get("logprobs") or {}).get("content") or []):
        toks.append({"t": t.get("token", ""), "p": math.exp(t.get("logprob", -99)),
                     "top": [{"t": x.get("token", ""), "p": math.exp(x.get("logprob", -99))}
                             for x in (t.get("top_logprobs") or [])]})
    tim, use = data.get("timings") or {}, data.get("usage") or {}
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": ch.get("finish_reason"), "tokens": toks,
            "completion_tokens": use.get("completion_tokens"), "prompt_tokens": use.get("prompt_tokens"),
            "tg_tps": tim.get("predicted_per_second"), "pp_tps": tim.get("prompt_per_second"),
            "prompt_ms": tim.get("prompt_ms"), "predicted_ms": tim.get("predicted_ms")}

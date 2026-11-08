"""Layer 7 — long context: code-needle retrieval at 8K/16K/32K/64K (plan §8.7).

A target function plus 3 decoys (same name prefix, different suffix and constants) are planted at
seeded depths inside real source code. The model must quote the target's return expression exactly.
Pure retrieval: no arithmetic, no knowledge. A "length" is a context class: the prompt is
length - RESERVE tokens (counted by the server's tokenizer), so the 32K class fits a 32K server.
"""
from __future__ import annotations

import random
import re
from typing import Callable, Sequence

from ..perf import build_prompt
from ..stats import wilson
from ..store import run_samples
from .base import RunContext, check_infra, gen_record

RESERVE = 512
RESERVE_MAX = 2048


def reserve_for(max_tokens: int) -> int:
    """Tokens left free after the prompt. Reasoning models think before answering (gpt-oss: up to ~500 tokens on
    needles), and at the 32K class a 512 reserve ran out mid-thought (JOURNAL Phase 3). Capped so the class stays full."""
    return min(RESERVE_MAX, max(RESERVE, max_tokens))
VERBS = ["normalize", "resolve", "compute", "encode", "rebalance", "project", "collapse", "derive"]
NOUNS = ["offset", "bucket", "stride", "segment", "weight", "cursor", "window", "anchor"]
DOCS = ["Scale and offset an index for the lookup table.", "Map a slot number onto the packed layout.",
        "Translate a logical position into a physical one.", "Derive the storage key for an entry."]


def _fn(name: str, expr: str, doc: str) -> str:
    return f"def {name}(x: int) -> int:\n    \"\"\"{doc}\"\"\"\n    return {expr}\n"


def make_needle(seed: int, n_decoys: int = 3, near: bool = False) -> dict:
    """Target + n_decoys functions with the same name stem. near=True (hard mode): most decoys share the target's
    multiplier and differ in the offset by 1-3, so only exact retrieval (not a rough recollection) scores."""
    rng = random.Random(f"needle-{seed}-{n_decoys}-{near}")
    stem = f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}"
    suffixes = rng.sample([f"{i:04x}" for i in range(4096, 65536, 97)], n_decoys + 1)
    a, b = rng.randint(3, 19), rng.randint(10, 96)
    pairs = [(a, b)]
    if near:
        offsets = [o for o in (-3, -2, -1, 1, 2, 3) if 0 < b + o]
        rng.shuffle(offsets)
        for o in offsets[:min(len(offsets), max(4, n_decoys - 2))]:
            pairs.append((a, b + o))
    while len(pairs) < n_decoys + 1:
        cand = (rng.randint(3, 19), rng.randint(10, 99))
        if cand not in pairs:
            pairs.append(cand)
    doc = rng.choice(DOCS)
    fns = [{"name": f"{stem}_{s}", "expr": f"x * {x} + {y}", "code": _fn(f"{stem}_{s}", f"x * {x} + {y}", doc)}
           for s, (x, y) in zip(suffixes, pairs)]
    return {**fns[0], "decoys": fns[1:]}


def _norm(s: str) -> str:
    s = re.sub(r"```[a-zA-Z]*", "", s).replace("`", "")
    s = re.sub(r"^\s*return\s+", "", s.strip())
    return re.sub(r"\s+", "", s).rstrip(";.")


def score_answer(answer: str, expr: str) -> bool:
    return bool(answer) and _norm(answer) == _norm(expr)


def _question(name: str) -> str:
    return (f"In the code above there is a function named `{name}`. What expression does it return? "
            "Reply with only the expression exactly as written in its return statement, nothing else.")


def _insert(text: str, snippet: str, frac: float) -> str:
    pos = int(len(text) * frac)
    nl = text.rfind("\n", 0, pos)
    pos = nl + 1 if nl >= 0 else 0
    return text[:pos] + "\n" + snippet + "\n" + text[pos:]


class NeedleSuite:
    name = "code_needle"

    def __init__(self, pool: Sequence[str], tokenize: Callable[[str], int], n_decoys: int = 3, near: bool = False):
        self.pool, self.tokenize, self.n_decoys, self.near = pool, tokenize, n_decoys, near

    @staticmethod
    def usable_lengths(lengths: Sequence[int], *, server_ctx: int, n_ctx_train: int | None) -> list[int]:
        return [L for L in lengths if L <= server_ctx and (not n_ctx_train or L <= n_ctx_train)]

    def build_sample(self, *, length: int, index: int, seed: int, reserve: int = RESERVE) -> dict:
        rng = random.Random(f"needle-sample-{seed}-{length}-{index}")
        needle = make_needle(seed * 100003 + length + index, n_decoys=self.n_decoys, near=self.near)
        depth = rng.uniform(0.05, 0.95)
        decoy_depths = [rng.uniform(0.05, 0.95) for _ in needle["decoys"]]
        header = "Below is a collection of source files.\n\n"
        fixed = header + needle["code"] + "".join(d["code"] for d in needle["decoys"]) + "\n\n" + _question(needle["name"])
        budget = length - reserve - self.tokenize(fixed) - 16
        hay, _ = build_prompt(self.pool, max(0, budget), self.tokenize, seed=seed * 7919 + index)
        # decoys first (positions computed on the plain haystack), then the needle at its depth
        for d, f in zip(needle["decoys"], decoy_depths):
            hay = _insert(hay, d["code"], f)
        hay = _insert(hay, needle["code"], depth)
        content = header + hay + "\n\n" + _question(needle["name"])
        return {"id": f"L{length}-{index:03d}", "length": length, "depth": round(depth, 4), "needle": needle,
                "messages": [{"role": "user", "content": content}]}

    def run(self, ctx: RunContext) -> dict:
        cfg = ctx.suite_cfg
        srv = ctx.extra.get("server", {}).get("startup", {})
        lengths = self.usable_lengths(cfg.get("lengths", [8192, 16384, 32768, 65536]),
                                      server_ctx=srv.get("n_ctx_slot", 32768),
                                      n_ctx_train=srv.get("arch", {}).get("n_ctx_train"))
        n, seed = int(cfg.get("n_per_length", 50)), int(cfg.get("seed", 0))
        n = min(n, ctx.limit) if ctx.limit else n
        store = ctx.store(self.name)
        done = store.load()
        samples = []
        for L in lengths:
            for i in range(n):
                sid = f"L{L}-{i:03d}"
                samples.append({"id": sid} if sid in done else self.build_sample(length=L, index=i, seed=seed,
                                                                                reserve=reserve_for(ctx.max_tokens)))

        def fn(s: dict) -> dict:
            c = ctx.client.chat(s["messages"], max_tokens=ctx.max_tokens, **ctx.sampling)
            check_infra(c)
            g = gen_record(c)
            return {"passed": c.ok and score_answer(c.content or "", s["needle"]["expr"]), "length": s["length"],
                    "depth": s["depth"], "expected": s["needle"]["expr"], "answer": (c.content or "")[:300],
                    **{k: g[k] for k in ("ok", "error", "prompt_tokens", "completion_tokens", "truncated",
                                         "latency_s", "pp_tps")}}

        recs = run_samples(store, samples, fn)
        summary = self.summarize(recs) | {"lengths_run": lengths, "skipped_lengths":
                                          [L for L in cfg.get("lengths", []) if L not in lengths]}
        store.write_summary(summary)
        return summary

    def summarize(self, recs: dict[str, dict]) -> dict:
        by_len: dict[int, list[dict]] = {}
        for r in recs.values():
            by_len.setdefault(int(r["length"]), []).append(r)
        out = {}
        for L, rs in sorted(by_len.items()):
            k = sum(1 for r in rs if r.get("passed"))
            p, lo, hi = wilson(k, len(rs))
            third = [[r for r in rs if r["depth"] < 1 / 3], [r for r in rs if 1 / 3 <= r["depth"] < 2 / 3],
                     [r for r in rs if r["depth"] >= 2 / 3]]
            out[str(L)] = {"n": len(rs), "acc": p, "ci": [lo, hi],
                           "acc_by_depth_third": [round(sum(r["passed"] for r in t) / len(t), 3) if t else None
                                                  for t in third],
                           "errors": sum(1 for r in rs if r.get("ok") is False)}
        return {"suite": self.name, "by_length": out, "n": len(recs),
                "harness_errors": sum(1 for r in recs.values() if r.get("error_kind") == "harness")}

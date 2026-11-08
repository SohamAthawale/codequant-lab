"""Fine-tune before/after: the held-out rows of a training run (work/train/<run>/heldout.jsonl), asked of any
variant. passed = every `check` substring appears in the answer (case-insensitive); also token-F1 vs the reference."""
from __future__ import annotations

import json
import re
from collections import Counter

from .. import config
from ..stats import wilson
from ..store import run_samples
from .base import RunContext, check_infra, gen_record

_TOK = re.compile(r"[A-Za-z0-9_]+")


def score_answer(answer: str, check: list[str]) -> bool:
    a = (answer or "").lower()
    return bool(check) and all(c.lower() in a for c in check)


def token_f1(pred: str, ref: str) -> float:
    p, r = Counter(_TOK.findall((pred or "").lower())), Counter(_TOK.findall((ref or "").lower()))
    common = sum((p & r).values())
    if not p or not r or not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(r.values())
    return 2 * prec * rec / (prec + rec)


class FTHeldoutSuite:
    def __init__(self, run: str):
        if not re.match(r"^[A-Za-z0-9._-]{1,40}$", run):
            raise ValueError("bad run name")
        self.run_name = run
        self.name = f"ft_heldout@{run}"

    def rows(self) -> list[dict]:
        path = config.LAB_DIR / "work" / "train" / self.run_name / "heldout.jsonl"
        out = []
        for i, line in enumerate(path.read_text().splitlines()):
            ex = json.loads(line)
            msgs = ex["messages"]
            last = max(k for k, m in enumerate(msgs) if m["role"] == "assistant")
            out.append({"id": f"h{i:03d}", "prompt": msgs[:last], "reference": msgs[last]["content"],
                        "check": ex.get("check") or []})
        return out

    def run(self, ctx: RunContext) -> dict:
        def fn(s):
            c = ctx.client.chat(s["prompt"], max_tokens=ctx.max_tokens, **ctx.sampling)
            check_infra(c)
            g = gen_record(c)
            ans = c.content or ""
            return {"passed": c.ok and score_answer(ans, s["check"]), "f1": round(token_f1(ans, s["reference"]), 4),
                    "answer": ans[:2000], "expected": ", ".join(s["check"]), "question": s["prompt"][-1]["content"],
                    **{k: g[k] for k in ("ok", "error", "completion_tokens", "truncated")}}

        recs = run_samples(ctx.store(self.name), self.rows(), fn, limit=ctx.limit)
        k = sum(1 for r in recs.values() if r.get("passed"))
        p, lo, hi = wilson(k, len(recs))
        summary = {"suite": self.name, "n": len(recs), "pass_plus": p, "pass_plus_ci": [lo, hi],
                   "mean_f1": round(sum(r.get("f1", 0) for r in recs.values()) / max(1, len(recs)), 4),
                   "gen_errors": sum(1 for r in recs.values() if r.get("ok") is False), "run": self.run_name}
        ctx.store(self.name).write_summary(summary)
        return summary

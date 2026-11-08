"""Layer 9 — reliability: the same problems answered k times with the model's recommended sampling and
different seeds. pass^k = fraction of problems that pass in ALL k runs (what an agent user feels);
flip rate = fraction of problems whose outcome differs between runs."""
from __future__ import annotations

from .stats import wilson


def aggregate(runs: list[dict[str, dict]]) -> dict:
    if len(runs) < 2:
        raise ValueError("reliability needs k >= 2 runs")
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    n, k = len(ids), len(runs)
    passes = {i: [bool(r[i].get("passed")) for r in runs] for i in ids}
    all_pass = sum(1 for v in passes.values() if all(v))
    any_pass = sum(1 for v in passes.values() if any(v))
    flaky = [i for i, v in passes.items() if any(v) and not all(v)]
    p, lo, hi = wilson(all_pass, n)
    return {
        "k": k, "n": n,
        "pass_hat_k": p, "pass_hat_k_ci": [lo, hi],
        "pass_at_least_once": any_pass / n if n else float("nan"),
        "mean_pass": sum(sum(v) for v in passes.values()) / (n * k) if n else float("nan"),
        "flip_rate": len(flaky) / n if n else float("nan"),
        "flaky_ids": flaky,
    }

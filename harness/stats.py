"""Statistics for the experimental protocol (plan §9).

wilson            95% Wilson score interval for one pass rate
mcnemar_exact     paired pass/fail difference between two variants (exact binomial on discordant pairs)
paired_bootstrap_diff   CI on mean(a) - mean(b) over the same problems
retention         variant / reference score with a paired-bootstrap CI
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import binomtest


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exact bounds at the edges (avoid 0.9999999)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (p, lo, hi)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    b01 = sum(1 for x, y in zip(a, b) if x and not y)  # a passes, b fails
    c10 = sum(1 for x, y in zip(a, b) if y and not x)  # b passes, a fails
    n = b01 + c10
    p = 1.0 if n == 0 else binomtest(b01, n, 0.5, alternative="two-sided").pvalue
    return {"b": b01, "c": c10, "n_pairs": len(a), "p": float(p)}


def _as_array(x: Sequence[float]) -> np.ndarray:
    return np.asarray([float(v) for v in x], dtype=float)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], *, iters: int = 10000, seed: int = 0,
                          alpha: float = 0.05) -> dict:
    a_, b_ = _as_array(a), _as_array(b)
    if a_.shape != b_.shape or a_.size == 0:
        raise ValueError("need equal-length, non-empty paired samples")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a_.size, size=(iters, a_.size))
    diffs = a_[idx].mean(axis=1) - b_[idx].mean(axis=1)
    return {
        "diff": float(a_.mean() - b_.mean()),
        "lo": float(np.quantile(diffs, alpha / 2)),
        "hi": float(np.quantile(diffs, 1 - alpha / 2)),
        "iters": iters,
        "seed": seed,
    }


def retention(variant: Sequence[float], reference: Sequence[float], *, iters: int = 10000, seed: int = 0,
              alpha: float = 0.05) -> dict:
    v, r = _as_array(variant), _as_array(reference)
    if v.shape != r.shape or v.size == 0:
        raise ValueError("need equal-length, non-empty paired samples")
    if r.mean() == 0:
        return {"retention": math.nan, "lo": math.nan, "hi": math.nan}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(iters, v.size))
    rm = r[idx].mean(axis=1)
    ok = rm > 0
    ratios = v[idx].mean(axis=1)[ok] / rm[ok]
    return {
        "retention": float(v.mean() / r.mean()),
        "lo": float(np.quantile(ratios, alpha / 2)),
        "hi": float(np.quantile(ratios, 1 - alpha / 2)),
        "iters": iters,
        "seed": seed,
    }

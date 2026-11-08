"""Statistics for plan §9: Wilson CIs, exact McNemar, paired bootstrap, retention."""
import math

import pytest

from harness.stats import mcnemar_exact, paired_bootstrap_diff, retention, wilson


def test_wilson_known_values():
    p, lo, hi = wilson(5, 10)
    assert p == 0.5
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    p, lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    p, lo, hi = wilson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.7225, abs=1e-4)


def test_wilson_empty():
    p, lo, hi = wilson(0, 0)
    assert math.isnan(p)


def test_mcnemar_no_discordant():
    r = mcnemar_exact([True, False, True], [True, False, True])
    assert r["b"] == 0 and r["c"] == 0 and r["p"] == 1.0


def test_mcnemar_all_one_way():
    a = [True] * 10
    b = [False] * 10
    r = mcnemar_exact(a, b)
    assert r["b"] == 10 and r["c"] == 0
    assert r["p"] == pytest.approx(2 * 0.5 ** 10)


def test_mcnemar_requires_pairs():
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


def test_bootstrap_identical_is_zero():
    a = [1, 0, 1, 1, 0]
    r = paired_bootstrap_diff(a, a, iters=500, seed=0)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_bootstrap_clear_difference():
    a = [1] * 50
    b = [0] * 50
    r = paired_bootstrap_diff(a, b, iters=500, seed=0)
    assert r["diff"] == 1.0 and r["lo"] == 1.0


def test_bootstrap_deterministic_with_seed():
    a = [1, 0, 1, 0, 1, 1, 0, 0, 1, 1]
    b = [1, 1, 0, 0, 1, 0, 0, 1, 1, 0]
    assert paired_bootstrap_diff(a, b, iters=300, seed=3) == paired_bootstrap_diff(a, b, iters=300, seed=3)


def test_retention():
    ref = [1] * 8 + [0] * 2
    var = [1] * 6 + [0] * 4
    r = retention(var, ref, iters=500, seed=0)
    assert r["retention"] == pytest.approx(0.75)
    assert r["lo"] <= 0.75 <= r["hi"]

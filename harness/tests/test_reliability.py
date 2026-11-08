"""Layer 9 — reliability across k seeded runs: pass^k, flip rate, mean pass rate (plan §8.9)."""
import pytest

from harness.reliability import aggregate


def test_aggregate():
    runs = [
        {"a": {"passed": True}, "b": {"passed": True}, "c": {"passed": False}},
        {"a": {"passed": True}, "b": {"passed": False}, "c": {"passed": False}},
        {"a": {"passed": True}, "b": {"passed": True}, "c": {"passed": False}},
    ]
    r = aggregate(runs)
    assert r["k"] == 3 and r["n"] == 3
    assert r["pass_hat_k"] == pytest.approx(1 / 3)      # only a passes all 3
    assert r["pass_at_least_once"] == pytest.approx(2 / 3)
    assert r["flip_rate"] == pytest.approx(1 / 3)       # b is inconsistent
    assert r["mean_pass"] == pytest.approx((2 + 1 + 2) / 9)
    assert r["flaky_ids"] == ["b"]


def test_only_common_ids_count():
    runs = [{"a": {"passed": True}, "b": {"passed": True}}, {"a": {"passed": True}}]
    assert aggregate(runs)["n"] == 1


def test_needs_two_runs():
    with pytest.raises(ValueError):
        aggregate([{"a": {"passed": True}}])

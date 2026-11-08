"""Experiment engine: spec loading, variant naming, uniform frontier interpolation, method scoring, greedy allocation."""
import math

import pytest

from harness.experiments import frontier_kld, greedy_allocate, method_score, validate_spec, variant_name


def test_validate_spec_and_names():
    spec = validate_spec({"id": "e02-attn", "title": "t", "model": "m", "source": "BF16", "hypothesis": "h",
                          "variants": {"s4": {"base": "Q4_K_M", "groups": {"attn_k": "q8_0"}}}, "measure": ["kld"]})
    assert spec["id"] == "e02-attn" and variant_name(spec, "s4") == "exp-e02-s4"
    for bad in ({"id": "../x"}, {"id": "e1", "variants": {}, "model": "m", "source": "BF16"},
                {"id": "e1", "model": "m", "source": "BF16", "variants": {"a b": {"base": "Q4_K_M"}}},
                {"id": "e1", "model": "m", "source": "BF16", "variants": {"a": {"base": "Q4_K_M"}}, "measure": ["rm -rf"]}):
        with pytest.raises(ValueError):
            validate_spec({"title": "t", "hypothesis": "h", **bad})


def test_frontier_interpolates_log_kld_by_bpw():
    pts = [(3.0, 0.08), (4.0, 0.02), (5.0, 0.008)]
    assert math.isclose(frontier_kld(pts, 4.0), 0.02)
    mid = frontier_kld(pts, 3.5)
    assert math.isclose(mid, math.exp((math.log(0.08) + math.log(0.02)) / 2), rel_tol=1e-9)
    assert frontier_kld(pts, 2.0) is None and frontier_kld(pts, 9.0) is None   # no extrapolation


def test_method_score_ratio_below_frontier():
    pts = [(3.0, 0.08), (4.0, 0.02), (5.0, 0.008)]
    s = method_score(pts, bpw=4.0, kld=0.01)
    assert math.isclose(s["kld_ratio"], 0.5) and math.isclose(s["frontier_kld"], 0.02)
    assert method_score(pts, bpw=8.0, kld=0.001)["kld_ratio"] is None


def test_greedy_allocate_spends_budget_on_sensitive_groups():
    # group -> params, and measured KLD when that group alone is at each level (rest high)
    groups = {"ffn": 900, "attn_k": 100}
    sens = {"ffn": {"q3_K": 0.010, "q4_K": 0.004, "q6_K": 0.0005}, "attn_k": {"q3_K": 0.030, "q4_K": 0.012, "q6_K": 0.001}}
    bits = {"q3_K": 3.4375, "q4_K": 4.5, "q6_K": 6.5625}
    alloc = greedy_allocate(groups, sens, bits, budget_bpw=3.76)
    # attn_k is tiny and very sensitive: it gets upgraded first; ffn stays low to meet the budget
    assert alloc["attn_k"] == "q6_K" and alloc["ffn"] == "q3_K"
    tot = sum(groups[g] * bits[t] for g, t in alloc.items()) / sum(groups.values())
    assert tot <= 3.76 + 1e-9


def test_leaderboard_ranks_by_out_of_domain_when_available(tmp_path, monkeypatch):
    import json
    from harness import experiments as ex
    monkeypatch.setattr(ex, "OUT", tmp_path)
    fr = {"id": "e00-f", "model": "m", "title": "f", "frontier": True, "variants": {
        "a": {"variant": "u3", "bpw": 3.0, "kld_mean": 0.08, "kld_ood_mean": 0.10},
        "b": {"variant": "u5", "bpw": 5.0, "kld_mean": 0.008, "kld_ood_mean": 0.010}}}
    exp = {"id": "e01-x", "model": "m", "title": "x", "frontier": False, "variants": {
        # in-domain looks great but the gain vanishes off-domain
        "openbook": {"variant": "ob", "bpw": 4.0, "kld_mean": 0.008, "kld_ood_mean": 0.030},
        # modest in-domain, holds up off-domain
        "robust": {"variant": "rb", "bpw": 4.0, "kld_mean": 0.020, "kld_ood_mean": 0.020}}}
    (tmp_path / "e00-f.json").write_text(json.dumps(fr))
    (tmp_path / "e01-x.json").write_text(json.dumps(exp))
    lb = [r for r in ex.leaderboard("m") if not r["frontier"]]
    assert [r["variant"] for r in lb] == ["rb", "ob"]
    ob = next(r for r in lb if r["variant"] == "ob")
    assert ob["kld_ratio"] < 0.5 and ob["kld_ood_ratio"] > 0.9   # flagged: in-domain win does not generalize
    assert ob["generalizes"] is False and lb[0]["generalizes"] is True


def test_confirmation_verdicts():
    from harness.experiments import confirm_verdict
    same = [True] * 400 + [False] * 142
    v = confirm_verdict(same, same)
    assert v["verdict"] == "confirmed" and v["retention"] == 1.0
    worse = [True] * 300 + [False] * 242            # 100 fewer solved on the same problems
    v = confirm_verdict(worse, same)
    assert v["verdict"] == "rejected" and v["mcnemar_p"] < 0.05
    better = [True] * 460 + [False] * 82
    assert confirm_verdict(better, same)["verdict"] == "better"
    small = [True] * 9 + [False] * 1
    assert confirm_verdict(small, [True] * 10)["verdict"] == "inconclusive"   # too few problems to decide


def test_nearest_uniform_baseline():
    from harness.experiments import nearest_baseline
    fr = [{"variant": "u3", "bpw": 3.9}, {"variant": "u4", "bpw": 5.1}, {"variant": "u5", "bpw": 6.0}]
    assert nearest_baseline(fr, 5.3)["variant"] == "u4" and nearest_baseline(fr, 3.5)["variant"] == "u3"

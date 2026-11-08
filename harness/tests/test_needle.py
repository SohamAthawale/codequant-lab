"""Layer 7 — code needle: deterministic construction, decoys, depth placement, strict scoring."""
from harness.suites.needle import NeedleSuite, make_needle, score_answer


def test_needle_deterministic_and_decoys_differ():
    a = make_needle(seed=7)
    b = make_needle(seed=7)
    assert a == b
    assert a["name"] in a["code"]
    assert len(a["decoys"]) == 3
    for d in a["decoys"]:
        assert d["name"] != a["name"] and d["name"].rsplit("_", 1)[0] == a["name"].rsplit("_", 1)[0]
        assert d["expr"] != a["expr"]


def test_score_answer_strict_but_format_tolerant():
    assert score_answer("x * 7 + 31", "x * 7 + 31")
    assert score_answer("`x*7+31`", "x * 7 + 31")
    assert score_answer("```python\nx * 7 + 31\n```", "x * 7 + 31")
    assert score_answer("return x * 7 + 31", "x * 7 + 31")
    assert not score_answer("x * 7 + 13", "x * 7 + 31")
    assert not score_answer("x * 7 + 31 or maybe x * 3 + 2", "x * 7 + 31")  # hedging fails
    assert not score_answer("", "x * 7 + 31")


def test_build_sample_places_needle_at_depth():
    pool = [f"def filler_{i}():\n    return {i}\n\n" for i in range(3000)]

    def tok(t):
        return len(t) // 4

    s = NeedleSuite(pool=pool, tokenize=tok)
    smp = s.build_sample(length=2000, index=3, seed=11)
    text = smp["messages"][0]["content"]
    assert smp["needle"]["code"] in text
    for d in smp["needle"]["decoys"]:
        assert d["code"] in text
    pos = text.index(smp["needle"]["code"]) / len(text)
    assert abs(pos - smp["depth"]) < 0.15
    assert tok(text) <= 2000
    assert smp == s.build_sample(length=2000, index=3, seed=11)


def test_lengths_filtered_by_ctx_and_training():
    s = NeedleSuite(pool=["x"], tokenize=len)
    # a length is a context class: prompt = length - RESERVE tokens, so "32K" fits a 32K server
    assert s.usable_lengths([8192, 16384, 32768, 65536], server_ctx=32768, n_ctx_train=32768) == [8192, 16384, 32768]
    assert s.usable_lengths([8192, 65536], server_ctx=65536, n_ctx_train=32768) == [8192]
    assert s.usable_lengths([8192, 65536], server_ctx=131072, n_ctx_train=131072) == [8192, 65536]


def test_hard_needle_near_miss_decoys():
    n = make_needle(seed=5, n_decoys=7, near=True)
    assert len(n["decoys"]) == 7 and len({d["name"] for d in n["decoys"]} | {n["name"]}) == 8
    a, b = (int(x) for x in n["expr"].replace("x * ", "").split(" + "))
    for d in n["decoys"]:
        da, db = (int(x) for x in d["expr"].replace("x * ", "").split(" + "))
        assert da == a and 1 <= abs(db - b) <= 3 or (da != a)   # near misses share the multiplier
    assert sum(1 for d in n["decoys"] if d["expr"].startswith(f"x * {a} +")) >= 4


def test_reserve_leaves_room_for_reasoning():
    """Thinking models need answer room beyond RESERVE, or the 32K class hits the context end mid-reasoning."""
    from harness.suites.needle import reserve_for
    assert reserve_for(64) == 512                 # non-reasoning models: unchanged
    assert reserve_for(64 + 7424) == 2048         # reasoning: capped so the length class stays ~94% filled
    pool = [f"def filler_{i}():\n    return {i}\n\n" for i in range(3000)]
    tok = lambda t: len(t) // 4
    s = NeedleSuite(pool=pool, tokenize=tok)
    a = s.build_sample(length=4000, index=1, seed=3)
    b = s.build_sample(length=4000, index=1, seed=3, reserve=2048)
    assert tok(b["messages"][0]["content"]) <= 4000 - 2048
    assert tok(a["messages"][0]["content"]) > tok(b["messages"][0]["content"])

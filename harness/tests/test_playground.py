"""Runtime & sampling playground: request validation (bounded, allow-listed) and response parsing (token probs)."""
import math

import pytest

from harness.ui.playground import build_request, parse_response, validate_play, validate_sampling


def test_validate_ok():
    v = validate_play({"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
                       "max_tokens": 128, "sampling": {"temperature": 0.7, "top_p": 0.9, "seed": 3}, "logprobs": True})
    assert v["max_tokens"] == 128 and v["sampling"] == {"temperature": 0.7, "top_p": 0.9, "seed": 3}


@pytest.mark.parametrize("bad", [
    {"messages": []},
    {"messages": [{"role": "tool", "content": "x"}]},
    {"messages": [{"role": "user", "content": "x" * 300_001}]},
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
    {"messages": [{"role": "user", "content": "x"}], "max_tokens": 99999},
    {"messages": [{"role": "user", "content": "x"}], "sampling": {"temperature": 9}},
    {"messages": [{"role": "user", "content": "x"}], "sampling": {"grammar": "root ::= x"}},
])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        validate_play(bad)


def test_validate_sampling_types():
    assert validate_sampling({"top_k": "40"}) == {"top_k": 40}
    with pytest.raises(ValueError):
        validate_sampling({"top_k": "forty"})


def test_build_request():
    r = build_request(validate_play({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
                                     "sampling": {"temperature": 0}, "logprobs": True, "top_logprobs": 3}))
    assert r["max_tokens"] == 16 and r["temperature"] == 0 and r["logprobs"] is True and r["top_logprobs"] == 3
    assert r["model"] == "model"


def test_parse_response_tokens():
    data = {"choices": [{"message": {"content": "def f", "reasoning_content": None}, "finish_reason": "length",
                         "logprobs": {"content": [
                             {"token": "def", "logprob": -0.01, "top_logprobs": [{"token": "def", "logprob": -0.01},
                                                                                 {"token": "import", "logprob": -4.7}]},
                             {"token": " f", "logprob": -1.2, "top_logprobs": [{"token": " f", "logprob": -1.2}]}]}}],
            "usage": {"completion_tokens": 2, "prompt_tokens": 9},
            "timings": {"predicted_per_second": 80.0, "prompt_per_second": 900.0, "prompt_ms": 10.0}}
    out = parse_response(data)
    assert out["content"] == "def f" and out["finish_reason"] == "length"
    assert out["tokens"][0]["t"] == "def" and math.isclose(out["tokens"][0]["p"], math.exp(-0.01))
    assert out["tokens"][0]["top"][1]["t"] == "import"
    assert out["tg_tps"] == 80.0 and out["completion_tokens"] == 2

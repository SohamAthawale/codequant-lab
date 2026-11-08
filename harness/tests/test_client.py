"""Client contract (plan §2.2): every request is capped, and a failed request is a failed sample, never an exception."""
import json

import httpx
import pytest

from harness.client import LLMClient


def make_client(handler, **kw):
    return LLMClient("http://test/v1", api_key="k", transport=httpx.MockTransport(handler), **kw)


def ok_response(content="hi", **extra_msg):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content, **extra_msg}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        "timings": {"prompt_per_second": 100.0, "predicted_per_second": 50.0},
    })


def test_default_max_tokens_is_always_sent():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return ok_response()

    c = make_client(handler, default_max_tokens=777)
    c.chat([{"role": "user", "content": "x"}])
    assert seen["max_tokens"] == 777
    assert seen["temperature"] == 0.0


def test_unbounded_max_tokens_rejected():
    c = make_client(lambda r: ok_response())
    for bad in (0, -1):
        with pytest.raises(ValueError):
            c.chat([{"role": "user", "content": "x"}], max_tokens=bad)


def test_auth_header_and_model_alias():
    seen = {}

    def handler(req):
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return ok_response()

    make_client(handler).chat([{"role": "user", "content": "x"}])
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "model"


def test_success_fields():
    c = make_client(lambda r: ok_response("hello", reasoning_content="think"))
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok and r.error is None
    assert r.content == "hello"
    assert r.reasoning == "think"
    assert r.finish_reason == "stop"
    assert r.usage["completion_tokens"] == 2
    assert r.timings["predicted_per_second"] == 50.0
    assert r.latency_s >= 0


def test_tool_calls_parsed():
    tc = [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]
    r = make_client(lambda req: ok_response(None, tool_calls=tc)).chat([{"role": "user", "content": "x"}])
    assert r.ok and r.tool_calls == tc and r.content is None


def test_http_500_is_failed_sample_not_exception():
    # e.g. Ollama "token repeat limit reached" came back as HTTP 500 and killed a whole lm-eval run
    r = make_client(lambda req: httpx.Response(500, text="token repeat limit reached")).chat(
        [{"role": "user", "content": "x"}])
    assert not r.ok
    assert "500" in r.error and "repeat" in r.error


def test_timeout_is_failed_sample():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    r = make_client(handler).chat([{"role": "user", "content": "x"}])
    assert not r.ok and "Timeout" in r.error


def test_connection_error_retried_then_failed():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ConnectError("refused", request=req)

    r = make_client(handler, connect_retries=2, retry_wait_s=0).chat([{"role": "user", "content": "x"}])
    assert not r.ok and calls["n"] == 3


def test_malformed_json_is_failed_sample():
    r = make_client(lambda req: httpx.Response(200, text="not json")).chat([{"role": "user", "content": "x"}])
    assert not r.ok and r.error


def test_missing_choices_is_failed_sample():
    r = make_client(lambda req: httpx.Response(200, json={"error": {"message": "context too long"}})).chat(
        [{"role": "user", "content": "x"}])
    assert not r.ok and "context too long" in r.error


def test_length_finish_reason_is_ok_but_flagged():
    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
                                         "usage": {}})

    r = make_client(handler).chat([{"role": "user", "content": "x"}])
    assert r.ok and r.truncated


def test_request_defaults_merged_and_overridable():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return ok_response()

    c = make_client(handler, request_defaults={"chat_template_kwargs": {"reasoning_effort": "medium"}, "seed": 1})
    c.chat([{"role": "user", "content": "x"}], seed=7)
    assert seen["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert seen["seed"] == 7


def test_to_record_is_json_serialisable():
    r = make_client(lambda req: ok_response()).chat([{"role": "user", "content": "x"}])
    json.dumps(r.to_record())

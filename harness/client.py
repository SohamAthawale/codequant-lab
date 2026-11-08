"""OpenAI-compatible chat client for llama-server (port of the laptop's ollama_client.py, plan §2.3).

Contract (plan §2.2 lessons):
  * every request carries max_tokens; the cap lives HERE, not in each benchmark;
  * a failed request is a failed sample: chat() never raises for server/transport errors,
    it returns Completion(ok=False, error=...) and the suite scores it 0 and counts the error;
  * connection errors (server restarting) are retried a few times; generation errors are not.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx


@dataclass
class Completion:
    ok: bool
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[dict] | None = None
    finish_reason: str | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    latency_s: float = 0.0
    max_tokens: int = 0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_record(self) -> dict:
        d = asdict(self)
        d["truncated"] = self.truncated
        return d


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str = "model",
        default_max_tokens: int = 1024,
        timeout_s: float = 900.0,
        connect_retries: int = 3,
        retry_wait_s: float = 5.0,
        request_defaults: dict | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        if default_max_tokens <= 0:
            raise ValueError("default_max_tokens must be > 0")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.default_max_tokens = default_max_tokens
        self.connect_retries = connect_retries
        self.retry_wait_s = retry_wait_s
        self.request_defaults = dict(request_defaults or {})
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        **extra: Any,
    ) -> Completion:
        if max_tokens is None:
            max_tokens = self.default_max_tokens
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0 (unbounded generation is not allowed)")

        body: dict[str, Any] = {**self.request_defaults, **extra}
        body.update(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature)
        if seed is not None:
            body["seed"] = seed
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        t0 = time.monotonic()
        attempt = 0
        while True:
            try:
                resp = self._http.post(f"{self.base_url}/chat/completions", json=body)
                break
            except httpx.ConnectError as e:
                if attempt >= self.connect_retries:
                    return self._fail(f"ConnectError: {e}", t0, max_tokens)
                attempt += 1
                time.sleep(self.retry_wait_s)
            except httpx.TimeoutException as e:
                return self._fail(f"Timeout ({type(e).__name__}): {e}", t0, max_tokens)
            except httpx.HTTPError as e:
                return self._fail(f"{type(e).__name__}: {e}", t0, max_tokens)

        latency = time.monotonic() - t0
        if resp.status_code != 200:
            return self._fail(f"HTTP {resp.status_code}: {resp.text[:500]}", t0, max_tokens)
        try:
            data = resp.json()
        except json.JSONDecodeError:
            return self._fail(f"invalid JSON response: {resp.text[:200]!r}", t0, max_tokens)
        try:
            choice = data["choices"][0]
            msg = choice.get("message") or {}
        except (KeyError, IndexError, TypeError):
            err = data.get("error") if isinstance(data, dict) else None
            detail = err.get("message") if isinstance(err, dict) else err
            return self._fail(f"no choices in response: {detail or str(data)[:200]}", t0, max_tokens)

        return Completion(
            ok=True,
            content=msg.get("content"),
            reasoning=msg.get("reasoning_content"),
            tool_calls=msg.get("tool_calls") or None,
            finish_reason=choice.get("finish_reason"),
            usage=data.get("usage") or {},
            timings=data.get("timings") or {},
            latency_s=latency,
            max_tokens=max_tokens,
        )

    @staticmethod
    def _fail(error: str, t0: float, max_tokens: int) -> Completion:
        return Completion(ok=False, error=error, latency_s=time.monotonic() - t0, max_tokens=max_tokens)

"""What every suite gets: the client, its config, a store factory, and the --limit."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..client import Completion, LLMClient
from ..store import AbortRun, SuiteStore


@dataclass
class RunContext:
    model: str
    variant: str
    model_cfg: dict
    suite_cfg: dict
    client: LLMClient
    results_root: Path
    limit: int | None = None
    extra: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=lambda: {"temperature": 0.0})  # greedy unless layer 9

    def store(self, name: str) -> SuiteStore:
        return SuiteStore(self.results_root, self.model, self.variant, name)

    @property
    def max_tokens(self) -> int:
        """Suite answer budget + the model's reasoning budget (thinking counts against max_tokens)."""
        budget = (self.model_cfg.get("generation") or {}).get("reasoning_budget", 0)
        return int(self.suite_cfg.get("max_tokens", 1024)) + int(budget)


def check_infra(c: Completion) -> None:
    """Server unreachable => abort the run (don't poison results); anything else is a sample outcome."""
    if not c.ok and c.error and c.error.startswith("ConnectError"):
        raise AbortRun(c.error)


def gen_record(c: Completion) -> dict:
    return {
        "ok": c.ok, "output": c.content or "", "reasoning_chars": len(c.reasoning or ""),
        "error": c.error, "finish_reason": c.finish_reason, "truncated": c.truncated,
        "completion_tokens": (c.usage or {}).get("completion_tokens", 0),
        "prompt_tokens": (c.usage or {}).get("prompt_tokens", 0),
        "tg_tps": (c.timings or {}).get("predicted_per_second"),
        "pp_tps": (c.timings or {}).get("prompt_per_second"),
        "latency_s": round(c.latency_s, 3), "max_tokens": c.max_tokens,
    }

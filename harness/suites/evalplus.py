"""Layer 2 — function-level coding: EvalPlus HumanEval+ (164) / MBPP+ (378), greedy pass@1.

Prompt = EvalPlus's own OpenAI-compatible path (evalplus/provider/openai.py, gen/util/openai_request.py):
system "You are a helpful assistant good at coding.", user = instruction + fenced prompt; no assistant
prefill (consistent across chat templates — JOURNAL ruling). Replies are sanitized and executed by the
official EvalPlus evaluator inside the hardened sandbox image (datasets + ground truth baked in).
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import config
from ..sandbox import SandboxLimits, run_in_sandbox
from ..stats import wilson
from ..store import run_samples
from .base import RunContext, check_infra, gen_record

IMAGE = "codequant/sandbox-evalplus:0.3.1"
SYSTEM = "You are a helpful assistant good at coding."
INSTRUCTION = ("Please provide a self-contained Python script that solves the following problem in a "
               "markdown code block:")
SCRIPTS = Path(__file__).resolve().parent.parent / "sandbox_scripts"
EVAL_LIMITS = SandboxLimits(cpus=8, memory="8g", pids=2048, work_size="2g")


def build_messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION + f"\n```python\n{prompt.strip()}\n```"}]


class EvalPlusSuite:
    def __init__(self, dataset: str):
        assert dataset in ("humaneval", "mbpp")
        self.dataset = dataset
        self.name = f"{dataset}_plus"

    # ---- data -------------------------------------------------------------------------------
    def problems(self) -> list[dict]:
        path = config.DATA / "evalplus" / f"{self.dataset}.jsonl"
        if not path.exists():  # dump from the pinned image (offline; no network needed)
            r = run_in_sandbox(IMAGE, ["python", "evalplus_dump.py", self.dataset],
                               files={"evalplus_dump.py": (SCRIPTS / "evalplus_dump.py").read_text()},
                               timeout_s=300, limits=EVAL_LIMITS, max_output=50_000_000)
            if r.exit_code != 0:
                raise RuntimeError(f"evalplus dump failed: {r.stderr[-2000:]}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(r.stdout)
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    # ---- generation ---------------------------------------------------------------------------
    def generate(self, client, problem: dict, max_tokens: int, sampling: dict | None = None) -> dict:
        c = client.chat(build_messages(problem["prompt"]), max_tokens=max_tokens,
                        **(sampling or {"temperature": 0.0}))
        check_infra(c)
        return gen_record(c)

    # ---- evaluation (sandboxed) ---------------------------------------------------------------
    def evaluate(self, raw: dict[str, dict], parallel: int = 8) -> dict[str, dict]:
        lines = "".join(json.dumps({"task_id": tid, **r}) + "\n" for tid, r in raw.items())
        r = run_in_sandbox(IMAGE, ["python", "evalplus_eval.py", self.dataset, str(parallel)],
                           files={"evalplus_eval.py": (SCRIPTS / "evalplus_eval.py").read_text(), "raw.jsonl": lines},
                           timeout_s=3600, limits=EVAL_LIMITS, max_output=50_000_000)
        marker = next((ln for ln in r.stdout.splitlines() if ln.startswith("@@RESULT@@")), None)
        if r.exit_code != 0 or marker is None:
            raise RuntimeError(f"evalplus evaluation failed (exit {r.exit_code}, timed_out={r.timed_out}):\n"
                               f"{r.stderr[-3000:]}")
        return json.loads(marker[len("@@RESULT@@"):])["results"]

    # ---- orchestration ------------------------------------------------------------------------
    def run(self, ctx: RunContext) -> dict:
        problems = self.problems()
        gens = run_samples(ctx.store(f"{self.name}.gen"), problems,
                           lambda p: self.generate(ctx.client, p, ctx.max_tokens, ctx.sampling), limit=ctx.limit)
        ev_store = ctx.store(self.name)
        done = ev_store.load()
        pending = {sid: g for sid, g in gens.items() if sid not in done}
        if pending:
            res = self.evaluate({sid: {"output": g.get("output", "")} for sid, g in pending.items()},
                                parallel=int(ctx.suite_cfg.get("eval_parallel", 8)))
            for sid, g in pending.items():
                r = res[sid]
                ev_store.append({
                    "id": sid, "passed": r["base_status"] == "pass" and r["plus_status"] == "pass",
                    "base_passed": r["base_status"] == "pass", "base_status": r["base_status"],
                    "plus_status": r["plus_status"], "solution": r["solution"], "gen_ok": g.get("ok"),
                    "gen_error": g.get("error"), "truncated": g.get("truncated"),
                    "completion_tokens": g.get("completion_tokens"), "tg_tps": g.get("tg_tps"),
                })
        recs = {sid: rec for sid, rec in ev_store.load().items() if sid in gens}
        summary = self.summarize(recs) | {"dataset_hash": problems[0].get("dataset_hash"),
                                          "max_tokens": ctx.max_tokens, "limit": ctx.limit,
                                          "sampling": ctx.sampling}
        ev_store.write_summary(summary)
        return summary

    def summarize(self, recs: dict[str, dict]) -> dict:
        n = len(recs)
        k_plus = sum(1 for r in recs.values() if r.get("passed"))
        k_base = sum(1 for r in recs.values() if r.get("base_passed"))
        p, lo, hi = wilson(k_plus, n)
        pb, lob, hib = wilson(k_base, n)
        toks = [r.get("completion_tokens") or 0 for r in recs.values()]
        return {
            "suite": self.name, "n": n, "pass_plus": p, "pass_plus_ci": [lo, hi],
            "pass_base": pb, "pass_base_ci": [lob, hib],
            "gen_errors": sum(1 for r in recs.values() if r.get("gen_ok") is False),
            "harness_errors": sum(1 for r in recs.values() if r.get("error_kind") == "harness"),
            "truncated": sum(1 for r in recs.values() if r.get("truncated")),
            "mean_completion_tokens": round(sum(toks) / n, 1) if n else None,
        }

"""Layer 3 — fresh problems: LiveCodeBench code generation, problems dated after a cutoff (contamination control).

Prompt + code extraction = LCB's official OpenAI-chat path (lcb_runner/prompts/code_generation.py,
utils/extraction_utils.py @28fef95). Grading = LCB's official codegen_metrics in codequant/sandbox-lcb.
Data: livecodebench/code_generation_lite @0fe84c39 (release v5 + v6 files test5/test6.jsonl). The host only ever
json-parses those files; the pickled private tests are decoded inside the no-network sandbox.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .. import config
from ..fetch import download, hf_dataset_url
from ..sandbox import SandboxLimits, run_in_sandbox
from ..stats import wilson
from ..store import run_samples
from .base import RunContext, check_infra, gen_record

IMAGE = "codequant/sandbox-lcb:28fef95"
REPO, REV = "livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
FILES = {"test5.jsonl": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
         "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"}
SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
          "generate a correct Python program that matches the specification and passes all tests.")
WITH_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
                   "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
                   "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")
SCRIPTS = Path(__file__).resolve().parent.parent / "sandbox_scripts"
DIR = config.DATA / "lcb"
EVAL_LIMITS = SandboxLimits(cpus=8, memory="8g", pids=2048, work_size="1g")


def build_messages(p: dict) -> list[dict]:
    prompt = f"### Question:\n{p['question_content']}\n\n"
    if p.get("starter_code"):
        prompt += f"### Format: {WITH_STARTER}\n```python\n{p['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def extract_code(text: str) -> str:
    lines = (text or "").split("\n")
    idx = [i for i, ln in enumerate(lines) if "```" in ln]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1:idx[-1]])


def select_ids(problems: list[dict], *, start: str, n: int, seed: int) -> list[str]:
    pool = sorted(p["id"] for p in problems if p["contest_date"][:10] >= start)
    random.Random(seed).shuffle(pool)
    return pool[:n]


def fetch() -> None:
    for name, sha in FILES.items():
        download(hf_dataset_url(REPO, REV, name), DIR / "raw" / name, sha256=sha, progress=True)


def index() -> list[dict]:
    """Problem metadata only (no tests) -> data/lcb/problems.jsonl. JSON parsing only; the pickle field is skipped."""
    out_path = DIR / "problems.jsonl"
    if out_path.exists():
        return [json.loads(line) for line in out_path.read_text().splitlines()]
    keep = ("question_id", "question_title", "question_content", "platform", "contest_date", "starter_code", "difficulty")
    rows = []
    for name in FILES:
        with open(DIR / "raw" / name) as f:
            for line in f:
                r = json.loads(line)
                rows.append({"id": r["question_id"], **{k: r[k] for k in keep if k != "question_id"}})
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def decode_tests(ids: list[str]) -> None:
    tests_dir = DIR / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    missing = [i for i in ids if not (tests_dir / f"{i}.json").exists()]
    if not missing:
        return
    tmp = DIR / "decode.out.jsonl"
    r = run_in_sandbox(IMAGE, ["python", "lcb_decode.py"], files={"lcb_decode.py": (SCRIPTS / "lcb_decode.py").read_text(),
                       "ids.txt": "\n".join(missing)}, timeout_s=1800, limits=EVAL_LIMITS,
                       ro_mounts={str(DIR / "raw"): "/raw"}, stdout_path=str(tmp))
    if r.exit_code != 0:
        raise RuntimeError(f"LCB test decoding failed: {r.stderr[-1500:]}")
    for line in tmp.read_text().splitlines():
        d = json.loads(line)
        (tests_dir / f"{d['id']}.json").write_text(json.dumps(d))
    tmp.unlink()


class LCBSuite:
    name = "livecodebench"

    def run(self, ctx: RunContext) -> dict:
        cfg = ctx.suite_cfg
        start = (ctx.model_cfg.get("generation") or {}).get("lcb_start") or cfg.get("start_date", "2024-10-01")
        probs = {p["id"]: p for p in index()}
        ids = select_ids(list(probs.values()), start=start, n=int(cfg.get("n", 150)), seed=int(cfg.get("seed", 0)))
        if ctx.limit:
            ids = ids[:ctx.limit]
        decode_tests(ids)
        gens = run_samples(ctx.store(f"{self.name}.gen"), [probs[i] for i in ids], self._gen(ctx))
        store = ctx.store(self.name)
        done = store.load()
        pending = [i for i in ids if i not in done]
        if pending:
            lines = "".join(json.dumps({"id": i, "code": extract_code(gens[i].get("output", ""))}) + "\n" for i in pending)
            r = run_in_sandbox(IMAGE, ["python", "lcb_eval.py", str(cfg.get("eval_parallel", 8))],
                               files={"lcb_eval.py": (SCRIPTS / "lcb_eval.py").read_text(), "gens.jsonl": lines},
                               timeout_s=3600, limits=EVAL_LIMITS, ro_mounts={str(DIR / "tests"): "/tests"},
                               max_output=20_000_000)
            marker = next((ln for ln in r.stdout.splitlines() if ln.startswith("@@RESULT@@")), None)
            if r.exit_code != 0 or marker is None:
                raise RuntimeError(f"LCB evaluation failed (exit {r.exit_code}): {r.stderr[-2000:]}")
            res = json.loads(marker[len("@@RESULT@@"):])["results"]
            for i in pending:
                g, x = gens[i], res[i]
                store.append({"id": i, "passed": x["passed"], "n_tests": x["n_tests"], "n_passed": x["n_passed"],
                              "eval_error": x["error"], "difficulty": probs[i]["difficulty"],
                              "platform": probs[i]["platform"], "contest_date": probs[i]["contest_date"],
                              "solution": extract_code(g.get("output", ""))[:6000], "gen_ok": g.get("ok"),
                              "truncated": g.get("truncated"), "completion_tokens": g.get("completion_tokens")})
        recs = {i: r for i, r in store.load().items() if i in ids}
        k = sum(1 for r in recs.values() if r.get("passed"))
        p, lo, hi = wilson(k, len(recs))
        by_diff = {}
        for d in ("easy", "medium", "hard"):
            rs = [r for r in recs.values() if r.get("difficulty") == d]
            if rs:
                by_diff[d] = {"n": len(rs), "pass": round(sum(r["passed"] for r in rs) / len(rs), 4)}
        summary = {"suite": self.name, "n": len(recs), "pass_plus": p, "pass_plus_ci": [lo, hi], "by_difficulty": by_diff,
                   "window_start": start, "dataset_revision": REV, "max_tokens": ctx.max_tokens,
                   "gen_errors": sum(1 for r in recs.values() if r.get("gen_ok") is False),
                   "truncated": sum(1 for r in recs.values() if r.get("truncated"))}
        store.write_summary(summary)
        return summary

    @staticmethod
    def _gen(ctx: RunContext):
        def fn(p):
            c = ctx.client.chat(build_messages(p), max_tokens=ctx.max_tokens, **ctx.sampling)
            check_infra(c)
            return gen_record(c)
        return fn

"""Layer 4 — multi-language editing: Aider polyglot benchmark (225 Exercism exercises, 6 languages, 2 tries).

Runs Aider v0.86.0's own benchmark harness in its container (codequant/aider-polyglot), which joins ONLY the
internal lab network: it reaches llm:8080 and nothing else; toolchain caches were warmed at build time. Aider picks
--num-tests subsets with an unseeded shuffle, so the lab chooses a seeded, language-stratified subset itself and
passes exact exercise paths via --keywords (paired comparisons need identical exercises across variants).
"""
from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path

from .. import config
from ..stats import wilson
from ..store import AbortRun
from .base import RunContext

IMAGE = "codequant/aider-polyglot:7e0611e"
NETWORK = "codequant-lab_lab-internal"
SRC = config.LAB_DIR / "work" / "aider" / "polyglot-benchmark"
SUBSETS = {"bringup6": 1, "screen42": 7, "full": None}   # per-language count (None = all 225)


def all_exercises(root: Path = SRC) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.glob("*/exercises/practice/*") if p.is_dir())


def select(exercises: list[str], per_lang: int | None, seed: int = 0) -> list[str]:
    if per_lang is None:
        return list(exercises)
    by: dict[str, list[str]] = {}
    for e in exercises:
        by.setdefault(e.split("/")[0], []).append(e)
    rng = random.Random(seed)
    out = []
    for lang in sorted(by):
        xs = sorted(by[lang])
        # an exercise path must not be a substring of another (Aider's --keywords is a substring filter)
        xs = [x for x in xs if not any(x != y and x in y for y in exercises)]
        rng.shuffle(xs)
        out += sorted(xs[:per_lang])
    return out


def records_from_dir(run_dir: Path) -> dict[str, dict]:
    out = {}
    for f in run_dir.glob("*/exercises/practice/*/.aider.results.json"):
        r = json.loads(f.read_text())
        rel = str(f.parent.relative_to(run_dir))
        outs = r.get("tests_outcomes") or []
        out[rel] = {"id": rel, "passed": any(outs), "pass_1": bool(outs and outs[0]), "tries": len(outs),
                    "malformed": r.get("num_malformed_responses", 0), "error_outputs": r.get("num_error_outputs", 0),
                    "exhausted_context": r.get("num_exhausted_context_windows", 0), "test_timeouts": r.get("test_timeouts", 0),
                    "syntax_errors": r.get("syntax_errors", 0), "duration_s": r.get("duration"),
                    "completion_tokens": r.get("completion_tokens"), "edit_format": r.get("edit_format"),
                    "language": rel.split("/")[0]}
    return out


class AiderSuite:
    def __init__(self, subset: str):
        if subset not in SUBSETS:
            raise ValueError(f"unknown aider subset {subset!r}")
        self.subset = subset
        self.name = f"aider_{subset}"

    def run(self, ctx: RunContext) -> dict:
        ex = select(all_exercises(), SUBSETS[self.subset], seed=int(ctx.suite_cfg.get("seed", 0)))
        if ctx.limit:
            ex = ex[:ctx.limit]
        host = (ctx.store(self.name).dir / self.name).resolve()
        host.mkdir(parents=True, exist_ok=True)
        run_name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{ctx.model}__{ctx.variant}__{self.subset}")
        prior = list(host.glob(f"*--{run_name}"))
        edit_format = (ctx.model_cfg.get("generation") or {}).get("aider_edit_format", "whole")
        bench = ["python3", "./benchmark/benchmark.py", run_name, "--model", "openai/model", "--edit-format", edit_format,
                 "--threads", "1", "--tries", "2", "--exercises-dir", "polyglot-benchmark",
                 "--cont" if prior else "--new"]
        if SUBSETS[self.subset] is not None or ctx.limit:
            bench += ["--keywords", ",".join(ex)]
        # the image has python3 only; ownership is handed back to the host user even when the benchmark fails
        script = ("test -d /benchmarks/polyglot-benchmark || cp -r /opt/polyglot-benchmark /benchmarks/; "
                  + " ".join(f"'{a}'" for a in bench) + "; rc=$?; chown -R 1000:1000 /benchmarks; exit $rc")
        args = ["docker", "run", "--rm", "--network", NETWORK, "--memory", "12g", "--memory-swap", "12g", "--cpus", "6",
                "--pids-limit", "4096", "--security-opt", "no-new-privileges",
                "-e", "OPENAI_API_BASE=http://llm:8080/v1", "-e", f"OPENAI_API_KEY={config.api_key()}",
                "-v", f"{host}:/benchmarks", IMAGE, "bash", "-c", script]
        log = host / f"run-{run_name}.log"
        with open(log, "a") as lf:
            p = subprocess.run(args, stdout=lf, stderr=subprocess.STDOUT, timeout=max(3600, 900 * len(ex)))
        text = log.read_text(errors="replace")[-20000:]
        if "Connection refused" in text or "APIConnectionError" in text:
            raise AbortRun(f"model server unreachable during aider run (see {log})")
        run_dir = next(iter(host.glob(f"*--{run_name}")), None)
        recs = records_from_dir(run_dir) if run_dir else {}
        recs = {k: v for k, v in recs.items() if k in set(ex)}
        store = ctx.store(self.name)
        if store.samples_path.exists():
            store.samples_path.unlink()          # rebuilt from Aider's own result files every run (single source of truth)
        for r in recs.values():
            store.append(r)
        n = len(recs)
        k2 = sum(r["passed"] for r in recs.values())
        k1 = sum(r["pass_1"] for r in recs.values())
        p2, lo, hi = wilson(k2, n)
        by_lang = {}
        for r in recs.values():
            d = by_lang.setdefault(r["language"], [0, 0])
            d[0] += r["passed"]; d[1] += 1
        summary = {"suite": self.name, "n": n, "n_selected": len(ex), "exit_code": p.returncode,
                   "pass_plus": p2, "pass_plus_ci": [lo, hi], "pass_rate_1": k1 / n if n else None,
                   "well_formed_rate": (sum(1 for r in recs.values() if not r["malformed"]) / n) if n else None,
                   "by_language": {k: round(a / b, 3) for k, (a, b) in sorted(by_lang.items())},
                   "edit_format": edit_format, "aider": "v0.86.0", "exercises_commit": "7e0611e"}
        store.write_summary(summary)
        return summary

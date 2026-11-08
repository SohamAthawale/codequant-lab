"""Model-generated parts of the code-calibration corpus (plan §7.2), produced by the REFERENCE model and rendered with
its own chat template (llama-server /apply-template, so reasoning and tool calls use the model's real format).

  conversations  coding prompts built from snippets of the calibration repos (explain / test / refactor / review /
                 port / document), plus a fixed list of from-scratch tasks; answers are the model's own.
  agent          real agent episodes in the network-less sandbox: a bug is injected into more-itertools (and checked
                 to make the tests fail), then the model debugs it with the bash tool. Tool calls, failing test output,
                 tracebacks and diffs are all genuine.

Needs `lab serve MODEL REF` running. Resumable: finished items are kept in <gen dir>/<part>.jsonl, where the gen dir is
calib/parts (gpt-oss-20b, the first corpus) or calib/<model>/parts (every later model; see model_dirs).
  uv run python calib/gen_calib.py --model gpt-oss-20b [--n-conv 80] [--n-agent 28]
"""
from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from harness import config
from harness.agent import BASH_TOOL, run_agent
from harness.agent_env import AgentEnv
from harness.client import LLMClient

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "calib" / "parts"
SRC = ROOT / "work" / "calib-src"
AGENT_IMAGE = "codequant/sandbox-agent:3"
LEGACY_MODEL = "gpt-oss-20b"     # its corpus predates per-model dirs; its imatrix provenance points at calib/code.txt


def model_dirs(model: str) -> tuple[Path, Path]:
    """(generated-parts dir, output dir). Static parts (code/prose/agent_git) are shared in calib/parts."""
    if model == LEGACY_MODEL:
        return PARTS, ROOT / "calib"
    return ROOT / "calib" / model / "parts", ROOT / "calib" / model

TASKS = [
    "Explain what this {lang} code does, step by step, and point out edge cases it does or doesn't handle.",
    "Write thorough unit tests for this {lang} code, using the idiomatic test framework for the language.",
    "Refactor this {lang} code for readability without changing its behaviour. Show the new code and list the changes.",
    "Review this {lang} code as a senior engineer would in a pull request: bugs, risks, and concrete suggestions.",
    "Port this {lang} code to {other}, keeping the same behaviour, and note anything that doesn't translate directly.",
    "Add clear documentation comments to this {lang} code and explain any non-obvious decisions.",
]
OTHER = {"python": "Go", "typescript": "Python", "javascript": "TypeScript", "go": "Rust", "rust": "Go",
         "java": "Kotlin", "c": "Rust", "cpp": "C", "bash": "Python", "sql": "a Python script using sqlite3",
         "dockerfile": "a short explanation of each layer and a slimmer multi-stage variant"}
SCRATCH = [  # from-scratch tasks; written for this corpus (not taken from any benchmark)
    "Write a Go HTTP middleware that adds a request ID header, logs method, path, status and latency, and recovers from panics.",
    "In Rust, implement a thread-safe LRU cache with a fixed capacity and explain the ownership choices.",
    "Write a Bash script that rotates log files in a directory: keep the newest 7, gzip the rest, and support --dry-run.",
    "Design a PostgreSQL schema for a multi-tenant issue tracker (tenants, users, projects, issues, comments, labels) with indexes and constraints.",
    "Write a TypeScript function that deep-merges two JSON objects with arrays concatenated, with precise generic types.",
    "Implement a token-bucket rate limiter in Python with asyncio support and tests.",
    "Write a Dockerfile for a Python FastAPI service using a multi-stage build, a non-root user and a health check.",
    "Explain the difference between optimistic and pessimistic locking, with SQL examples of each.",
    "Write a GitHub Actions workflow that runs lint and tests on Python 3.10-3.13 and caches pip downloads.",
    "In Java, write a small immutable value class with a builder, equals/hashCode, and validation.",
    "Write a C function that parses a dotted IPv4 address string into a uint32_t with full error checking.",
    "Explain how git rebase --onto works with a concrete three-branch example.",
    "Write a Python CLI with argparse that walks a directory and reports duplicate files by content hash.",
    "Implement binary search on a rotated sorted array in Go and prove the loop invariant informally.",
    "Write a React hook in TypeScript that debounces a value and cancels on unmount.",
    "Explain what a Makefile's .PHONY does and write a Makefile for a C project with build, test and clean targets.",
    "Write a SQL query that finds, for each customer, their three most recent orders, and explain window functions used.",
    "In Rust, parse a simple INI file into a HashMap<String, HashMap<String, String>> with error reporting by line.",
    "Write a Python context manager that times a block and logs a warning if it exceeds a threshold.",
    "Explain the CAP theorem trade-offs for a shopping cart service and suggest a design.",
    "Write a Kubernetes Deployment and Service YAML for a stateless web app with readiness and liveness probes.",
    "Write a JavaScript function that retries a fetch with exponential backoff and jitter, honouring AbortSignal.",
    "In C++, implement a fixed-size ring buffer template with push, pop and iteration.",
    "Write a shell one-liner and then a readable script that finds the 10 largest files under a directory.",
]
BUGS = [  # (regex, replacement): small realistic slips; each is verified to fail the tests before use
    (r"(\s)<=(\s)", r"\1<\2"), (r"(\s)<(\s)", r"\1<=\2"), (r"(\s)>=(\s)", r"\1>\2"), (r" \+ 1\b", " + 2"),
    (r" - 1\b", " - 2"), (r"\bif not ", "if "), (r"\breturn True\b", "return False"), (r"\[1:\]", "[2:]"),
]


def render(base: str, key: str, messages: list[dict], tools: list | None = None) -> str:
    body = {"messages": messages}
    if tools:
        body["tools"] = tools
    r = httpx.post(f"{base}/apply-template", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=60)
    r.raise_for_status()
    return r.json()["prompt"]


def snippets(rng: random.Random, used: set[str], n: int) -> list[dict]:
    static = json.loads((PARTS / "static-manifest.json").read_text())
    pool = []
    for r in static["repos"]:
        d = SRC / r["repo"].replace("/", "__")
        cfg_ext = {"python": [".py"], "typescript": [".ts"], "javascript": [".js"], "go": [".go"], "rust": [".rs"],
                   "java": [".java"], "c": [".c"], "cpp": [".cpp", ".hpp"], "bash": [".sh"], "sql": [".sql"],
                   "dockerfile": ["Dockerfile"]}
        lang = next(x["lang"] for x in __import__("yaml").safe_load((ROOT / "calib/sources.yaml").read_text())["repos"]
                    if x["repo"] == r["repo"])
        for p in sorted(d.rglob("*")):
            if p.is_file() and ".git" not in p.parts and any(p.suffix == e or p.name == e for e in cfg_ext[lang]) \
                    and f"{r['repo']}/{p.relative_to(d)}" not in used and 400 < p.stat().st_size < 200_000:
                pool.append((r["repo"], lang, p))
    out = []
    rng.shuffle(pool)
    for repo, lang, p in pool:
        lines = p.read_text(errors="replace").splitlines()
        if len(lines) < 15:
            continue
        k = rng.randint(15, min(55, len(lines)))
        s = rng.randint(0, len(lines) - k)
        out.append({"repo": repo, "lang": lang, "path": str(p.relative_to(SRC)), "code": "\n".join(lines[s:s + k])})
        if len(out) >= n:
            break
    return out


def _is_json(s) -> bool:
    try:
        json.loads(s or "{}")
        return True
    except json.JSONDecodeError:
        return False


def load_done(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def gen_conversations(client: LLMClient, base: str, key: str, n: int, seed: int, gen: Path) -> None:
    path = gen / "conversations.jsonl"
    done = {d["id"] for d in load_done(path)}
    rng = random.Random(seed)
    used = {d["source"] + "/" + d["path"] for d in load_done(PARTS / "code.jsonl")}
    items = []
    for i, s in enumerate(snippets(rng, used, n - len(SCRATCH))):
        t = TASKS[i % len(TASKS)].format(lang=s["lang"], other=OTHER[s["lang"]])
        items.append({"id": f"snip-{i:03d}", "prompt": f"{t}\n\n```\n{s['code']}\n```", "source": s["path"]})
    items += [{"id": f"scratch-{i:03d}", "prompt": p, "source": "scratch"} for i, p in enumerate(SCRATCH)]

    def one(it: dict) -> dict | None:
        msgs = [{"role": "user", "content": it["prompt"]}]
        c = client.chat(msgs, max_tokens=8192, temperature=0.0)
        if not c.ok or c.truncated or not (c.content or "").strip():
            return None
        msgs.append({"role": "assistant", "content": c.content, "reasoning_content": c.reasoning or ""})
        return {"id": it["id"], "source": it["source"], "text": render(base, key, msgs),
                "completion_tokens": c.usage.get("completion_tokens")}

    todo = [it for it in items if it["id"] not in done]
    with open(path, "a") as f, ThreadPoolExecutor(1) as ex:
        for it, res in zip(todo, ex.map(one, todo)):
            if res:
                f.write(json.dumps(res) + "\n")
                f.flush()
            print(f"conv {it['id']}: {'ok' if res else 'skipped (error/truncated)'}", flush=True)


def repo_files() -> dict[str, str]:
    d = SRC / "more-itertools__more-itertools"
    files = {}
    for p in d.rglob("*"):
        rel = p.relative_to(d)
        if p.is_file() and ".git" not in rel.parts and (rel.parts[0] in ("more_itertools", "tests")
                                                         or rel.name in ("README.rst", "pyproject.toml")):
            files[f"repo/{rel}"] = p.read_text(errors="replace")
    return files


def gen_agent(client: LLMClient, base: str, key: str, n: int, seed: int, gen: Path) -> None:
    path = gen / "agent.jsonl"
    done = {d["id"] for d in load_done(path)}
    rng = random.Random(seed)
    files = repo_files()
    target = "repo/more_itertools/more.py"
    src_lines = files[target].splitlines(keepends=True)
    cands = [(i, b) for i, line in enumerate(src_lines) for b in BUGS
             if re.search(b[0], line) and not line.lstrip().startswith(("#", '"', "'")) and "def " not in line]
    rng.shuffle(cands)
    made = len(done)
    for k, (lineno, (pat, rep)) in enumerate(cands):
        if made >= n:
            break
        eid = f"bug-{lineno:05d}-{BUGS.index((pat, rep))}"
        if eid in done:
            continue
        mutated = list(src_lines)
        mutated[lineno] = re.sub(pat, rep, mutated[lineno], count=1)
        with AgentEnv(image=AGENT_IMAGE) as env:
            env.put_files({**files, target: "".join(mutated)})
            env.exec("cd repo && git init -q && git add -A && git -c user.name=dev -c user.email=dev@example.com "
                     "commit -qm 'import'", record=False)
            pre = env.exec("cd repo && python -m unittest -q tests.test_more 2>&1 | tail -3", record=False,
                           timeout_s=180)
            if "FAILED" not in pre.output:
                print(f"agent {eid}: mutation not caught by tests, skipped", flush=True)
                continue
            task = ("The unit tests in this repository (more-itertools) started failing after a recent change. "
                    "Run `python -m unittest tests.test_more`, find the bug in the library code, fix it with a "
                    "minimal change, and confirm the tests pass. Show `git diff` at the end.")
            ep = run_agent(client, env, task, max_steps=14, max_tokens=8192, cmd_timeout_s=180)
            post = env.exec("cd repo && python -m unittest -q tests.test_more 2>&1 | tail -1", record=False,
                            timeout_s=180)
        bad_args = [tc for m in ep.messages for tc in (m.get("tool_calls") or [])
                    if not _is_json((tc.get("function") or {}).get("arguments"))]
        if bad_args:  # a call cut off at max_tokens: skip the episode rather than repair the model's output
            print(f"agent {eid}: skipped (tool call with invalid JSON arguments)", flush=True)
            continue
        text = render(base, key, ep.messages, tools=[BASH_TOOL])
        rec = {"id": eid, "source": "more-itertools/more-itertools@v11.2.1 (injected bug)", "text": text,
               "steps": ep.steps, "stop": ep.stop_reason, "fixed": post.output.strip().endswith("OK")}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        made += 1
        print(f"agent {eid}: steps {ep.steps} {ep.stop_reason} fixed={rec['fixed']} chars={len(text)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-conv", type=int, default=80)
    ap.add_argument("--n-agent", type=int, default=28)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", choices=["conversations", "agent"])
    a = ap.parse_args()
    base, key = config.base_url().removesuffix("/v1"), config.api_key()
    client = LLMClient(config.base_url(), key)
    gen, _ = model_dirs(a.model)
    gen.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "conversations"):
        gen_conversations(client, base, key, a.n_conv, a.seed, gen)
    if a.only in (None, "agent"):
        gen_agent(client, base, key, a.n_agent, a.seed, gen)


if __name__ == "__main__":
    main()

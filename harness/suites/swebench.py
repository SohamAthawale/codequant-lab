"""Layer 5 — repo-level agentic: SWE-bench Verified via mini-swe-agent + the official swebench harness.

Per instance: mini-swe-agent (lab overlay: 50 steps, 30 min wall clock, no-network agent container) runs in a
subprocess with a scrubbed environment against llama-server; predictions accumulate in preds.json (resumable).
Then the swebench harness grades all new predictions in its own containers. Both read the SAME pinned local
dataset file. A "passed" record = resolved.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .. import config
from .. import swebench_data as sd
from ..store import AbortRun
from .base import RunContext


AGENT_TOOLS = {  # model-specific CLI tools mounted read-only into every instance container (generation.agent_tools)
    "apply_patch": {"apply_patch": "/usr/local/bin/apply_patch", "apply_patch.py": "/opt/apply_patch/apply_patch.py"},
}


def tools_overlay(tools: list[str]) -> Path:
    """mini-swe-agent overlay = the lab's run_args + read-only mounts of the tools (absolute host paths)."""
    import yaml
    unknown = set(tools) - set(AGENT_TOOLS)
    if unknown:
        raise ValueError(f"unknown agent_tools: {sorted(unknown)}")
    run_args = list(yaml.safe_load((config.CONFIGS / "mswea_lab.yaml").read_text())["environment"]["run_args"])
    src = config.LAB_DIR / "docker" / "sandbox" / "apply_patch"
    for t in sorted(tools):
        for name, dest in AGENT_TOOLS[t].items():
            run_args += ["-v", f"{src / name}:{dest}:ro"]
    out = config.LAB_DIR / "work" / "mswea" / f"tools-{'-'.join(sorted(tools))}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"environment": {"run_args": run_args}}))
    return out


def agent_cmd(iid: str, *, out_dir: Path, max_tokens: int, sampling: dict, request_defaults: dict | None,
              agent_format: str = "tools", agent_tools: list[str] | None = None) -> list[str]:
    """agent_format: "tools" (native tool calls; gpt-oss, Devstral) or "text" (```bash blocks parsed from the reply;
    models without reliable native tool calling, e.g. Qwen2.5-Coder). Fixed per model, identical across its variants."""
    if agent_format not in ("tools", "text"):
        raise ValueError("agent_format must be tools or text")
    base = "swebench.yaml" if agent_format == "tools" else "swebench_backticks.yaml"
    cmd = [sys.executable, "-m", "minisweagent.run.benchmarks.swebench",
           "--subset", str(sd.data_dir()), "--split", "test", "--filter", f"^{re.escape(iid)}$",
           "-o", str(out_dir), "-w", "1",
           "-c", base, "-c", str(config.CONFIGS / "mswea_lab.yaml"),
           "-c", f"model.model_kwargs.max_tokens={max_tokens}"]
    if agent_tools:
        cmd += ["-c", str(tools_overlay(agent_tools))]
    if agent_format == "text":
        cmd += ["-c", "model.model_class=litellm_textbased"]
    for k, v in sampling.items():
        cmd += ["-c", f"model.model_kwargs.{k}={v}"]
    for k, v in (request_defaults or {}).items():
        cmd += ["-c", f"model.model_kwargs.{k}={json.dumps(v) if isinstance(v, (dict, list)) else v}"]
    return cmd


def eval_cmd(ids: list[str], *, preds: Path, run_id: str, report_dir: Path, workers: int, timeout_s: int) -> list[str]:
    return [sys.executable, "-m", "swebench.harness.run_evaluation",
            "--dataset_name", str(sd.data_dir() / "test.jsonl"), "--split", "test",
            "--predictions_path", str(preds), "--instance_ids", *ids,
            "--max_workers", str(workers), "--run_id", run_id, "--timeout", str(timeout_s),
            "--report_dir", str(report_dir)]


def records_from_report(ids: list[str], report: dict, trajs: dict[str, dict], images: dict) -> dict[str, dict]:
    resolved, errors, empty = (set(report.get(k, [])) for k in ("resolved_ids", "error_ids", "empty_patch_ids"))
    out = {}
    for iid in ids:
        t = trajs.get(iid, {})
        out[iid] = {"id": iid, "passed": iid in resolved, "eval_error": iid in errors, "empty_patch": iid in empty,
                    "exit_status": t.get("exit_status"), "steps": t.get("api_calls"),
                    "patch_chars": t.get("patch_chars"), "agent_wall_s": t.get("agent_wall_s"),
                    "image_digest": (images.get(iid) or {}).get("digest")}
    return out


def _traj_info(out_dir: Path, iid: str) -> dict:
    p = out_dir / iid / f"{iid}.traj.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    info = d.get("info", {})
    return {"exit_status": info.get("exit_status"), "api_calls": (info.get("model_stats") or {}).get("api_calls"),
            "patch_chars": len(info.get("submission") or "")}


class SWEBenchSuite:
    def __init__(self, subset: str):
        self.subset = subset
        self.name = f"swebench_{subset}"

    def run(self, ctx: RunContext) -> dict:
        cfg = ctx.suite_cfg
        ids = sd.subset_ids(self.subset)
        if ctx.limit:
            ids = ids[:ctx.limit]
        store = ctx.store(self.name)
        out_dir = store.dir / self.name
        out_dir.mkdir(parents=True, exist_ok=True)
        images = sd.pull_images(ids)  # no-op when fetched; records digests
        done = store.load()
        pending = [i for i in ids if i not in done]
        preds_path = out_dir / "preds.json"
        gen = ctx.model_cfg.get("generation") or {}
        wall = 1800
        walls: dict[str, float] = {}
        for iid in pending:
            preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
            if iid in preds:
                continue
            t0 = time.monotonic()
            cmd = agent_cmd(iid, out_dir=out_dir, max_tokens=ctx.max_tokens, sampling=ctx.sampling,
                            request_defaults=gen.get("request_defaults"), agent_format=gen.get("agent_format", "tools"),
                            agent_tools=gen.get("agent_tools"))
            log = out_dir / f"{iid}.agent.log"
            with open(log, "w") as lf:
                try:
                    p = subprocess.run(cmd, env=sd.lab_env(), cwd=config.LAB_DIR, stdout=lf, stderr=subprocess.STDOUT,
                                       timeout=wall + 900)
                    rc = p.returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            walls[iid] = round(time.monotonic() - t0, 1)
            text = log.read_text(errors="replace")
            if "Connection refused" in text or "APIConnectionError" in text:
                raise AbortRun(f"{iid}: model server unreachable (see {log})")
            if rc not in (0,):
                # agent crashed before writing a prediction: record an empty one so it's graded as unresolved
                preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
                preds.setdefault(iid, {"model_name_or_path": "openai/model", "instance_id": iid, "model_patch": ""})
                preds_path.write_text(json.dumps(preds, indent=2))
        preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
        to_eval = [i for i in pending if i in preds]
        if to_eval:
            run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{ctx.model}__{ctx.variant}__{self.subset}__{int(time.time())}")
            report_dir = out_dir / "eval"
            subprocess.run(eval_cmd(to_eval, preds=preds_path, run_id=run_id, report_dir=report_dir,
                                    workers=int(cfg.get("eval_workers", 2)), timeout_s=int(cfg.get("eval_timeout_s", 1800))),
                           env=sd.lab_env(), cwd=out_dir, stdout=open(out_dir / f"eval-{run_id}.log", "w"),
                           stderr=subprocess.STDOUT, timeout=4 * 3600)
            report_file = report_dir / f"openai__model.{run_id}.json"
            if not report_file.exists():
                raise RuntimeError(f"swebench evaluation produced no report ({report_file}); see eval-{run_id}.log")
            report = json.loads(report_file.read_text())
            trajs = {i: _traj_info(out_dir, i) | {"agent_wall_s": walls.get(i)} for i in to_eval}
            for rec in records_from_report(to_eval, report, trajs, images).values():
                store.append(rec)
        recs = {i: r for i, r in store.load().items() if i in ids}
        summary = self.summarize(recs) | {"subset": self.subset, "dataset_revision": sd.REVISION,
                                          "overlay": (config.CONFIGS / "mswea_lab.yaml").read_text()}
        store.write_summary(summary)
        return summary

    def summarize(self, recs: dict[str, dict]) -> dict:
        from ..stats import wilson
        n = len(recs)
        k = sum(1 for r in recs.values() if r.get("passed"))
        p, lo, hi = wilson(k, n)
        statuses: dict[str, int] = {}
        for r in recs.values():
            statuses[str(r.get("exit_status"))] = statuses.get(str(r.get("exit_status")), 0) + 1
        return {"suite": self.name, "n": n, "resolved": k, "resolve_rate": p, "resolve_ci": [lo, hi],
                "exit_status": statuses, "empty_patches": sum(1 for r in recs.values() if r.get("empty_patch")),
                "eval_errors": sum(1 for r in recs.values() if r.get("eval_error")),
                "mean_steps": round(sum(r.get("steps") or 0 for r in recs.values()) / n, 1) if n else None}

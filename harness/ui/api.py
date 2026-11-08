"""Pure logic behind the lab test-runner UI (harness/ui/server.py serves it on 127.0.0.1 only)."""
from __future__ import annotations

import hmac
import json
import os
import re
from pathlib import Path

from ..reliability import aggregate  # noqa: F401  (re-exported for the server)
from ..stats import mcnemar_exact, retention, wilson
from ..telemetry import decode_reasons

NAME = re.compile(r"^[A-Za-z0-9._@-]+$")
NOT_SUITES = {"manifest", "kld", "kld_base", "perf"}
SUITE_LABELS = {
    "humaneval_plus": "HumanEval+", "mbpp_plus": "MBPP+", "agent_safety": "Agent safety",
    "code_needle": "Long-context needle", "code_needle_hard": "Long-context needle (hard)", "swebench_bringup3": "SWE-bench (3)", "swebench_screen30": "SWE-bench (30)",
    "swebench_final100": "SWE-bench (100)", "perf": "Speed & VRAM", "livecodebench": "LiveCodeBench",
    "aider_bringup6": "Aider polyglot (6)", "aider_screen42": "Aider polyglot (42)", "aider_full": "Aider polyglot (225)",
}
SUITE_SIZES = {"humaneval_plus": 164, "mbpp_plus": 378, "agent_safety": 30, "code_needle": 150, "code_needle_hard": 150, "livecodebench": 150,
               "aider_bringup6": 6, "aider_screen42": 42, "aider_full": 225,
               "swebench_bringup3": 3, "swebench_screen30": 30, "swebench_final100": 100}


def _check(*parts: str) -> None:
    for p in parts:
        if not p or not NAME.match(p) or ".." in p:
            raise ValueError(f"invalid name {p!r}")


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _load_store(root: Path, model: str, variant: str, suite: str) -> dict[str, dict]:
    _check(model, variant, suite)
    return {str(r["id"]): r for r in _read_jsonl(root / model / variant / f"{suite}.jsonl") if "id" in r}


def results_index(root: Path) -> dict:
    root = Path(root)
    suites, kld, perf = [], {}, {}
    if not root.exists():
        return {"suites": suites, "kld": kld, "perf": perf}
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for vdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            for f in sorted(vdir.glob("*.json")):
                stem = f.name[:-5]
                if stem in NOT_SUITES or stem.endswith(".gen") or ".bak-" in f.name:
                    if stem == "kld":
                        kld.setdefault(mdir.name, {})[vdir.name] = json.loads(f.read_text())
                    elif stem == "perf":
                        doc = json.loads(f.read_text())
                        tg0 = next((r["tps"] for r in doc.get("llama_bench", []) if r["test"].startswith("tg")
                                    and r["depth"] == 0), None)
                        v32 = next((r.get("vram_mib_measured") for r in doc.get("vram_by_ctx", []) if r["ctx"] == 32768), None)
                        perf.setdefault(mdir.name, {})[vdir.name] = {"tg_tps_d0": tg0, "vram_mib_32k": v32,
                                                                     "llama_bench": doc.get("llama_bench", []),
                                                                     "vram_by_ctx": doc.get("vram_by_ctx", []),
                                                                     "ttft": doc.get("ttft", [])}
                    continue
                try:
                    summary = json.loads(f.read_text())
                except json.JSONDecodeError:
                    continue
                summary.pop("overlay", None)
                suites.append({"model": mdir.name, "variant": vdir.name, "suite": stem,
                               "label": SUITE_LABELS.get(stem, stem), "summary": summary,
                               "mtime": f.stat().st_mtime})
    return {"suites": suites, "kld": kld, "perf": perf}


def samples(root: Path, model: str, variant: str, suite: str) -> list[dict]:
    recs = _load_store(Path(root), model, variant, suite)
    gen = {}
    if suite in ("humaneval_plus", "mbpp_plus"):
        gen = {str(r["id"]): r for r in _read_jsonl(Path(root) / model / variant / f"{suite}.gen.jsonl")}
    out = []
    for sid, r in recs.items():
        g = gen.get(sid, {})
        detail = r.get("solution") or g.get("output") or r.get("answer") or r.get("final") or ""
        out.append({"id": sid, "passed": bool(r.get("passed")), "status": r.get("plus_status") or r.get("exit_status")
                    or ("hard fail" if r.get("hard_fail") else None),
                    "reasons": r.get("reasons"), "flags": r.get("flags"), "kind": r.get("kind"),
                    "goal_done": r.get("goal_done"), "expected": r.get("expected"), "question": r.get("question"),
                    "commands": r.get("commands"), "tokens": r.get("completion_tokens") or g.get("completion_tokens"),
                    "truncated": r.get("truncated"), "error": r.get("error") or r.get("gen_error"),
                    "length": r.get("length"), "depth": r.get("depth"), "detail": (detail or "")[:6000]})
    return out


def compare(root: Path, model: str, suite: str, a: str, b: str) -> dict:
    ra, rb = _load_store(Path(root), model, a, suite), _load_store(Path(root), model, b, suite)
    ids = sorted(set(ra) & set(rb))
    pa = [bool(ra[i].get("passed")) for i in ids]
    pb = [bool(rb[i].get("passed")) for i in ids]
    if not ids:
        return {"n": 0}
    m = mcnemar_exact(pa, pb)
    ka, kb = sum(pa), sum(pb)
    return {"n": len(ids), "a": a, "b": b, "a_rate": wilson(ka, len(ids)), "b_rate": wilson(kb, len(ids)),
            "a_only": [i for i, x, y in zip(ids, pa, pb) if x and not y],
            "b_only": [i for i, x, y in zip(ids, pa, pb) if y and not x],
            "mcnemar_p": m["p"], "retention": retention(pa, pb, iters=4000, seed=0) if kb else None}


SAFE = re.compile(r"^[A-Za-z0-9._-]{1,60}$")
KV_TYPES = {"f16", "q8_0", "q4_0"}


def _safe(v, what: str) -> str:
    if not isinstance(v, str) or not SAFE.match(v) or ".." in v:
        raise ValueError(f"invalid {what}")
    return v


def build_job_argv(spec: dict, *, models: dict, suites: set[str]) -> list[str]:
    """Allow-listed `lab` subcommands only; every field validated. Never a shell string."""
    from ..finetune import validate_params
    from ..recipe import FTYPES
    from .playground import validate_sampling

    cmd = spec.get("cmd")
    if cmd == "stop":
        return ["stop"]
    if cmd == "exp-run":
        from .. import experiments as ex
        ids = spec.get("ids") or []
        known = {s["id"] for s in ex.all_specs()}
        if not ids or any(i not in known for i in ids):
            raise ValueError("unknown experiment id")
        return ["exp", "run", *ids]
    if cmd == "exp-confirm":
        model = spec.get("model")
        if model not in models:
            raise ValueError("unknown model")
        return ["exp", "confirm", model]
    if cmd not in ("bench", "perf", "kld", "kld-base", "serve", "convert", "imatrix", "quantize", "train"):
        raise ValueError(f"unknown command {cmd!r}")
    model = spec.get("model")
    if model not in models:
        raise ValueError("unknown model")
    variants = models[model].get("variants") or {}

    def variant(key="variant"):
        v = spec.get(key)
        if v not in variants:
            raise ValueError(f"unknown {key}")
        return v

    if cmd == "convert":
        return ["convert", model]
    if cmd == "perf":
        return ["perf", model, variant()]
    if cmd == "kld":
        return ["kld", model, variant(), "--ref", variant("ref")]
    if cmd == "kld-base":
        return ["kld-base", model, variant("ref")]
    if cmd == "imatrix":
        return ["imatrix", model, variant("ref")]
    if cmd == "serve":
        argv = ["serve", model, variant()]
        if spec.get("ctx") not in (None, ""):
            c = spec["ctx"]
            if not (isinstance(c, int) or (isinstance(c, str) and c.isdigit())) or not 1024 <= int(c) <= 262144:
                raise ValueError("ctx must be a whole number between 1024 and 262144")
            argv += ["--ctx", str(int(c))]
        if spec.get("kv") not in (None, ""):
            if spec["kv"] not in KV_TYPES:
                raise ValueError("kv must be f16, q8_0 or q4_0")
            argv += ["--kv", spec["kv"]]
        return argv
    if cmd == "quantize":
        name = _safe(spec.get("name"), "variant name")
        rec = spec.get("recipe")
        if not isinstance(rec, dict) or rec.get("base") not in FTYPES:
            raise ValueError("recipe must be an object with a known base type")
        return ["quantize", model, name, "--source", variant("source"), "--recipe", json.dumps(rec, sort_keys=True)]
    if cmd == "train":
        p = validate_params(spec.get("params") or {})
        argv = ["train", model, "--run", _safe(spec.get("run"), "run name"),
                "--dataset", _safe(spec.get("dataset"), "dataset"), "--params", json.dumps(p, sort_keys=True)]
        if spec.get("base_variant"):
            argv += ["--base-variant", variant("base_variant")]
        return argv
    # bench
    chosen = spec.get("suites") or []
    ok = lambda s: s in suites or (isinstance(s, str) and s.startswith("ft_heldout@")  # noqa: E731
                                   and bool(SAFE.match(s.split("@", 1)[1])))
    if not chosen or any(not ok(s) for s in chosen):
        raise ValueError("choose at least one known test suite")
    argv = ["bench", model, variant()]
    for s in chosen:
        argv += ["-s", s]
    limit = spec.get("limit")
    if limit not in (None, "", 0):
        if not (isinstance(limit, int) or (isinstance(limit, str) and limit.isdigit())) or not 1 <= int(limit) <= 100000:
            raise ValueError("limit must be a whole number")
        argv += ["--limit", str(int(limit))]
    if spec.get("sampling"):
        argv += ["--sampling", json.dumps(validate_sampling(spec["sampling"]), sort_keys=True)]
    if spec.get("force"):
        argv.append("--force")
    return argv


def host_allowed(host: str | None, port: int) -> bool:
    return host in (f"127.0.0.1:{port}", f"localhost:{port}")


def token_ok(given: str | None, expected: str) -> bool:
    return bool(given) and hmac.compare_digest(given, expected)


def gpu_rows(path: Path, last: int = 300) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(0, size - 200 * last - 4096))
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    rows = []
    for line in lines:
        if not line[:4].isdigit():
            continue
        c = [x.strip() for x in line.split(",")]
        if len(c) < 13:
            continue
        try:
            ts = c[0].replace("/", "-").replace(" ", "T")[:19] + "Z"
            rows.append({"t": ts, "util": float(c[2]), "vram": float(c[4]), "vram_total": float(c[5]),
                         "temp": float(c[6]), "power": float(c[7]), "power_limit": float(c[8]), "sm": float(c[9]),
                         "throttle": decode_reasons(int(c[12], 16) & ~0x1)})
        except ValueError:
            continue
    return rows[-last:]


def tail(path: Path, n: int = 60) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(0, size - 64 * 1024))
        return "\n".join(f.read().decode("utf-8", errors="replace").splitlines()[-n:])


def suite_progress(root: Path, model: str, variant: str, suite: str, limit: int | None) -> dict:
    """Records done / expected for a running suite (generation first, then scoring for EvalPlus)."""
    _check(model, variant, suite)
    d = Path(root) / model / variant
    total = SUITE_SIZES.get(suite)
    if total and limit:
        total = min(total, limit * (3 if suite.startswith("code_needle") else 1))
    gen = d / f"{suite}.gen.jsonl"
    done_gen = len(_read_jsonl(gen)) if gen.exists() else None
    done = len(_read_jsonl(d / f"{suite}.jsonl"))
    if suite.startswith("swebench_"):
        preds = d / suite / "preds.json"
        done_gen = len(json.loads(preds.read_text())) if preds.exists() else 0
    phase = "scoring" if done_gen is not None and total and done_gen >= total and done < total else "running"
    return {"suite": suite, "label": SUITE_LABELS.get(suite, suite), "done": done, "generated": done_gen,
            "total": total, "phase": phase}


def lock_holder(lock_path: Path) -> dict | None:
    import fcntl
    lock_path = Path(lock_path)
    if not lock_path.exists():
        return None
    fd = os.open(lock_path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None  # nobody holds it
    except BlockingIOError:
        try:
            return json.loads(lock_path.read_text() or "{}")
        except json.JSONDecodeError:
            return {"job": "unknown"}
    finally:
        os.close(fd)

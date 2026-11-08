"""Experiment engine for the Experiment Bench: specs in configs/experiments/<id>.yaml, results in
results/experiments/<id>.json (rebuilt from the per-variant result files every time; resumable).

A spec names a model + source, a hypothesis, and variants (explicit recipes, existing variants, or a generator):
  generator: sensitivity  -> one variant per (tensor group, level): that group at `level`, everything else at Q8_0.
                             The KLD of each, minus the all-Q8_0 baseline, is that group's measured sensitivity.
  generator: greedy       -> reads a sensitivity experiment and allocates types per group to hit each bpw budget,
                             spending bits where KLD falls most per bit (assumes per-group KLD contributions add).
Methods are scored against the UNIFORM FRONTIER (uniform-quant variants of the same model): kld_ratio =
variant KLD / uniform KLD interpolated at the same bits per weight. < 1 = better than uniform at equal size.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import time
from pathlib import Path

import yaml

from . import config, gguf_info
from .recipe import FTYPES, RULE_TYPES

SPECS = config.CONFIGS / "experiments"
OUT = config.RESULTS / "experiments"
ID = re.compile(r"^e\d{2}[a-z0-9-]{0,40}$")
VNAME = re.compile(r"^[A-Za-z0-9._-]{1,30}$")
MEASURES = {"kld", "kld_ood", "humaneval_plus", "mbpp_plus", "livecodebench", "perf"}
OOD_CORPUS = "data/heldout/ood-v0.txt"   # scripts/build_ood_corpus.py: 6 other projects, never used for calibration
GENERALIZES = 0.90                        # OOD ratio needed to count as a real (not open-book) improvement


def validate_spec(d: dict) -> dict:
    if not isinstance(d.get("id"), str) or not ID.match(d["id"]):
        raise ValueError("id must look like e01-short-name")
    for k in ("title", "model", "source", "hypothesis"):
        if not isinstance(d.get(k), str) or not d[k]:
            raise ValueError(f"spec needs {k}")
    variants = d.get("variants") or {}
    if not variants and not d.get("generator"):
        raise ValueError("spec needs variants or a generator")
    for name, rec in variants.items():
        if not VNAME.match(name):
            raise ValueError(f"bad variant name {name!r}")
        if not isinstance(rec, dict) or not (rec.get("use") or rec.get("base") in FTYPES):
            raise ValueError(f"variant {name}: needs a known base type or use: <existing variant>")
    meas = d.get("measure") or ["kld"]
    if any(m not in MEASURES for m in meas):
        raise ValueError(f"measure must be a subset of {sorted(MEASURES)}")
    return {**d, "measure": meas, "variants": variants}


def short(spec: dict) -> str:
    return spec["id"].split("-")[0]


def variant_name(spec: dict, v: str) -> str:
    rec = spec["variants"].get(v) or {}
    return rec["use"] if rec.get("use") else f"exp-{short(spec)}-{v}"


def frontier_kld(points: list[tuple[float, float]], bpw: float) -> float | None:
    pts = sorted((b, k) for b, k in points if k and k > 0)
    if len(pts) < 2 or not pts[0][0] <= bpw <= pts[-1][0]:
        return None
    for (b0, k0), (b1, k1) in zip(pts, pts[1:]):
        if b0 <= bpw <= b1:
            t = 0 if b1 == b0 else (bpw - b0) / (b1 - b0)
            return math.exp(math.log(k0) + t * (math.log(k1) - math.log(k0)))
    return None


def method_score(points: list[tuple[float, float]], *, bpw: float, kld: float) -> dict:
    f = frontier_kld(points, bpw)
    return {"frontier_kld": f, "kld_ratio": (kld / f) if f else None}


def greedy_allocate(groups: dict[str, int], sens: dict[str, dict[str, float]], bits: dict[str, float],
                    budget_bpw: float) -> dict[str, str]:
    """groups: params per group; sens[g][type]: KLD increase with only g at that type. Start every group at its
    lowest measured type; repeatedly apply the affordable upgrade with the best KLD-saved per extra bit."""
    total = sum(groups.values())
    alloc = {g: min(sens[g], key=lambda t: bits[t]) for g in groups}
    used = sum(groups[g] * bits[alloc[g]] for g in groups)
    budget = budget_bpw * total
    while True:
        best = None
        for g in groups:
            cur = alloc[g]
            for t, k in sens[g].items():
                extra = groups[g] * (bits[t] - bits[cur])
                gain = sens[g][cur] - k
                if extra <= 0 or gain <= 0 or used + extra > budget + 1e-9:
                    continue
                score = gain / extra
                if best is None or score > best[0]:
                    best = (score, g, t, extra)
        if not best:
            return alloc
        _, g, t, extra = best
        alloc[g], used = t, used + extra


# ---------------------------------------------------------------------------------------------- generators ------
def _inventory(model: str, source: str) -> dict:
    from .ui.exp_api import all_variants
    return gguf_info.read_gguf(config.MODELS / all_variants(model)[source]["file"])


def expand(spec: dict) -> dict[str, dict]:
    """Explicit variants plus whatever the generator produces (deterministic)."""
    out = dict(spec["variants"])
    gen = spec.get("generator") or {}
    if gen.get("type") == "sensitivity":
        inv = _inventory(spec["model"], spec["source"])
        groups = sorted({t["group"] for t in inv["tensors"] if t["quantizable"]})
        for g in gen.get("groups") or groups:
            for lv in gen["levels"]:
                rec = {"base": "Q8_0"}
                if g == "token_embd":
                    rec["token_embd"] = lv
                elif g == "output":
                    rec["output"] = lv
                else:
                    rec["groups"] = {g: lv}
                if gen.get("imatrix"):
                    rec["imatrix"] = gen["imatrix"]
                out[f"s-{g}-{lv}"] = rec
        out.setdefault("s-baseline", {"base": "Q8_0"})
    elif gen.get("type") == "greedy":
        sens_spec = load_spec(gen["from"])
        res = summarize(sens_spec, write=False)
        if res["status"] != "done":
            return out          # allocations come only from a COMPLETE sensitivity sweep
        base_kld = res["variants"].get("s-baseline", {}).get("kld_mean") or 0.0
        sens: dict[str, dict[str, float]] = {}
        for v, r in res["variants"].items():
            m = re.match(r"^s-(.+)-([a-z0-9_K]+)$", v)
            if m and r.get("kld_mean") is not None:
                sens.setdefault(m.group(1), {})[m.group(2)] = max(0.0, r["kld_mean"] - base_kld)
        for g in sens:
            sens[g]["q8_0"] = 0.0
        inv = _inventory(spec["model"], spec["source"])
        params: dict[str, int] = {}
        for t in inv["tensors"]:
            if t["quantizable"] and t["group"] in sens:
                params[t["group"]] = params.get(t["group"], 0) + t["n"]
        bits = {t: gguf_info.bits_per_weight(t) for t in RULE_TYPES}
        for budget in gen["budgets"]:
            alloc = greedy_allocate({g: params[g] for g in sens}, sens, bits, budget)
            rec = {"base": gen.get("base", "Q4_K_M"), "groups": {}}
            for g, t in alloc.items():
                if g == "token_embd":
                    rec["token_embd"] = t
                elif g == "output":
                    rec["output"] = t
                else:
                    rec["groups"][g] = t
            if gen.get("imatrix"):
                rec["imatrix"] = gen["imatrix"]
            out[f"g{str(budget).replace('.', 'p')}"] = rec
    return out


# ---------------------------------------------------------------------------------------------- run / summarize ---
def load_spec(eid: str) -> dict:
    if not ID.match(eid):
        raise ValueError("bad experiment id")
    return validate_spec(yaml.safe_load((SPECS / f"{eid}.yaml").read_text()))


def all_specs() -> list[dict]:
    return [validate_spec(yaml.safe_load(p.read_text())) for p in sorted(SPECS.glob("e*.yaml"))]


def _lab(*args: str, log) -> int:
    log.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} lab {' '.join(args)}\n")
    log.flush()
    import os
    p = subprocess.run(["uv", "run", "lab", *args], cwd=config.LAB_DIR, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "LAB_GPU_WAIT": "1"})   # queue behind other GPU jobs instead of failing
    log.write(f"=== exit {p.returncode}\n")
    log.flush()
    return p.returncode


def run(spec: dict, *, ref: str | None = None) -> dict:
    from .ui.exp_api import all_variants, models_info
    model = spec["model"]
    ref = ref or spec.get("ref") or next((m["reference"] for m in models_info() if m["model"] == model), "BF16")
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"{spec['id']}.log", "a")
    existing = all_variants(model)
    for v, rec in expand(spec).items():
        name = variant_name({**spec, "variants": {**spec["variants"], v: rec}}, v)
        if not rec.get("use") and name not in existing:
            _lab("quantize", model, name.removeprefix("exp-"), "--source", spec["source"], "--recipe",
                 json.dumps(rec, sort_keys=True), log=log)
        if "kld" in spec["measure"] and not (config.RESULTS / model / name / "kld.json").exists():
            _lab("kld", model, name, "--ref", ref, log=log)
        if "kld_ood" in spec["measure"] and not (config.RESULTS / model / name / "kld-ood.json").exists():
            if not (config.RESULTS / model / ref / "kld_base-ood.json").exists():
                _lab("kld-base", model, ref, "--corpus", OOD_CORPUS, "--tag", "ood", log=log)
            _lab("kld", model, name, "--ref", ref, "--corpus", OOD_CORPUS, "--tag", "ood", log=log)
        suites = [m for m in spec["measure"] if m not in ("kld", "kld_ood", "perf")]
        if suites:
            args = ["bench", model, name]
            for s in suites:
                args += ["-s", s]
            if spec.get("limit"):
                args += ["--limit", str(spec["limit"])]
            _lab(*args, log=log)
        if "perf" in spec["measure"] and not (config.RESULTS / model / name / "perf.json").exists():
            _lab("perf", model, name, log=log)
        summarize(spec)           # results appear in the bench as each variant finishes
    return summarize(spec)


def _n_params(model: str, source: str) -> int:
    return sum(t["n"] for t in _inventory(model, source)["tensors"])


def frontier_points(model: str, key: str = "kld_mean") -> list[tuple[float, float]]:
    pts = []
    for p in OUT.glob("e*.json"):
        r = json.loads(p.read_text())
        if r.get("model") == model and r.get("frontier"):
            pts += [(v["bpw"], v[key]) for v in r["variants"].values() if v.get("bpw") and v.get(key)]
    return pts


def summarize(spec: dict, write: bool = True) -> dict:
    from .ui.exp_api import all_variants
    model = spec["model"]
    vs = all_variants(model)
    n = _n_params(model, spec["source"])
    rows = {}
    for v, rec in expand(spec).items():
        name = variant_name({**spec, "variants": {**spec["variants"], v: rec}}, v)
        row = {"variant": name, "recipe": rec, "built": name in vs}
        if name in vs:
            b = (config.MODELS / vs[name]["file"]).stat().st_size
            row.update(bytes=b, bpw=round(b * 8 / n, 4))
        k = config.RESULTS / model / name / "kld.json"
        if k.exists():
            kd = json.loads(k.read_text())
            row.update(kld_mean=kd["kld_mean"], kld_p99=kd["kld_p99"], same_top_p=kd["same_top_p"], kld_ref=kd.get("ref"))
        k = config.RESULTS / model / name / "kld-ood.json"
        if k.exists():
            kd = json.loads(k.read_text())
            row.update(kld_ood_mean=kd["kld_mean"], kld_ood_p99=kd["kld_p99"], same_top_ood=kd["same_top_p"])
        for s in ("humaneval_plus", "mbpp_plus", "livecodebench"):
            f = config.RESULTS / model / name / f"{s}.json"
            if f.exists():
                sm = json.loads(f.read_text())
                row[s] = {"pass": sm.get("pass_plus"), "n": sm.get("n"), "ci": sm.get("pass_plus_ci")}
        rows[v] = row
    if not rows and spec.get("generator", {}).get("type") == "greedy":
        return {"id": spec["id"], "title": spec["title"], "model": model, "source": spec["source"],
                "hypothesis": spec["hypothesis"], "frontier": False, "measure": spec["measure"],
                "conclusion": spec.get("conclusion"), "status": f"waiting for {spec['generator']['from']}",
                "variants": {}, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = {"id": spec["id"], "title": spec["title"], "model": model, "source": spec["source"],
           "hypothesis": spec["hypothesis"], "frontier": bool(spec.get("frontier")), "measure": spec["measure"],
           "conclusion": spec.get("conclusion"), "status": "done" if all(r["built"] and ("kld" not in spec["measure"]
           or r.get("kld_mean") is not None) for r in rows.values()) else "running", "variants": rows,
           "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not out["frontier"]:
        pts, pts_ood = frontier_points(model), frontier_points(model, "kld_ood_mean")
        for r in rows.values():
            if r.get("bpw") and r.get("kld_mean"):
                r.update(method_score(pts, bpw=r["bpw"], kld=r["kld_mean"]))
            if r.get("bpw") and r.get("kld_ood_mean"):
                r["kld_ood_ratio"] = method_score(pts_ood, bpw=r["bpw"], kld=r["kld_ood_mean"])["kld_ratio"]
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{spec['id']}.json").write_text(json.dumps(out, indent=1))
    return out


def leaderboard(model: str) -> list[dict]:
    """Ranked by distance below the uniform frontier on the OUT-OF-DOMAIN corpus when measured (the in-domain
    corpus shares a source project with the calibration text, so in-domain wins can be open-book)."""
    pts, pts_ood = frontier_points(model), frontier_points(model, "kld_ood_mean")
    rows = []
    for p in sorted(OUT.glob("e*.json")):
        r = json.loads(p.read_text())
        if r.get("model") != model:
            continue
        for v, x in r["variants"].items():
            if x.get("bpw") and x.get("kld_mean") is not None and not v.startswith("s-"):
                ood = method_score(pts_ood, bpw=x["bpw"], kld=x["kld_ood_mean"])["kld_ratio"] if x.get("kld_ood_mean") else None
                rows.append({"experiment": r["id"], "title": r["title"], "name": v, "variant": x["variant"], "bpw": x["bpw"],
                             "kld_mean": x["kld_mean"], "same_top_p": x.get("same_top_p"), "frontier": r["frontier"],
                             "kld_ood_mean": x.get("kld_ood_mean"), "kld_ood_ratio": ood,
                             "generalizes": None if ood is None else ood < GENERALIZES,
                             **method_score(pts, bpw=x["bpw"], kld=x["kld_mean"]),
                             "humaneval_plus": (x.get("humaneval_plus") or {}).get("pass"),
                             "mbpp_plus": (x.get("mbpp_plus") or {}).get("pass")})
    cf = OUT / f"confirm-{model}.json"
    verdicts = {c["variant"]: c for c in json.loads(cf.read_text())["candidates"]} if cf.exists() else {}
    for r in rows:
        if r["variant"] in verdicts:
            r["confirmation"] = {k: verdicts[r["variant"]].get(k) for k in ("verdict", "baseline", "retention", "lo", "hi",
                                                                              "mcnemar_p", "n", "cand_pass", "base_pass")}
    key = lambda r: (r["kld_ood_ratio"] if r["kld_ood_ratio"] is not None else r["kld_ratio"])  # noqa: E731
    return sorted(rows, key=lambda r: (key(r) is None, key(r) or 0, r["bpw"]))


# ---------------------------------------------------------------------------------------------- confirmation -----
CONFIRM_SUITES = ("humaneval_plus", "mbpp_plus")
RETENTION_FLOOR = 0.97   # plan §1: keep >= 97% of the reference score


def confirm_verdict(cand: list[bool], base: list[bool]) -> dict:
    """Paired benchmark verdict for a KLD-shortlisted variant vs its size-matched uniform baseline."""
    from .stats import mcnemar_exact, retention
    m = mcnemar_exact(cand, base)
    r = retention(cand, base, iters=4000, seed=0) if any(base) else {"retention": None, "lo": None, "hi": None}
    c, b = sum(cand) / len(cand), sum(base) / len(base)
    if m["p"] < 0.05 and c < b:
        verdict = "rejected"
    elif m["p"] < 0.05 and c > b:
        verdict = "better"
    elif r["lo"] is not None and r["lo"] >= RETENTION_FLOOR:
        verdict = "confirmed"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "n": len(cand), "cand_pass": c, "base_pass": b, "mcnemar_p": m["p"],
            "retention": r["retention"], "lo": r["lo"], "hi": r["hi"]}


def nearest_baseline(frontier_rows: list[dict], bpw: float) -> dict:
    return min(frontier_rows, key=lambda r: abs(r["bpw"] - bpw))


def _passes(model: str, variant: str) -> dict[str, bool]:
    out = {}
    for s in CONFIRM_SUITES:
        p = config.RESULTS / model / variant / f"{s}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                    out[f"{s}:{r['id']}"] = bool(r.get("passed"))
                except (json.JSONDecodeError, KeyError):
                    pass
    return out


def confirm(model: str, top: int = 3, *, run_benches: bool = True) -> dict:
    lb = leaderboard(model)
    frontier = [r for r in lb if r["frontier"]]
    pool = [r for r in lb if not r["frontier"]]
    cands = [r for r in pool if r.get("generalizes")][:top] or pool[:top]
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"confirm-{model}.log", "a")
    rows = []
    for c in cands:
        base = nearest_baseline(frontier, c["bpw"])
        if run_benches:
            for v in (base["variant"], c["variant"]):
                args = ["bench", model, v]
                for s in CONFIRM_SUITES:
                    args += ["-s", s]
                _lab(*args, log=log)
        pc, pb = _passes(model, c["variant"]), _passes(model, base["variant"])
        ids = sorted(set(pc) & set(pb))
        row = {"variant": c["variant"], "experiment": c["experiment"], "bpw": c["bpw"], "kld_ood_ratio": c.get("kld_ood_ratio"),
               "kld_ratio": c.get("kld_ratio"), "baseline": base["variant"], "baseline_bpw": base["bpw"]}
        row.update(confirm_verdict([pc[i] for i in ids], [pb[i] for i in ids]) if ids else {"verdict": "not tested"})
        rows.append(row)
    pending = [sp["id"] for sp in all_specs() if sp["model"] == model and summarize(sp, write=False)["status"] != "done"]
    doc = {"model": model, "suites": list(CONFIRM_SUITES), "retention_floor": RETENTION_FLOOR, "candidates": rows,
           "partial": bool(pending), "pending_experiments": pending,
           "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / f"confirm-{model}.json").write_text(json.dumps(doc, indent=1))
    return doc

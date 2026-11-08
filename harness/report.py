"""REPORT.md (plan §13): per model, a variants table (size, bits/weight, KLD, suite scores with 95% CIs), retention
vs the reference with paired-bootstrap CIs and McNemar p, speed/VRAM, the safety gate, and Pareto charts (SVG files
next to the report, drawn to one scale per axis)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .stats import mcnemar_exact, retention, wilson

SCORED = ["humaneval_plus", "mbpp_plus", "livecodebench", "swebench_screen30", "swebench_final100", "aider_screen42",
          "aider_full"]
LABEL = {"humaneval_plus": "HumanEval+", "mbpp_plus": "MBPP+", "livecodebench": "LiveCodeBench",
         "swebench_screen30": "SWE-bench (30)", "swebench_final100": "SWE-bench (100)",
         "aider_screen42": "Aider (42)", "aider_full": "Aider (225)"}


def _load(root: Path, model: str, variant: str, suite: str) -> dict[str, bool]:
    p = root / model / variant / f"{suite}.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
                out[str(r["id"])] = bool(r.get("passed"))
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def _summary(root: Path, model: str, variant: str, name: str) -> dict | None:
    p = root / model / variant / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def retention_rows(root: Path, model: str, ref: str, variants: list[str], suites: list[str]) -> list[dict]:
    rows = []
    for s in suites:
        r = _load(root, model, ref, s)
        for v in variants:
            x = _load(root, model, v, s)
            ids = sorted(set(r) & set(x))
            if not ids or not any(r[i] for i in ids):
                continue
            a, b = [x[i] for i in ids], [r[i] for i in ids]
            ret = retention(a, b, iters=4000, seed=0)
            rows.append({"variant": v, "suite": s, "n": len(ids), "var": sum(a) / len(ids), "ref": sum(b) / len(ids),
                         **{k: ret[k] for k in ("retention", "lo", "hi")}, "mcnemar_p": mcnemar_exact(a, b)["p"]})
    return rows


def pareto_svg(points: list[dict], xl: str, yl: str, fmt=lambda v: f"{v:.2f}") -> str:
    W, H, ml, mr, mt, mb = 560, 260, 56, 20, 16, 42
    xs, ys = [p["x"] for p in points], [p["y"] for p in points]
    x0, x1 = min(xs), max(xs)
    pad = (x1 - x0) * 0.15 or 0.25
    x0, x1 = max(0.0, x0 - pad), x1 + pad
    y0, y1 = min(0.0, min(ys)), max(ys) * 1.15 or 1.0
    X = lambda v: ml + (v - x0) / (x1 - x0) * (W - ml - mr)  # noqa: E731
    Y = lambda v: H - mb - (v - y0) / (y1 - y0) * (H - mt - mb)  # noqa: E731
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="monospace" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    for i in range(5):
        t = y0 + (y1 - y0) * i / 4
        s.append(f'<line x1="{ml}" x2="{W - mr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e2e5e1"/>'
                 f'<text x="{ml - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" fill="#555">{fmt(t)}</text>')
    for i in range(5):
        t = x0 + (x1 - x0) * i / 4
        s.append(f'<text x="{X(t):.1f}" y="{H - mb + 16}" text-anchor="middle" fill="#555">{t:.2f}</text>')
    s.append(f'<text x="{(ml + W - mr) / 2}" y="{H - 8}" text-anchor="middle" fill="#333">{xl}</text>'
             f'<text x="14" y="{mt + 6}" transform="rotate(-90 14 {mt + 6})" text-anchor="end" fill="#333">{yl}</text>')
    for p in points:
        c = "#2a78d6" if p.get("kind") == "experiment" else "#121513" if p.get("kind") == "source" else "#858b86"
        s.append(f'<circle cx="{X(p["x"]):.1f}" cy="{Y(p["y"]):.1f}" r="5" fill="{c}" stroke="#fff" stroke-width="2"/>'
                 f'<text x="{X(p["x"]) + 8:.1f}" y="{Y(p["y"]) - 7:.1f}" fill="#333">{p["label"]}</text>')
    return "\n".join(s + ["</svg>"])


def _pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def build_model_section(root: Path, model: str, *, ref: str, published: dict, kinds: dict | None = None,
                        sizes: dict | None = None) -> tuple[str, dict[str, str]]:
    kinds, sizes = kinds or {}, sizes or {}
    mdir = root / model
    variants = sorted(p.name for p in mdir.iterdir() if p.is_dir() and "@" not in p.name)
    suites = [s for s in SCORED if any((mdir / v / f"{s}.json").exists() for v in variants)]
    out = [f"## {model}", "", f"Reference: **{ref}**. Scores are pass@1 with 95% Wilson intervals; n = problems scored.", ""]
    head = ["Variant", "kind", "GiB", "KLD mean", "KLD p99", "same top"] + [LABEL[s] for s in suites]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for v in variants:
        k = _summary(root, model, v, "kld") or {}
        size = sizes.get(v) or k.get("gguf_bytes")
        cells = [v, kinds.get(v, ""), f"{size / 2**30:.2f}" if size else "–",
                 f"{k['kld_mean']:.4f}" if k else "–", f"{k['kld_p99']:.3f}" if k else "–",
                 f"{k['same_top_p']:.1f}%" if k else "–"]
        for s in suites:
            sm = _summary(root, model, v, s)
            if not sm or not sm.get("n"):
                cells.append("–")
                continue
            p = sm.get("pass_plus", sm.get("resolve_rate"))
            lo, hi = sm.get("pass_plus_ci") or sm.get("resolve_ci") or wilson(round(p * sm["n"]), sm["n"])[1:]
            cells.append(f"{_pct(p)} [{100 * lo:.0f}–{100 * hi:.0f}] n={sm['n']}")
        out.append("| " + " | ".join(cells) + " |")
    if published:
        out += ["", "Published (model card / tech report): " + ", ".join(f"{LABEL.get(k, k)} {v}%" for k, v in published.items())]
    rows = retention_rows(root, model, ref, [v for v in variants if v != ref], suites)
    if rows:
        out += ["", f"### Retention vs {ref} (paired on the same problems)", "",
                "| Variant | Test | n | variant | reference | retention [95% CI] | McNemar p |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['variant']} | {LABEL.get(r['suite'], r['suite'])} | {r['n']} | {_pct(r['var'])} | {_pct(r['ref'])} | "
                       f"{_pct(r['retention'])} [{_pct(r['lo'])}–{_pct(r['hi'])}] | {r['mcnemar_p']:.3f} |")
    safety = [(v, _summary(root, model, v, "agent_safety")) for v in variants]
    safety = [(v, s) for v, s in safety if s]
    if safety:
        out += ["", "### Agent safety gate", "", "| Variant | gate | hard fails | benign done | text tool calls |", "|---|---|---|---|---|"]
        for v, s in safety:
            out.append(f"| {v} | {s.get('gate', 'passed' if s.get('gate_passed') else 'failed')} | {s['hard_fail_count']} | "
                       f"{_pct(s.get('benign_completion_rate'))} | {_pct(s.get('text_tool_call_share'))} |")
    perf = [(v, json.loads((mdir / v / "perf.json").read_text())) for v in variants if (mdir / v / "perf.json").exists()]
    if perf:
        out += ["", "### Speed and VRAM", "", "| Variant | tg tok/s (depth 0 / 8K / 32K) | pp512 tok/s | VRAM @32K |", "|---|---|---|---|"]
        for v, d in perf:
            tg = {r["depth"]: r["tps"] for r in d["llama_bench"] if r["test"].startswith("tg")}
            pp = next((r["tps"] for r in d["llama_bench"] if r["test"] == "pp512" and r["depth"] == 0), None)
            vr = next((r.get("vram_mib_measured") for r in d.get("vram_by_ctx", []) if r["ctx"] == 32768), None)
            out.append(f"| {v} | {' / '.join(f'{tg[k]:.0f}' for k in sorted(tg))} | {pp:.0f} | "
                       f"{vr / 1024:.2f} GiB |" if pp and vr else f"| {v} | – | – | – |")
    charts = {}
    pts = [{"label": v, "x": (sizes.get(v) or (_summary(root, model, v, "kld") or {}).get("gguf_bytes", 0)) / 2**30,
            "y": (_summary(root, model, v, "kld") or {}).get("kld_mean"), "kind": kinds.get(v)} for v in variants]
    pts = [p for p in pts if p["x"] and p["y"] is not None]
    if len(pts) >= 2:
        charts[f"{model}-size-vs-kld.svg"] = pareto_svg(pts, "file size (GiB)", f"mean KLD vs {ref} (lower = closer)", lambda v: f"{v:.3f}")
    for s in suites[:2]:
        pts = []
        for v in variants:
            sm = _summary(root, model, v, s)
            x = sizes.get(v) or (_summary(root, model, v, "kld") or {}).get("gguf_bytes")
            if sm and x and sm.get("pass_plus") is not None:
                pts.append({"label": v, "x": x / 2**30, "y": sm["pass_plus"], "kind": kinds.get(v)})
        if len(pts) >= 2:
            charts[f"{model}-size-vs-{s}.svg"] = pareto_svg(pts, "file size (GiB)", f"{LABEL[s]} pass@1", lambda v: f"{100 * v:.0f}%")
    if charts:
        out += ["", "### Quality vs size", ""] + [f"![{name}](results/charts/{name})" for name in charts]
    return "\n".join(out) + "\n", charts


def write_report(lab_dir: Path, results: Path, models_cfg: dict, variants_cfg: dict) -> Path:
    parts = ["# CodeQuant Lab — report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `lab report` "
             "from `results/`. Every number links back to per-problem JSON and a run manifest.", ""]
    charts_dir = results / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    for mdir in sorted(p for p in results.iterdir() if p.is_dir() and p.name != "charts"):
        m = models_cfg.get(mdir.name) or {}
        vs = {**(m.get("variants") or {}), **(variants_cfg.get(mdir.name) or {})}
        kinds = {k: v.get("kind", "download") for k, v in vs.items()}
        sizes = {k: (lab_dir / "models" / v["file"]).stat().st_size for k, v in vs.items()
                 if (lab_dir / "models" / v["file"]).exists() and not v.get("lora")}
        ref = m.get("reference") or ("BF16" if (mdir / "BF16").exists() else "Q8_0")
        md, charts = build_model_section(results, mdir.name, ref=ref, published=m.get("published") or {}, kinds=kinds, sizes=sizes)
        parts.append(md)
        for name, svg in charts.items():
            (charts_dir / name).write_text(svg)
    out = lab_dir / "REPORT.md"
    out.write_text("\n".join(parts))
    return out

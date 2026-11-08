"""REPORT.md generation: per-model tables, retention vs REF with CIs, paired selective-vs-uniform, Pareto SVG."""
import json

from harness.report import build_model_section, pareto_svg, retention_rows


def _put(root, model, variant, suite, passed, summary=None):
    d = root / model / variant
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{suite}.jsonl").write_text("".join(json.dumps({"id": str(i), "passed": p}) + "\n" for i, p in enumerate(passed)))
    n = len(passed)
    (d / f"{suite}.json").write_text(json.dumps(summary or {"suite": suite, "n": n, "pass_plus": sum(passed) / n,
                                                           "pass_plus_ci": [0, 1]}))


def test_retention_rows(tmp_path):
    ref = [True] * 8 + [False] * 2
    var = [True] * 7 + [False] * 3
    _put(tmp_path, "m", "REF", "humaneval_plus", ref)
    _put(tmp_path, "m", "V", "humaneval_plus", var)
    rows = retention_rows(tmp_path, "m", "REF", ["V"], ["humaneval_plus"])
    r = rows[0]
    assert r["variant"] == "V" and r["suite"] == "humaneval_plus"
    assert abs(r["retention"] - 7 / 8) < 1e-9 and r["lo"] <= r["retention"] <= r["hi"]
    assert r["n"] == 10 and 0 <= r["mcnemar_p"] <= 1


def test_pareto_svg_scales_and_labels():
    svg = pareto_svg([{"label": "U4", "x": 1.0, "y": 0.6}, {"label": "S4", "x": 1.02, "y": 0.64}], "GiB", "pass")
    assert svg.startswith("<svg") and "U4" in svg and "S4" in svg and svg.count("<circle") == 2


def test_model_section_renders_markdown(tmp_path):
    _put(tmp_path, "m", "REF", "humaneval_plus", [True, True, False])
    _put(tmp_path, "m", "V", "humaneval_plus", [True, False, False])
    (tmp_path / "m" / "V" / "kld.json").write_text(json.dumps({"kld_mean": 0.01, "kld_p99": 0.1, "same_top_p": 96.0,
                                                               "ppl_ratio": 1.01, "gguf_bytes": 2**30}))
    md, charts = build_model_section(tmp_path, "m", ref="REF", published={})
    assert "## m" in md and "| V |" in md and "humaneval_plus" in md.lower() or "HumanEval+" in md
    assert "KLD" in md and "retention" in md.lower()

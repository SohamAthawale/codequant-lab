"""Lab control panel API: results index, drill-down, paired compare, job allow-list, request guards."""
import json

import pytest

from harness.ui import api


@pytest.fixture
def results(tmp_path):
    def put(model, variant, suite, recs, summary):
        d = tmp_path / model / variant
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{suite}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (d / f"{suite}.json").write_text(json.dumps(summary))
    put("m", "Q8_0", "humaneval_plus", [{"id": "a", "passed": True}, {"id": "b", "passed": False},
                                        {"id": "c", "passed": True}], {"suite": "humaneval_plus", "n": 3, "pass_plus": 2 / 3})
    put("m", "Q4_K_M", "humaneval_plus", [{"id": "a", "passed": True}, {"id": "b", "passed": True},
                                          {"id": "c", "passed": False}], {"suite": "humaneval_plus", "n": 3, "pass_plus": 2 / 3})
    (tmp_path / "m" / "Q8_0" / "humaneval_plus.gen.json").write_text("{}")  # helper stores are not suites
    (tmp_path / "m" / "Q8_0" / "manifest.json").write_text("{}")
    (tmp_path / "m" / "Q8_0" / "kld.json").write_text(json.dumps({"kld_mean": 0.0, "same_top_p": 99.99}))
    (tmp_path / "m" / "Q4_K_M" / "kld.json").write_text(json.dumps({"kld_mean": 0.0145, "same_top_p": 95.6}))
    return tmp_path


def test_results_index(results):
    idx = api.results_index(results)
    rows = {(r["model"], r["variant"], r["suite"]) for r in idx["suites"]}
    assert rows == {("m", "Q8_0", "humaneval_plus"), ("m", "Q4_K_M", "humaneval_plus")}
    assert idx["kld"]["m"]["Q4_K_M"]["kld_mean"] == 0.0145


def test_samples_drilldown(results):
    s = api.samples(results, "m", "Q8_0", "humaneval_plus")
    assert [r["id"] for r in s] == ["a", "b", "c"]


def test_compare_paired(results):
    c = api.compare(results, "m", "humaneval_plus", "Q4_K_M", "Q8_0")
    assert c["n"] == 3 and c["a_only"] == ["b"] and c["b_only"] == ["c"]
    assert c["mcnemar_p"] == 1.0
    assert 0 < c["retention"]["retention"] <= 1.5


@pytest.mark.parametrize("name", ["../etc", "m/../../x", "a b", "", "x;rm -rf /"])
def test_path_parts_rejected(results, name):
    with pytest.raises(ValueError):
        api.samples(results, name, "Q8_0", "humaneval_plus")


def test_job_allow_list():
    models = {"m": {"variants": {"Q8_0": {}}}}
    suites = {"humaneval_plus", "mbpp_plus"}
    argv = api.build_job_argv({"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["humaneval_plus"],
                               "limit": 5}, models=models, suites=suites)
    assert argv == ["bench", "m", "Q8_0", "-s", "humaneval_plus", "--limit", "5"]
    assert api.build_job_argv({"cmd": "stop"}, models=models, suites=suites) == ["stop"]
    for bad in ({"cmd": "rm"}, {"cmd": "bench", "model": "nope", "variant": "Q8_0", "suites": ["humaneval_plus"]},
                {"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["$(id)"]},
                {"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": []},
                {"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["humaneval_plus"], "limit": "5; ls"}):
        with pytest.raises(ValueError):
            api.build_job_argv(bad, models=models, suites=suites)


def test_request_guards():
    assert api.host_allowed("127.0.0.1:8090", 8090) and api.host_allowed("localhost:8090", 8090)
    assert not api.host_allowed("evil.example:8090", 8090)   # DNS rebinding
    assert not api.host_allowed(None, 8090)
    assert api.token_ok("abc", "abc") and not api.token_ok("abd", "abc") and not api.token_ok(None, "abc")


def test_gpu_rows(tmp_path):
    p = tmp_path / "gpu.csv"
    p.write_text("timestamp, pstate, x\n"
                 "2026/11/06 09:00:00.000, P2, 90, 50, 9000, 16311, 70, 150.0, 180.00, 2800, 14001, 40, 0x0000000000000004\n")
    rows = api.gpu_rows(p, last=10)
    assert rows[-1]["temp"] == 70 and rows[-1]["vram"] == 9000 and rows[-1]["throttle"] == ["sw_power_cap"]
    assert rows[-1]["t"] == "2026-11-06T09:00:00Z"


def test_job_allow_list_experiment_commands():
    models = {"m": {"variants": {"Q8_0": {}, "BF16": {}}}}
    suites = {"humaneval_plus"}
    A = lambda spec: api.build_job_argv(spec, models=models, suites=suites)  # noqa: E731
    assert A({"cmd": "serve", "model": "m", "variant": "Q8_0", "ctx": 16384, "kv": "q8_0"}) == \
        ["serve", "m", "Q8_0", "--ctx", "16384", "--kv", "q8_0"]
    assert A({"cmd": "convert", "model": "m"}) == ["convert", "m"]
    assert A({"cmd": "kld-base", "model": "m", "ref": "BF16"}) == ["kld-base", "m", "BF16"]
    assert A({"cmd": "imatrix", "model": "m", "ref": "BF16"}) == ["imatrix", "m", "BF16"]
    q = A({"cmd": "quantize", "model": "m", "name": "s4", "source": "BF16", "recipe": {"base": "Q4_K_M"}})
    assert q[:4] == ["quantize", "m", "s4", "--source"] and q[-2] == "--recipe" and '"base": "Q4_K_M"' in q[-1]
    t = A({"cmd": "train", "model": "m", "run": "r1", "dataset": "invoicer-api", "params": {"r": 8}})
    assert t[:2] == ["train", "m"] and "--run" in t and "r1" in t and "--params" in t
    b = A({"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["ft_heldout@r1"], "sampling": {"temperature": 0.7}})
    assert "ft_heldout@r1" in b and "--sampling" in b
    for bad in ({"cmd": "serve", "model": "m", "variant": "Q8_0", "ctx": "32768; ls"},
                {"cmd": "serve", "model": "m", "variant": "Q8_0", "kv": "q2_K"},
                {"cmd": "quantize", "model": "m", "name": "../x", "source": "BF16", "recipe": {"base": "Q4_K_M"}},
                {"cmd": "quantize", "model": "m", "name": "ok", "source": "BF16", "recipe": "notadict"},
                {"cmd": "train", "model": "m", "run": "r 1", "dataset": "d", "params": {}},
                {"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["ft_heldout@$(id)"]},
                {"cmd": "bench", "model": "m", "variant": "Q8_0", "suites": ["humaneval_plus"], "sampling": {"grammar": "x"}}):
        with pytest.raises(ValueError):
            A(bad)

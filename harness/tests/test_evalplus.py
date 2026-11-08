"""EvalPlus suite: exact EvalPlus OpenAI-path prompt, scoring, infra-vs-sample failures, scorer validation."""
import pytest

from harness.client import Completion
from harness.store import AbortRun, SuiteStore, run_samples
from harness.suites.evalplus import INSTRUCTION, SYSTEM, EvalPlusSuite, build_messages


def test_prompt_matches_evalplus_openai_path():
    msgs = build_messages("def f(x):\n    \"\"\"doc\"\"\"\n")
    assert msgs[0] == {"role": "system", "content": SYSTEM}
    assert SYSTEM == "You are a helpful assistant good at coding."
    assert INSTRUCTION.startswith("Please provide a self-contained Python script")
    assert msgs[1]["content"] == INSTRUCTION + "\n```python\ndef f(x):\n    \"\"\"doc\"\"\"\n```"


def test_summary():
    recs = {
        "a": {"passed": True, "base_passed": True, "gen_ok": True, "truncated": False, "completion_tokens": 10},
        "b": {"passed": False, "base_passed": True, "gen_ok": True, "truncated": True, "completion_tokens": 30},
        "c": {"passed": False, "base_passed": False, "gen_ok": False, "truncated": False, "completion_tokens": 0},
    }
    s = EvalPlusSuite("humaneval").summarize(recs)
    assert s["n"] == 3
    assert s["pass_plus"] == pytest.approx(1 / 3)
    assert s["pass_base"] == pytest.approx(2 / 3)
    assert s["gen_errors"] == 1 and s["truncated"] == 1
    assert s["pass_plus_ci"][0] <= s["pass_plus"] <= s["pass_plus_ci"][1]


def test_connect_error_aborts_run_without_recording(tmp_path):
    store = SuiteStore(tmp_path, "m", "v", "s")

    def fn(sample):
        if sample["id"] == "2":
            raise AbortRun("server down")
        return {"passed": True}

    with pytest.raises(AbortRun):
        run_samples(store, [{"id": "1"}, {"id": "2"}, {"id": "3"}], fn)
    assert set(store.load()) == {"1"}


def test_generate_raises_abort_on_connect_error():
    class C:
        def chat(self, *a, **k):
            return Completion(ok=False, error="ConnectError: refused")

    with pytest.raises(AbortRun):
        EvalPlusSuite("humaneval").generate(C(), {"id": "x", "prompt": "def f(): pass"}, 100)


def test_generate_http_500_is_failed_sample():
    class C:
        def chat(self, *a, **k):
            return Completion(ok=False, error="HTTP 500: boom")

    rec = EvalPlusSuite("humaneval").generate(C(), {"id": "x", "prompt": "def f(): pass"}, 100)
    assert rec["ok"] is False and rec["output"] == ""


@pytest.mark.integration
def test_scorer_validation_canonical_pass_and_wrong_fail():
    suite = EvalPlusSuite("humaneval")
    probs = {p["id"]: p for p in suite.problems()[:4]}
    ids = list(probs)
    raw = {
        ids[0]: {"solution": probs[ids[0]]["prompt"] + probs[ids[0]]["canonical_solution"]},       # canonical
        ids[1]: {"output": "Here you go:\n```python\n" + probs[ids[1]]["prompt"]
                 + probs[ids[1]]["canonical_solution"] + "\n```\nDone."},                             # via sanitize
        ids[2]: {"output": f"```python\ndef {probs[ids[2]]['entry_point']}(*a, **k):\n    return None\n```"},  # wrong
        ids[3]: {"output": ""},                                                                       # empty
    }
    res = suite.evaluate(raw)
    assert res[ids[0]]["base_status"] == "pass" and res[ids[0]]["plus_status"] == "pass"
    assert res[ids[1]]["base_status"] == "pass" and res[ids[1]]["plus_status"] == "pass"
    assert res[ids[2]]["base_status"] == "fail"
    assert res[ids[3]]["base_status"] == "fail"
    assert set(res) == set(ids)

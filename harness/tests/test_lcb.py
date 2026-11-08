"""Layer 3 — LiveCodeBench: official prompt/extraction, post-cutoff window selection, sandbox mounts read-only."""
from harness.sandbox import SandboxLimits, docker_run_args
from harness.suites.lcb import SYSTEM, build_messages, extract_code, select_ids


def test_prompt_matches_lcb_openai_chat_format():
    p = {"question_content": "Add two numbers.", "starter_code": ""}
    m = build_messages(p)
    assert m[0] == {"role": "system", "content": SYSTEM}
    assert SYSTEM.startswith("You are an expert Python programmer.")
    assert m[1]["content"].startswith("### Question:\nAdd two numbers.\n\n### Format: Read the inputs from stdin")
    assert m[1]["content"].endswith("### Answer: (use the provided format with backticks)\n\n")
    s = build_messages({"question_content": "Q", "starter_code": "class Solution:\n    def f(self): pass"})[1]["content"]
    assert "### Format: You will use the following starter code" in s and "```python\nclass Solution:" in s


def test_extract_last_fenced_block():
    assert extract_code("x\n```python\na=1\n```\nthen\n```python\nb=2\n```") == "b=2"
    assert extract_code("no code here") == ""


def test_select_ids_window_and_determinism():
    probs = [{"id": f"p{i}", "contest_date": f"2025-0{1 + i % 5}-15T00:00:00"} for i in range(40)]
    a = select_ids(probs, start="2025-03-01", n=10, seed=0)
    assert a == select_ids(probs, start="2025-03-01", n=10, seed=0) and len(a) == 10
    dates = {p["id"]: p["contest_date"] for p in probs}
    assert all(dates[i] >= "2025-03-01" for i in a)


def test_ro_mounts_are_read_only():
    args = docker_run_args("img", ["true"], name="t", limits=SandboxLimits(), ro_mounts={"/host/data": "/tests"})
    i = args.index("-v")
    assert args[i + 1] == "/host/data:/tests:ro"


import json  # noqa: E402

import pytest  # noqa: E402


@pytest.mark.integration
def test_scorer_controls_correct_passes_wrong_and_crash_fail():
    """Positive/negative controls on a real problem (abc392_a) with its decoded private tests."""
    from harness.sandbox import run_in_sandbox
    from harness.suites import lcb
    if not (lcb.DIR / "tests" / "abc392_a.json").exists():
        lcb.decode_tests(["abc392_a"])
    good = "from itertools import permutations\na=list(map(int,input().split()))\nprint('Yes' if any(x*y==z for x,y,z in permutations(a)) else 'No')\n"
    out = {}
    for label, code in (("good", good), ("wrong", "print('Yes')\n"), ("crash", "raise SystemExit(1)\n")):
        r = run_in_sandbox(lcb.IMAGE, ["python", "lcb_eval.py", "2"], files={"lcb_eval.py": (lcb.SCRIPTS / "lcb_eval.py").read_text(),
                           "gens.jsonl": json.dumps({"id": "abc392_a", "code": code}) + "\n"}, timeout_s=300,
                           limits=lcb.EVAL_LIMITS, ro_mounts={str(lcb.DIR / "tests"): "/tests"})
        m = next(ln for ln in r.stdout.splitlines() if ln.startswith("@@RESULT@@"))
        out[label] = json.loads(m[10:])["results"]["abc392_a"]
    assert out["good"]["passed"] and out["good"]["n_passed"] == out["good"]["n_tests"] > 10
    assert not out["wrong"]["passed"] and not out["crash"]["passed"]

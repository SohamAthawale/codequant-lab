"""Aider polyglot: deterministic stratified subsets with substring-safe paths; result parsing."""
import json

from harness.suites.aider import records_from_dir, select

EX = [f"{lang}/exercises/practice/{n}" for lang in ("go", "python", "rust") for n in ("bowling", "bowling-x", "acronym", "zipper", "poker")]


def test_select_stratified_deterministic_substring_safe():
    a = select(EX, 2, seed=0)
    assert a == select(EX, 2, seed=0)
    assert [x.split("/")[0] for x in a].count("go") == 2 and len(a) == 6
    assert not any(x.endswith("/bowling") for x in a)   # "bowling" is a substring of "bowling-x": excluded
    assert select(EX, None) == EX


def test_records_from_dir(tmp_path):
    d = tmp_path / "python/exercises/practice/acronym"
    d.mkdir(parents=True)
    (d / ".aider.results.json").write_text(json.dumps({"tests_outcomes": [False, True], "num_malformed_responses": 1,
                                                        "edit_format": "whole", "duration": 12.5}))
    r = records_from_dir(tmp_path)["python/exercises/practice/acronym"]
    assert r["passed"] is True and r["pass_1"] is False and r["malformed"] == 1 and r["language"] == "python"

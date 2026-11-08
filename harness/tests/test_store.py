"""Results are written per sample as they're produced; runs resume and are idempotent (plan §2.2)."""
import json

from harness.store import SuiteStore, run_samples


def test_append_and_reload(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    s.append({"id": "a", "passed": True})
    s.append({"id": "b", "passed": False})
    assert set(SuiteStore(tmp_path, "m", "v", "suite").load()) == {"a", "b"}
    assert (tmp_path / "m" / "v" / "suite.jsonl").exists()


def test_truncated_last_line_is_ignored(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    s.append({"id": "a", "passed": True})
    with open(s.samples_path, "a") as f:
        f.write('{"id": "b", "pas')  # crash mid-write
    assert set(s.load()) == {"a"}


def test_append_requires_id(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    try:
        s.append({"passed": True})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_summary_atomic_write(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    s.write_summary({"score": 0.5})
    assert json.loads(s.summary_path.read_text())["score"] == 0.5
    assert not list(s.dir.glob("*.tmp"))


def test_reset_keeps_backup(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    s.append({"id": "a"})
    s.write_summary({"x": 1})
    s.reset()
    assert s.load() == {}
    assert len(list(s.dir.glob("suite.jsonl.bak-*"))) == 1


def test_run_samples_resumes_and_skips_done(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    s.append({"id": "1", "passed": True})
    calls = []

    def fn(sample):
        calls.append(sample["id"])
        return {"passed": True}

    recs = run_samples(s, [{"id": "1"}, {"id": "2"}, {"id": "3"}], fn)
    assert calls == ["2", "3"]
    assert set(recs) == {"1", "2", "3"}


def test_run_samples_exception_is_recorded_not_raised(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")

    def fn(sample):
        if sample["id"] == "bad":
            raise RuntimeError("boom")
        return {"passed": True}

    recs = run_samples(s, [{"id": "bad"}, {"id": "ok"}], fn)
    assert recs["bad"]["passed"] is False
    assert recs["bad"]["error_kind"] == "harness"
    assert "boom" in recs["bad"]["error"]
    assert recs["ok"]["passed"] is True


def test_run_samples_limit(tmp_path):
    s = SuiteStore(tmp_path, "m", "v", "suite")
    recs = run_samples(s, [{"id": str(i)} for i in range(10)], lambda x: {"passed": True}, limit=3)
    assert set(recs) == {"0", "1", "2"}

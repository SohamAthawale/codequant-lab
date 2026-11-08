"""A lab command killed mid-run (SIGTERM / Ctrl-C) must not leave its container running after the GPU lock is released
(JOURNAL 2026-11-08: an orphaned llama-quantize kept running while the next job started its server)."""
import signal
import subprocess

import pytest

from harness import dockrun


def test_container_removed_when_interrupted(monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        if argv[:2] == ["docker", "run"]:
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(dockrun.subprocess, "run", fake_run)
    name = dockrun.new_name("cq-test")
    with pytest.raises(KeyboardInterrupt):
        dockrun.run_owned(["docker", "run", "--rm", "--name", name, "img"], name)
    assert calls[-1] == ["docker", "rm", "-f", name]


def test_container_removed_after_normal_exit(monkeypatch):
    calls = []
    monkeypatch.setattr(dockrun.subprocess, "run",
                        lambda argv, **kw: calls.append(argv) or subprocess.CompletedProcess(argv, 0, "ok", ""))
    name = dockrun.new_name("cq-test")
    r = dockrun.run_owned(["docker", "run", "--rm", "--name", name, "img"], name, capture_output=True)
    assert r.stdout == "ok" and calls[-1] == ["docker", "rm", "-f", name]


def test_requires_name_in_argv():
    with pytest.raises(ValueError):
        dockrun.run_owned(["docker", "run", "--rm", "img"], "cq-x")


def test_sigterm_becomes_systemexit(monkeypatch):
    monkeypatch.setattr(dockrun, "_installed", False)
    prev = signal.getsignal(signal.SIGTERM)
    try:
        dockrun.install_sigterm()
        with pytest.raises(SystemExit):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    finally:
        signal.signal(signal.SIGTERM, prev)

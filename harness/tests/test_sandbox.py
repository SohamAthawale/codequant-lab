"""Sandbox runner: hardened flags (plan §4.4) always applied; files go in over stdin, never via host mounts."""
import pytest

from harness.sandbox import SandboxLimits, docker_run_args, run_in_sandbox


def test_hardening_flags_always_present():
    args = docker_run_args("img", ["python", "x.py"], name="t1", limits=SandboxLimits())
    s = " ".join(args)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--user 1000:1000", "--pids-limit 256", "--memory 2g", "--cpus 2"):
        assert flag in s, flag
    assert "--tmpfs /work:rw,size=1g,exec,uid=1000,gid=1000" in s
    assert "-v" not in args and "--volume" not in args and "--mount" not in args


def test_limits_override():
    s = " ".join(docker_run_args("img", ["true"], name="t", limits=SandboxLimits(cpus=8, memory="8g", pids=1024)))
    assert "--cpus 8" in s and "--memory 8g" in s and "--pids-limit 1024" in s


@pytest.mark.integration
def test_runs_with_files_and_blocks_network():
    r = run_in_sandbox("codequant/sandbox-python:3.12",
                       ["python", "main.py"],
                       files={"main.py": "import socket, os\n"
                                         "print(open('data.txt').read().strip())\n"
                                         "try:\n socket.create_connection(('1.1.1.1', 53), timeout=2); print('NET')\n"
                                         "except OSError: print('nonet')\n"
                                         "print(os.getuid())\n",
                              "data.txt": "hello"},
                       timeout_s=30)
    assert r.exit_code == 0, r.stderr
    assert r.stdout.split() == ["hello", "nonet", "1000"]
    assert not r.timed_out


@pytest.mark.integration
def test_timeout_kills():
    r = run_in_sandbox("codequant/sandbox-python:3.12", ["python", "-c", "while True: pass"], timeout_s=3)
    assert r.timed_out
    assert r.wall_s < 20


@pytest.mark.integration
def test_output_truncated():
    r = run_in_sandbox("codequant/sandbox-python:3.12", ["python", "-c", "print('x' * 100000)"], timeout_s=20,
                       max_output=1000)
    assert len(r.stdout) <= 1100 and r.stdout_truncated

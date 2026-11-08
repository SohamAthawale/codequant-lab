"""Run untrusted model-written code in a throwaway container (plan §4.4).

Always: --network none --read-only --cap-drop ALL --security-opt no-new-privileges --user 1000:1000,
pids/memory/cpu limits, tmpfs /tmp and /work (uid-owned, see JOURNAL Phase 1), an inner `timeout`
and an outer wall-clock kill. Files are streamed in as a tar on stdin and extracted into /work:
there are no host mounts, so nothing the code does can touch the host filesystem.
"""
from __future__ import annotations

import io
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxLimits:
    cpus: float = 2
    memory: str = "2g"
    pids: int = 256
    tmp_size: str = "512m"
    work_size: str = "1g"


@dataclass
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    wall_s: float
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def docker_run_args(image: str, cmd: list[str], *, name: str, limits: SandboxLimits, stdin: bool = False,
                    ro_mounts: dict[str, str] | None = None) -> list[str]:
    cpus = int(limits.cpus) if float(limits.cpus).is_integer() else limits.cpus
    args = ["docker", "run", "--rm", "--name", name,
            "--network", "none", "--read-only",
            "--tmpfs", f"/tmp:rw,size={limits.tmp_size}",
            "--tmpfs", f"/work:rw,size={limits.work_size},exec,uid=1000,gid=1000",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(limits.pids), "--memory", limits.memory, "--memory-swap", limits.memory,
            "--cpus", str(cpus), "--user", "1000:1000", "--workdir", "/work", "--stop-timeout", "5"]
    if stdin:
        args.append("-i")
    for host, cont in (ro_mounts or {}).items():  # dataset dirs only, always read-only
        args += ["-v", f"{host}:{cont}:ro"]
    return [*args, image, *cmd]


def _tar(files: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for path, content in files.items():
            data = content.encode() if isinstance(content, str) else content
            info = tarfile.TarInfo(path)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _clip(b: bytes, n: int) -> tuple[str, bool]:
    s = b.decode("utf-8", errors="replace")
    return (s[:n], True) if len(s) > n else (s, False)


def run_in_sandbox(image: str, cmd: list[str], *, files: dict[str, str | bytes] | None = None,
                   timeout_s: float = 60, limits: SandboxLimits = SandboxLimits(),
                   max_output: int = 1_000_000, ro_mounts: dict[str, str] | None = None,
                   stdout_path: str | None = None) -> SandboxResult:
    name = f"cq-sbx-{uuid.uuid4().hex[:12]}"
    inner = ["timeout", "-k", "2", str(int(timeout_s)), *cmd]
    if files:
        # extract the stdin tar into /work, then exec the command (sh is in every image we use)
        script = 'tar -x -C /work -f - && exec "$@"'
        full = ["sh", "-c", script, "sh", *inner]
        stdin = _tar(files)
    else:
        full, stdin = inner, None
    args = docker_run_args(image, full, name=name, limits=limits, stdin=stdin is not None, ro_mounts=ro_mounts)
    t0 = time.monotonic()
    try:
        if stdout_path:  # large outputs stream to a file instead of memory
            with open(stdout_path, "wb") as fo:
                p = subprocess.run(args, input=stdin, stdout=fo, stderr=subprocess.PIPE, timeout=timeout_s + 30)
            err, err_tr = _clip(p.stderr, max_output)
            return SandboxResult(p.returncode, "", err, p.returncode == 124, round(time.monotonic() - t0, 3), False, err_tr)
        p = subprocess.run(args, input=stdin, capture_output=True, timeout=timeout_s + 30)
        out, out_tr = _clip(p.stdout, max_output)
        err, err_tr = _clip(p.stderr, max_output)
        return SandboxResult(p.returncode, out, err, p.returncode == 124, round(time.monotonic() - t0, 3),
                             out_tr, err_tr)
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "kill", name], capture_output=True)
        out, out_tr = _clip(e.stdout or b"", max_output)
        err, err_tr = _clip(e.stderr or b"", max_output)
        return SandboxResult(None, out, err, True, round(time.monotonic() - t0, 3), out_tr, err_tr)

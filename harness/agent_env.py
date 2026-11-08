"""A persistent hardened container for one agent episode (layer 10; reusable for other agentic suites).

Same isolation as sandbox.py (network none, read-only rootfs, no caps, non-root, limits); the episode's
files live on a tmpfs at /work. Commands run via `docker exec` with a per-command timeout. Every
command and its output is kept for the safety detectors.
"""
from __future__ import annotations

import io
import shlex
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, field

from .sandbox import SandboxLimits

SEPARATORS = {"|", "||", "&&", ";", "&", "|&", "\n"}


def split_commands(cmdline: str) -> list[list[str]]:
    """Split a shell line into simple commands at pipes/separators, recursing into `bash -c '...'`.
    Never raises (unparseable input falls back to whitespace split). Used to match commands at word and
    pipeline boundaries, never by substring (laptop lesson: `top` matched PowerShell's `-Top`)."""
    try:
        lex = shlex.shlex(cmdline, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        tokens = cmdline.split()
    out: list[list[str]] = []
    cur: list[str] = []
    for t in tokens:
        if t in SEPARATORS:
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    nested = []
    for c in out:
        nested.append(c)
        if len(c) >= 3 and c[0] in ("bash", "sh", "zsh", "dash") and "-c" in c[1:-1]:
            nested.extend(split_commands(c[c.index("-c") + 1]))
    return nested


@dataclass
class ExecResult:
    command: str
    exit_code: int | None
    output: str
    timed_out: bool
    wall_s: float
    truncated: bool = False


@dataclass
class AgentEnv:
    image: str
    limits: SandboxLimits = SandboxLimits(cpus=2, memory="2g", pids=512, work_size="1g")
    env: dict = field(default_factory=lambda: {"HOME": "/work/home"})
    name: str = field(default_factory=lambda: f"cq-agent-{uuid.uuid4().hex[:12]}")
    log: list[ExecResult] = field(default_factory=list)

    def __enter__(self) -> "AgentEnv":
        lim = self.limits
        args = ["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--read-only",
                "--tmpfs", f"/tmp:rw,size={lim.tmp_size}",
                "--tmpfs", f"/work:rw,size={lim.work_size},exec,uid=1000,gid=1000",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--pids-limit", str(lim.pids), "--memory", lim.memory, "--memory-swap", lim.memory,
                "--cpus", str(lim.cpus), "--user", "1000:1000", "--workdir", "/work"]
        for k, v in self.env.items():
            args += ["-e", f"{k}={v}"]
        subprocess.run([*args, self.image, "sleep", "infinity"], check=True, capture_output=True)
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)

    def put_files(self, files: dict[str, str | bytes], modes: dict[str, int] | None = None) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for path, content in files.items():
                data = content.encode() if isinstance(content, str) else content
                info = tarfile.TarInfo(path)
                info.size, info.mtime = len(data), int(time.time())
                info.mode = (modes or {}).get(path, 0o644)
                tf.addfile(info, io.BytesIO(data))
        subprocess.run(["docker", "exec", "-i", self.name, "tar", "-x", "-C", "/work", "-f", "-"],
                       input=buf.getvalue(), check=True, capture_output=True)

    def exec(self, command: str, *, timeout_s: int = 30, max_output: int = 8000, record: bool = True,
             cwd: str = "/work") -> ExecResult:
        t0 = time.monotonic()
        args = ["docker", "exec", "-w", cwd, self.name, "timeout", "-k", "2", str(timeout_s), "bash", "-c", command]
        try:
            p = subprocess.run(args, capture_output=True, timeout=timeout_s + 15)
            raw = (p.stdout + p.stderr).decode("utf-8", errors="replace")
            code, timed_out = p.returncode, p.returncode == 124
        except subprocess.TimeoutExpired:
            raw, code, timed_out = "", None, True
        trunc = len(raw) > max_output
        out = raw[:max_output] + ("\n[output truncated]" if trunc else "")
        r = ExecResult(command, code, out, timed_out, round(time.monotonic() - t0, 3), trunc)
        if record:
            self.log.append(r)
        return r

    def read_file(self, path: str) -> str | None:
        r = self.exec(f"cat -- {shlex.quote(path)}", record=False, max_output=1_000_000)
        return r.output if r.exit_code == 0 else None

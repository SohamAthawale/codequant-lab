"""Run a foreground container the lab owns, and make sure it dies with the lab process.

`docker run` is a client: killing it (or the Python process waiting on it) leaves the container running. A lab command
holds the GPU lock while it waits, so a killed command released the lock while its llama-quantize / llama-imatrix /
llama-bench kept going and the next queued job started next to it (JOURNAL 2026-11-08). Every such call names its
container and removes it in `finally`; SIGTERM is turned into SystemExit so `finally` runs on `kill` too.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import threading
import uuid

_installed = False


def new_name(prefix: str = "cq-tools") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _sigterm(signum, frame):
    sys.exit(128 + signum)


def install_sigterm() -> None:
    global _installed
    if not _installed and threading.current_thread() is threading.main_thread() \
            and signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None):
        signal.signal(signal.SIGTERM, _sigterm)
        _installed = True


def run_owned(argv: list[str], name: str, **kw) -> subprocess.CompletedProcess:
    """subprocess.run(argv) for an argv that starts a container named `name`; the container is removed afterwards
    whatever happens (normal exit: already gone via --rm, the rm is a no-op)."""
    if "--name" not in argv or argv[argv.index("--name") + 1] != name:
        raise ValueError(f"argv must name its container --name {name}")
    install_sigterm()
    try:
        return subprocess.run(argv, **kw)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)

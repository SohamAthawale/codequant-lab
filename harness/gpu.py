"""One heavy GPU job at a time (plan §4.3).

gpu_lock()                flock on <lab>/.gpu.lock; a second holder fails fast with the first holder's info
foreign_gpu_processes()   VRAM users that aren't ours. Desktop apps (GNOME, browsers, ...) hold small
                          compute contexts (6-270 MiB here), so only >= threshold counts, plus Ollama always.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

FOREIGN_MIB_THRESHOLD = 400
LLAMA_SERVER_NAMES = {"/app/llama-server", "llama-server"}


class GpuBusy(RuntimeError):
    pass


def parse_compute_apps(text: str) -> list[dict]:
    apps = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        mib = parts[-1]
        apps.append({"pid": int(parts[0]), "name": ",".join(parts[1:-1]),
                     "mib": int(mib) if mib.isdigit() else 0})
    return apps


def query_compute_apps() -> list[dict]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return parse_compute_apps(out)


def query_vram() -> dict:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    used, total = (int(x) for x in out.split(","))
    return {"used_mib": used, "total_mib": total, "free_mib": total - used}


def foreign_gpu_processes(apps: list[dict], *, allow_llama_server: bool,
                          threshold_mib: int = FOREIGN_MIB_THRESHOLD) -> list[dict]:
    foreign = []
    for p in apps:
        base = os.path.basename(p["name"])
        if "ollama" in base:
            foreign.append(p)
        elif p["name"] in LLAMA_SERVER_NAMES or base == "llama-server":
            if not allow_llama_server:
                foreign.append(p)
        elif p["mib"] >= threshold_mib:
            foreign.append(p)
    return foreign


def assert_gpu_free(*, allow_llama_server: bool) -> None:
    foreign = foreign_gpu_processes(query_compute_apps(), allow_llama_server=allow_llama_server)
    if foreign:
        desc = ", ".join(f"{p['name']} (pid {p['pid']}, {p['mib']} MiB)" for p in foreign)
        hint = " Stop Ollama with: sudo systemctl stop ollama" if any("ollama" in p["name"] for p in foreign) else ""
        raise GpuBusy(f"other processes hold VRAM: {desc}.{hint}")


@contextmanager
def gpu_lock(path: Path | str, job: str, *, poll_s: float = 5.0, wait_timeout_s: float = 12 * 3600):
    """Exclusive GPU lock. Fails fast by default; with LAB_GPU_WAIT=1 (experiment campaigns, queued batches) it
    waits for the holder to finish, up to wait_timeout_s."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    wait = os.environ.get("LAB_GPU_WAIT") == "1"
    deadline = time.monotonic() + wait_timeout_s
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not wait or time.monotonic() > deadline:
                    holder = Path(path).read_text(errors="replace").strip() or "unknown"
                    raise GpuBusy(f"GPU lock {path} is held by: {holder}") from None
                time.sleep(poll_s)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"job": job, "pid": os.getpid(),
                                 "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}).encode())
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

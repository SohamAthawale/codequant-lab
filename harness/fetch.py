"""Fetch step (plan §4.3): download pinned files once; benchmark runs are then offline.

download() streams to <dest>.part with HTTP Range resume, verifies SHA-256, then renames atomically.
A file that already exists is re-verified (cached by size+mtime in <dest>.sha256) and skipped.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import httpx


class ChecksumMismatch(RuntimeError):
    pass


def hf_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def hf_dataset_url(repo: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"


def sha256_file(path: Path | str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_blob_oid(data: bytes) -> str:
    """git's object id for a blob (what the HF tree API reports as `oid` for non-LFS files)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _verify(path: Path, sha256: str | None, git_oid: str | None) -> str | None:
    """Return None when the file matches, else a description of the mismatch."""
    if sha256:
        got = sha256_file(path)
        return None if got == sha256 else f"sha256 {got} != expected {sha256}"
    got = git_blob_oid(path.read_bytes())
    return None if got == git_oid else f"git oid {got} != expected {git_oid}"


def sha256_cached(path: Path) -> str:
    """SHA-256 with a sidecar cache keyed on size+mtime (GGUFs are 10+ GB; hashing takes a while)."""
    st = path.stat()
    side = path.with_name(path.name + ".sha256")
    key = f"{st.st_size}:{st.st_mtime_ns}"
    if side.exists():
        cached_key, _, digest = side.read_text().strip().partition(" ")
        if cached_key == key:
            return digest
    digest = sha256_file(path)
    side.write_text(f"{key} {digest}\n")
    return digest


def download(url: str, dest: Path | str, *, sha256: str | None = None, git_oid: str | None = None,
             transport: httpx.BaseTransport | None = None, progress: bool = False) -> Path:
    if not sha256 and not git_oid:
        raise ValueError("download needs sha256 or git_oid: nothing unverified enters the lab")
    dest = Path(dest)
    if dest.exists():
        bad = (None if sha256_cached(dest) == sha256 else "sha256 mismatch") if sha256 else _verify(dest, None, git_oid)
        if bad:
            raise ChecksumMismatch(f"{dest} exists but {bad} (not touching it)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with httpx.Client(transport=transport, follow_redirects=True, timeout=httpx.Timeout(60, read=300)) as c:
        with c.stream("GET", url, headers=headers) as r:
            if r.status_code == 200 and have:
                have = 0  # server ignored Range: restart
            elif r.status_code not in (200, 206):
                raise RuntimeError(f"GET {url}: HTTP {r.status_code}")
            total = have + int(r.headers.get("content-length", 0))
            t0, last = time.monotonic(), 0.0
            with open(part, "ab" if have else "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if progress and time.monotonic() - last > 10:
                        last = time.monotonic()
                        rate = have / max(1e-6, last - t0) / 1e6
                        print(f"  {dest.name}: {have / 1e9:.2f}/{total / 1e9:.2f} GB ({rate:.0f} MB/s)",
                              file=sys.stderr, flush=True)
    problem = _verify(part, sha256, git_oid)
    if problem:
        bad = part.with_name(part.name + ".bad")
        os.replace(part, bad)
        raise ChecksumMismatch(f"{url}: {problem} (kept as {bad.name})")
    os.replace(part, dest)
    if sha256:
        st = dest.stat()
        dest.with_name(dest.name + ".sha256").write_text(f"{st.st_size}:{st.st_mtime_ns} {sha256}\n")
    return dest

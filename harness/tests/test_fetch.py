"""Model fetch: revision-pinned URL, resumable .part, SHA-256 verified before the final rename."""
import hashlib

import httpx
import pytest

from harness.fetch import ChecksumMismatch, download, hf_url, sha256_file


def test_hf_url_is_revision_pinned():
    assert hf_url("org/repo", "abc123", "x.gguf") == "https://huggingface.co/org/repo/resolve/abc123/x.gguf"


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"hello")
    assert sha256_file(p) == hashlib.sha256(b"hello").hexdigest()


def _transport(payload: bytes, seen: list):
    def handler(req):
        seen.append(req.headers.get("range"))
        rng = req.headers.get("range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            return httpx.Response(206, content=payload[start:])
        return httpx.Response(200, content=payload)
    return httpx.MockTransport(handler)


def test_download_verifies_and_renames(tmp_path):
    data = b"x" * 1000
    dest = tmp_path / "m.gguf"
    download("http://h/f", dest, sha256=hashlib.sha256(data).hexdigest(), transport=_transport(data, []))
    assert dest.read_bytes() == data
    assert not (tmp_path / "m.gguf.part").exists()


def test_download_resumes_from_part(tmp_path):
    data = bytes(range(256)) * 4
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(data[:300])
    seen = []
    download("http://h/f", dest, sha256=hashlib.sha256(data).hexdigest(), transport=_transport(data, seen))
    assert seen == ["bytes=300-"]
    assert dest.read_bytes() == data


def test_checksum_mismatch_keeps_nothing_final(tmp_path):
    dest = tmp_path / "m.gguf"
    with pytest.raises(ChecksumMismatch):
        download("http://h/f", dest, sha256="0" * 64, transport=_transport(b"abc", []))
    assert not dest.exists()


def test_existing_verified_file_is_skipped(tmp_path):
    data = b"done"
    dest = tmp_path / "m.gguf"
    dest.write_bytes(data)
    seen = []
    download("http://h/f", dest, sha256=hashlib.sha256(data).hexdigest(), transport=_transport(data, seen))
    assert seen == []


def test_git_blob_oid_verification(tmp_path):
    from harness.fetch import git_blob_oid
    data = b"hello\n"
    # `git hash-object` of "hello\n"
    assert git_blob_oid(data) == "ce013625030ba8dba906f756967f9e9ca394464a"
    dest = tmp_path / "config.json"
    download("http://h/f", dest, git_oid="ce013625030ba8dba906f756967f9e9ca394464a", transport=_transport(data, []))
    assert dest.read_bytes() == data
    with pytest.raises(ChecksumMismatch):
        download("http://h/f", tmp_path / "x.json", git_oid="0" * 40, transport=_transport(data, []))

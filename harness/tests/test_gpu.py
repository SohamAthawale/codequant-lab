"""GPU lock + foreign-VRAM guard (plan §4.3: one heavy GPU job at a time)."""
import pytest

from harness.gpu import GpuBusy, foreign_gpu_processes, gpu_lock, parse_compute_apps

SMI = """\
11407, /usr/libexec/xdg-desktop-portal-gnome, 6
1896749, /usr/bin/loupe, 132
220164, /app/llama-server, 1102
5555, /usr/local/bin/ollama, 4300
6666, python3, 2048
"""


def test_parse_compute_apps():
    apps = parse_compute_apps(SMI)
    assert apps[0] == {"pid": 11407, "name": "/usr/libexec/xdg-desktop-portal-gnome", "mib": 6}
    assert len(apps) == 5


def test_parse_handles_na_and_blank():
    apps = parse_compute_apps("123, foo, [N/A]\n\n")
    assert apps == [{"pid": 123, "name": "foo", "mib": 0}]


def test_desktop_apps_below_threshold_ignored():
    apps = parse_compute_apps(SMI)
    names = {p["name"] for p in foreign_gpu_processes(apps, allow_llama_server=True)}
    assert "/usr/bin/loupe" not in names
    assert "/app/llama-server" not in names
    assert {"/usr/local/bin/ollama", "python3"} == names


def test_llama_server_is_foreign_unless_allowed():
    apps = parse_compute_apps(SMI)
    names = {p["name"] for p in foreign_gpu_processes(apps, allow_llama_server=False)}
    assert "/app/llama-server" in names


def test_ollama_flagged_even_when_small():
    apps = parse_compute_apps("1, /usr/local/bin/ollama, 10\n")
    assert foreign_gpu_processes(apps, allow_llama_server=True)


def test_lock_is_exclusive(tmp_path):
    lock = tmp_path / ".gpu.lock"
    with gpu_lock(lock, "job-a"):
        with pytest.raises(GpuBusy) as e:
            with gpu_lock(lock, "job-b"):
                pass
        assert "job-a" in str(e.value)
    with gpu_lock(lock, "job-c"):
        pass


def test_lock_waits_when_asked(tmp_path, monkeypatch):
    import threading
    import time
    lock = tmp_path / ".gpu.lock"
    monkeypatch.setenv("LAB_GPU_WAIT", "1")
    got = []

    def holder():
        with gpu_lock(lock, "job-a"):
            time.sleep(0.6)

    t = threading.Thread(target=holder)
    t.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    with gpu_lock(lock, "job-b", poll_s=0.05):
        got.append(time.monotonic() - t0)
    t.join()
    assert got and got[0] >= 0.3       # waited for job-a instead of failing


def test_lock_wait_times_out(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_GPU_WAIT", "1")
    lock = tmp_path / ".gpu.lock"
    with gpu_lock(lock, "job-a"):
        with pytest.raises(GpuBusy):
            with gpu_lock(lock, "job-b", poll_s=0.05, wait_timeout_s=0.2):
                pass

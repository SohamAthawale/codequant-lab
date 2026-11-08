"""Experiment regressions: runtime isolation and stable reference labels."""
from unittest.mock import Mock

import pytest

from harness import gpu
from harness.ui import exp_api


def test_runtime_holds_gpu_lock_during_generation(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(exp_api.config, "GPU_LOCK", lock)
    monkeypatch.setattr(exp_api.config, "api_key", lambda: "test-key")
    monkeypatch.setattr("harness.perf.llama_server_vram_mib", lambda: 100)

    def generate(*args, **kwargs):
        with pytest.raises(gpu.GpuBusy):
            with gpu.gpu_lock(lock, "benchmark"):
                pass
        return Mock(status_code=200, json=lambda: {"choices": [{"message": {"content": "hello"}}]})

    monkeypatch.setattr(exp_api.httpx, "post", generate)
    code, result = exp_api.play({"messages": [{"role": "user", "content": "hi"}]},
                                {"running": True, "health": "healthy"})
    assert code == 200 and result["content"] == "hello"
    with gpu.gpu_lock(lock, "benchmark"):
        assert exp_api.play({}, {})[0] == 409
    with gpu.gpu_lock(lock, "benchmark after generation"):
        pass


def test_conversion_does_not_relabel_existing_kld_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_api.config, "MODELS", tmp_path)
    monkeypatch.setattr(exp_api.config, "load_yaml", lambda name: {"models": {"m": {}}})
    for file in ("q8.gguf", "bf16.gguf"):
        (tmp_path / file).touch()
    monkeypatch.setattr(exp_api, "all_variants", lambda model: {
        "Q8_0": {"file": "q8.gguf"}, "BF16": {"file": "bf16.gguf"}})
    assert exp_api.models_info()[0]["reference"] == "Q8_0"

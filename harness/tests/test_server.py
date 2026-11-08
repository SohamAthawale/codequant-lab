"""Server startup-log parsing + the identical-settings / no-offload checks (plan §1, §4.3, §9)."""
from pathlib import Path

import pytest

from harness.server import ServerMismatch, parse_startup_log, verify_startup

FIX = Path(__file__).parent / "fixtures" / "llama-server-qwen0.5b-lv4.log"


@pytest.fixture
def info():
    return parse_startup_log(FIX.read_text())


def test_parse_offload(info):
    assert info["layers_offloaded"] == 25 and info["layers_total"] == 25


def test_parse_buffers(info):
    assert info["buffers_mib"]["CUDA0 model"] == pytest.approx(500.84)
    assert info["buffers_mib"]["CPU_Mapped model"] == pytest.approx(137.94)
    assert info["buffers_mib"]["CUDA0 KV"] == pytest.approx(384.0)
    assert info["buffers_mib"]["CUDA0 compute"] == pytest.approx(67.51)
    assert info["vram_mib_est"] == pytest.approx(500.84 + 384.0 + 67.51, abs=0.01)


def test_parse_kv(info):
    assert info["kv"] == [{"size_mib": 384.0, "cells": 32768, "layers": 24, "k_type": "f16", "v_type": "f16"}]


def test_parse_arch_and_context(info):
    a = info["arch"]
    assert a["arch"] == "qwen2" and a["n_layer"] == 24 and a["n_head_kv"] == 2
    assert a["n_embd_head_k"] == 64 and a["n_vocab"] == 151936 and a["file type"] == "Q8_0"
    assert info["flash_attn"] == "enabled"
    assert info["n_ctx_slot"] == 32768 and info["n_slots"] == 1
    assert info["graph_splits"] == 2


def test_parse_system_info(info):
    assert info["system_info"]["ARCHS"] == "1200"
    assert info["system_info"]["FA_QUANTS"] == "q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16"


def test_verify_ok(info):
    verify_startup(info, ctx=32768, parallel=1, kv_k="f16", kv_v="f16")


def test_verify_partial_offload_fails(info):
    bad = dict(info, layers_offloaded=20)
    with pytest.raises(ServerMismatch, match="offload"):
        verify_startup(bad, ctx=32768, parallel=1, kv_k="f16", kv_v="f16")


def test_verify_kv_type_mismatch_fails(info):
    with pytest.raises(ServerMismatch, match="KV"):
        verify_startup(info, ctx=32768, parallel=1, kv_k="q8_0", kv_v="q8_0")


def test_verify_ctx_mismatch_fails(info):
    with pytest.raises(ServerMismatch, match="ctx"):
        verify_startup(info, ctx=8192, parallel=1, kv_k="f16", kv_v="f16")


def test_verify_flash_attn_required(info):
    with pytest.raises(ServerMismatch, match="flash"):
        verify_startup(dict(info, flash_attn="disabled"), ctx=32768, parallel=1, kv_k="f16", kv_v="f16")


def test_partial_offload_allowed_for_reference(info):
    bad = dict(info, layers_offloaded=20)
    verify_startup(bad, ctx=32768, parallel=1, kv_k="f16", kv_v="f16", allow_cpu_offload=True)


SAMPLER_LOG = """\
0.09.858.873 I slot launch_slot_: id  0 | task -1 | sampler params: 
	repeat_last_n = 64, repeat_penalty = 1.100, frequency_penalty = 0.000, presence_penalty = 0.000
	dry_multiplier = 0.000, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64
	top_k = 20, top_p = 0.800, min_p = 0.050, xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = 0.000
	mirostat = 0, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900
"""


def test_parse_sampler_params_and_neutral_check():
    from harness.server import parse_sampler_params, verify_neutral_sampling
    p = parse_sampler_params(SAMPLER_LOG)
    assert p["repeat_penalty"] == 1.1 and p["top_k"] == 20 and p["temp"] == 0.0 and p["mirostat"] == 0
    with pytest.raises(ServerMismatch, match="repeat_penalty"):
        verify_neutral_sampling(p)
    verify_neutral_sampling(dict(p, repeat_penalty=1.0, top_k=40, top_p=0.95))
    with pytest.raises(ServerMismatch, match="no sampler"):
        verify_neutral_sampling({})

"""GGUF header reader + quantization recipe compiler (Experiment Bench: Quantize tab)."""
import struct
from pathlib import Path

import pytest

from harness.gguf_info import read_gguf, tensor_bytes
from harness.recipe import compile_recipe, estimate_vram, parse_dry_run, resolve

ROOT = Path(__file__).resolve().parents[2]
TINY = ROOT / "models/qwen2.5-coder-0.5b/qwen2.5-coder-0.5b-instruct-q8_0.gguf"


def _gguf(tmp_path, tensors, kv):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        else:
            out += struct.pack("<II", 4, v)
    off = 0
    for name, dims, typ in tensors:
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", typ, off)
        off += 64
    p = tmp_path / "t.gguf"
    p.write_bytes(out)
    return p


def test_read_synthetic(tmp_path):
    p = _gguf(tmp_path, [("token_embd.weight", [64, 1000], 1), ("blk.0.attn_k.weight", [64, 16], 1),
                         ("blk.0.attn_norm.weight", [64], 0)],
              {"general.architecture": "llama", "llama.block_count": 1, "tokenizer.ggml.tokens": ["a", "b"]})
    g = read_gguf(p)
    assert g["meta"]["general.architecture"] == "llama" and g["meta"]["llama.block_count"] == 1
    t = {x["name"]: x for x in g["tensors"]}
    assert t["blk.0.attn_k.weight"]["n"] == 1024 and t["blk.0.attn_k.weight"]["type"] == "f16"
    assert t["blk.0.attn_k.weight"]["layer"] == 0 and t["blk.0.attn_k.weight"]["group"] == "attn_k"
    assert t["blk.0.attn_norm.weight"]["quantizable"] is False


def test_tensor_bytes():
    assert tensor_bytes("q8_0", 256) == 8 * 34
    assert tensor_bytes("q4_K", 512) == 2 * 144
    assert tensor_bytes("f16", 10) == 20


@pytest.mark.skipif(not TINY.exists(), reason="tiny model not downloaded")
def test_read_real_model():
    g = read_gguf(TINY)
    assert g["meta"]["general.architecture"] == "qwen2"
    assert g["arch"]["n_layer"] == 24 and g["arch"]["n_head_kv"] == 2 and g["arch"]["head_dim"] == 64
    emb = next(t for t in g["tensors"] if t["name"] == "token_embd.weight")
    assert abs(tensor_bytes(emb["type"], emb["n"]) / 2**20 - 137.94) < 0.05  # matches the server's CPU_Mapped buffer


def _inv(n_layer=4):
    ts = [{"name": "token_embd.weight", "group": "token_embd", "layer": None, "n": 1000 * 64, "type": "f16", "quantizable": True},
          {"name": "output.weight", "group": "output", "layer": None, "n": 1000 * 64, "type": "f16", "quantizable": True}]
    for i in range(n_layer):
        for g in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_gate", "ffn_down"):
            ts.append({"name": f"blk.{i}.{g}.weight", "group": g, "layer": i, "n": 256 * 64, "type": "f16", "quantizable": True})
        ts.append({"name": f"blk.{i}.attn_norm.weight", "group": "attn_norm", "layer": i, "n": 64, "type": "f32", "quantizable": False})
    return {"tensors": ts, "arch": {"n_layer": n_layer, "n_head_kv": 2, "head_dim": 64, "swa_layers": 0, "swa_window": 0}}


def test_resolve_highest_precision_wins():
    inv = _inv()
    rec = {"base": "Q4_K_M", "groups": {"attn_k": "q8_0", "ffn_down": "q5_K"}, "layers": [{"first": 1, "type": "q6_K"}]}
    plan = {t["name"]: t for t in resolve(rec, inv)}
    assert plan["blk.0.attn_k.weight"]["type"] == "q8_0"     # q8_0 beats the layer rule's q6_K
    assert plan["blk.0.ffn_down.weight"]["type"] == "q6_K"   # layer rule beats group q5_K
    assert plan["blk.1.ffn_down.weight"]["type"] == "q5_K"
    assert plan["blk.1.ffn_up.weight"]["type"] == "q4_K" and plan["blk.1.ffn_up.weight"]["source"] == "base"
    assert plan["blk.0.attn_norm.weight"]["type"] == "f32"
    last = {"base": "IQ4_XS", "layers": [{"last": 2, "type": "q6_K"}]}
    p2 = {t["name"]: t for t in resolve(last, inv)}
    assert p2["blk.3.attn_q.weight"]["type"] == "q6_K" and p2["blk.1.attn_q.weight"]["type"] == "iq4_xs"


def test_compile_args_exact_patterns():
    inv = _inv()
    c = compile_recipe({"base": "Q4_K_M", "token_embd": "q8_0", "output": "q6_K", "groups": {"attn_v": "q8_0"},
                        "imatrix": "imatrix-x.gguf"}, inv)
    assert c["ftype"] == "Q4_K_M"
    assert "--token-embedding-type" in c["args"] and "q8_0" in c["args"] and "--output-tensor-type" in c["args"]
    assert r"^blk\.0\.attn_v\.weight$=q8_0" in c["tensor_type_file"].splitlines()
    assert not any("attn_q" in ln for ln in c["tensor_type_file"].splitlines())  # unruled tensors left to llama.cpp
    with pytest.raises(ValueError):
        compile_recipe({"base": "Q9_X"}, inv)
    with pytest.raises(ValueError):
        compile_recipe({"base": "Q4_K_M", "groups": {"attn_v": "q8_0; rm -rf /"}}, inv)


def test_estimate_vram_excludes_token_embd():
    inv = _inv()
    plan = resolve({"base": "Q8_0"}, inv)
    e = estimate_vram(plan, inv["arch"], ctx=1024, kv="f16", compute_mib=100, overhead_mib=150)
    kv = 2 * 4 * 2 * 64 * 2 * 1024 / 2**20
    assert abs(e["kv_mib"] - kv) < 1e-6
    assert e["weights_gpu_mib"] < e["file_mib"]  # token_embd stays in host RAM
    assert abs(e["total_mib"] - (e["weights_gpu_mib"] + kv + 100 + 150)) < 1e-6


def test_parse_dry_run():
    log = ("[   1/ 339]                   token_embd.weight - [  896, 151936,     1,     1], type =   q8_0, size =  137.94 MiB\n"
           "[   2/ 339]              blk.0.attn_k.weight - [  896,   128,     1,     1], type =    f16, size =     0.22 MiB ->     0.06 MiB (q4_K)\n"
           "llama_model_quantize_impl: model size  =  3083.00 MiB (16.00 BPW)\n"
           "llama_model_quantize_impl: quant size  =   940.37 MiB (4.88 BPW)\n")
    d = parse_dry_run(log)
    assert d["tensors"][1] == {"name": "blk.0.attn_k.weight", "from": "f16", "type": "q4_K", "mib": 0.06}
    assert d["tensors"][0]["type"] == "q8_0" and d["quant_mib"] == 940.37 and d["bpw"] == 4.88

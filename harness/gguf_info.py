"""Read a GGUF header (metadata + tensor table) without loading weights. No dependencies.

Type ids and block sizes are from the pinned llama.cpp b12144 (ggml.h enum, gguf-py GGML_QUANT_SIZES).
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

QK_K = 256
# ggml_type id -> (name as printed by ggml_type_name, block elements, block bytes)
TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18), 3: ("q4_1", 32, 20), 6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24), 8: ("q8_0", 32, 34), 9: ("q8_1", 32, 36),
    10: ("q2_K", 256, 2 + 2 + QK_K // 16 + QK_K // 4), 11: ("q3_K", 256, 2 + QK_K // 4 + QK_K // 8 + 12),
    12: ("q4_K", 256, 2 + 2 + QK_K // 2 + 12), 13: ("q5_K", 256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    14: ("q6_K", 256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16), 15: ("q8_K", 256, 4 + QK_K + QK_K // 8),
    16: ("iq2_xxs", 256, 2 + QK_K // 4), 17: ("iq2_xs", 256, 2 + QK_K // 4 + QK_K // 32),
    18: ("iq3_xxs", 256, 2 + QK_K // 4 + QK_K // 8), 19: ("iq1_s", 256, 2 + QK_K // 8 + QK_K // 16),
    20: ("iq4_nl", 32, 18), 21: ("iq3_s", 256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    22: ("iq2_s", 256, 2 + QK_K // 4 + QK_K // 16), 23: ("iq4_xs", 256, 2 + 2 + QK_K // 2 + QK_K // 64),
    24: ("i8", 1, 1), 25: ("i16", 1, 2), 26: ("i32", 1, 4), 27: ("i64", 1, 8), 28: ("f64", 1, 8),
    29: ("iq1_m", 256, QK_K // 8 + QK_K // 16 + QK_K // 32), 30: ("bf16", 1, 2),
    34: ("tq1_0", 256, 2 + 4 * 13), 35: ("tq2_0", 256, 2 + 64), 39: ("mxfp4", 32, 17), 40: ("nvfp4", 64, 36),
}
BY_NAME = {v[0]: v for v in TYPES.values()}
NOT_QUANTIZED_GROUPS = {"ffn_gate_inp"}  # router: llama-quantize keeps it at source precision

_BLK = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.(weight|bias))?$")


def tensor_bytes(type_name: str, n: int) -> int:
    _, blk, size = BY_NAME[type_name]
    return (n // blk) * size


def bits_per_weight(type_name: str) -> float:
    _, blk, size = BY_NAME[type_name]
    return size * 8 / blk


def _group(name: str) -> tuple[str, int | None]:
    m = _BLK.match(name)
    if m:
        return m.group(2), int(m.group(1))
    return name.rsplit(".", 1)[0], None


def read_gguf(path: Path | str) -> dict:
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def rstr():
            return f.read(rd("Q")).decode("utf-8", errors="replace")

        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rval(t):
            if t in scalar:
                return rd(scalar[t])
            if t == 8:
                return rstr()
            if t == 9:
                et, cnt = rd("I"), rd("Q")
                if et == 8 and cnt > 64:           # big string arrays (tokenizer): skip, keep the count
                    for _ in range(cnt):
                        f.seek(rd("Q"), 1)
                    return {"array_of": "string", "len": cnt}
                if et in scalar and cnt > 64:
                    f.seek(struct.calcsize("<" + scalar[et]) * cnt, 1)
                    return {"array_of": scalar[et], "len": cnt}
                return [rval(et) for _ in range(cnt)]
            raise ValueError(f"unknown GGUF value type {t}")

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version, n_t, n_kv = rd("I"), rd("Q"), rd("Q")
        meta = {}
        for _ in range(n_kv):
            k = rstr()
            meta[k] = rval(rd("I"))
        tensors = []
        for _ in range(n_t):
            name = rstr()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            tid, _off = rd("I"), rd("Q")
            n = 1
            for d in dims:
                n *= d
            group, layer = _group(name)
            tname = TYPES.get(tid, (f"type{tid}", 1, 0))[0]
            tensors.append({"name": name, "dims": dims, "n": n, "type": tname, "group": group, "layer": layer,
                            "quantizable": nd >= 2 and name.endswith(".weight") and group not in NOT_QUANTIZED_GROUPS})
    arch = meta.get("general.architecture", "")

    def m(key, default=None):
        return meta.get(f"{arch}.{key}", default)

    n_layer = m("block_count", 0)
    n_head = m("attention.head_count", 1)
    n_head_kv = m("attention.head_count_kv", n_head)
    if isinstance(n_head_kv, list):
        n_head_kv = max(n_head_kv)
    if isinstance(n_head, list):
        n_head = max(n_head)
    head_dim = m("attention.key_length") or (m("embedding_length", 0) // max(1, n_head))
    head_dim_v = m("attention.value_length") or head_dim
    swa = m("attention.sliding_window", 0) or 0
    # gpt-oss alternates sliding-window and full attention; other SWA archs are flagged approximate
    swa_layers = n_layer // 2 if swa else 0
    return {"version": version, "meta": meta, "tensors": tensors,
            "arch": {"name": arch, "n_layer": n_layer, "n_head_kv": n_head_kv, "head_dim": head_dim,
                     "head_dim_v": head_dim_v, "n_ctx_train": m("context_length"), "swa_window": swa,
                     "swa_layers": swa_layers, "swa_approx": bool(swa and arch != "gpt-oss"),
                     "n_expert": m("expert_count", 0), "n_expert_used": m("expert_used_count", 0)}}

"""Layer 8 helpers: llama-bench JSON parsing, prompt building to an exact token budget."""
import json

from harness.perf import build_prompt, llama_bench_args, parse_llama_bench

SAMPLE = json.dumps([
    {"build_commit": "69ee2ec", "model_size": 1894532160, "model_n_params": 1543714304, "type_k": "f16",
     "type_v": "f16", "flash_attn": True, "n_gpu_layers": 999, "n_prompt": 512, "n_gen": 0, "n_depth": 0,
     "avg_ts": 21000.5, "stddev_ts": 300.1},
    {"build_commit": "69ee2ec", "model_size": 1894532160, "model_n_params": 1543714304, "type_k": "f16",
     "type_v": "f16", "flash_attn": True, "n_gpu_layers": 999, "n_prompt": 0, "n_gen": 128, "n_depth": 8192,
     "avg_ts": 180.2, "stddev_ts": 1.5},
])


def test_parse_llama_bench():
    rows = parse_llama_bench("noise before\n" + SAMPLE + "\nnoise after")
    assert rows[0] == {"test": "pp512", "depth": 0, "tps": 21000.5, "tps_std": 300.1, "type_k": "f16",
                       "type_v": "f16", "build_commit": "69ee2ec"}
    assert rows[1]["test"] == "tg128" and rows[1]["depth"] == 8192


def test_bench_args_protocol_flags():
    a = llama_bench_args("m/x.gguf", p=(512, 4096), n=128, depths=(0, 8192), reps=3)
    s = " ".join(a)
    assert "-m /models/m/x.gguf" in s and "-ngl 999" in s and "-fa 1" in s
    assert "-p 512,4096" in s and "-n 128" in s and "-d 0,8192" in s and "-r 3" in s and "-o json" in s


def test_build_prompt_hits_token_budget():
    pool = ["def f%d():\n    return %d\n" % (i, i) for i in range(500)]

    def tokenize(text):  # fake: 1 token per 4 chars
        return len(text) // 4

    text, n = build_prompt(pool, 1000, tokenize, seed=0)
    assert 950 <= n <= 1000
    assert text == build_prompt(pool, 1000, tokenize, seed=0)[0]  # deterministic

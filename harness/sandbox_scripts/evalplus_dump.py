"""Runs INSIDE codequant/sandbox-evalplus: print the baked-in dataset as JSON lines (prompts for the host)."""
import json
import sys

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash

ds = sys.argv[1]
problems = get_human_eval_plus() if ds == "humaneval" else get_mbpp_plus()
h = get_human_eval_plus_hash() if ds == "humaneval" else get_mbpp_plus_hash()
for tid, p in problems.items():
    print(json.dumps({"id": tid, "prompt": p["prompt"], "entry_point": p["entry_point"],
                      "canonical_solution": p["canonical_solution"], "dataset_hash": h}))

"""Runs INSIDE codequant/sandbox-evalplus (network none, read-only rootfs, cwd /work).

Input  /work/raw.jsonl : {"task_id", "output"} — raw model replies (or "solution" to skip sanitizing)
Output stdout line "@@RESULT@@{json}" with per-task base/plus status and the sanitized solution.

EvalPlus refuses partial sample sets, so tasks without a reply get an empty placeholder solution;
those are excluded from the result.
"""
import contextlib
import io
import json
import sys

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.evaluate import evaluate
from evalplus.sanitize import sanitize

dataset, parallel = sys.argv[1], int(sys.argv[2])
problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
raw = {}
with open("raw.jsonl") as f:
    for line in f:
        r = json.loads(line)
        raw[r["task_id"]] = r

sanitized = {}
with open("samples.jsonl", "w") as f:
    for tid, p in problems.items():
        if tid in raw:
            r = raw[tid]
            sol = r["solution"] if "solution" in r else sanitize(r.get("output") or "", p["entry_point"])
            sanitized[tid] = sol
        else:
            sol = ""
        f.write(json.dumps({"task_id": tid, "solution": sol}) + "\n")

log = io.StringIO()
with contextlib.redirect_stdout(log):
    evaluate(dataset=dataset, samples="samples.jsonl", parallel=parallel, i_just_wanna_run=True)
with open("samples_eval_results.json") as f:
    res = json.load(f)
out = {}
for tid, rs in res["eval"].items():
    if tid in raw:
        r = rs[0]
        out[tid] = {"base_status": r["base_status"], "plus_status": r["plus_status"], "solution": sanitized[tid]}
print("@@RESULT@@" + json.dumps({"hash": res["hash"], "date": res["date"], "results": out}))

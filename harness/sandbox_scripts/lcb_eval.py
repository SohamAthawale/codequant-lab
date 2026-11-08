"""Runs INSIDE codequant/sandbox-lcb (network none, read-only rootfs). Official LiveCodeBench grading
(lcb_runner.evaluation.codegen_metrics, vendored @28fef95) of /work/gens.jsonl ({"id","code"}) against
/tests/<id>.json. Prints "@@RESULT@@{json}" with per-id pass (all tests > 0) and the first error metadata."""
import contextlib
import io
import json
import sys

from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
gens = [json.loads(line) for line in open("/work/gens.jsonl") if line.strip()]
samples = [{"input_output": json.load(open(f"/tests/{g['id']}.json"))["input_output"]} for g in gens]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    metrics, results, meta = codegen_metrics(samples, [[g["code"]] for g in gens], k_list=[1],
                                             num_process_evaluate=workers, timeout=6)
out = {}
for i, g in enumerate(gens):
    r = results[i][0]
    md = json.loads(meta[i][0]) if meta[i] else {}
    out[g["id"]] = {"passed": bool(r) and all(x is True or (isinstance(x, (int, float)) and x > 0) for x in r),
                    "n_tests": len(r), "n_passed": sum(1 for x in r if x is True or (isinstance(x, (int, float)) and x > 0)),
                    "error": md.get("error_message") or md.get("error")}
print("@@RESULT@@" + json.dumps({"pass@1": metrics.get("pass@1"), "results": out}))

"""Runs INSIDE codequant/sandbox-lcb (network none). Decodes LiveCodeBench private tests (base64-zlib-PICKLE:
never unpickled on the host) for the ids in /work/ids.txt from the read-only raw files under /raw; prints one JSON
line per problem: {"id", "input_output"} (the official evaluation sample format)."""
import base64
import glob
import json
import pickle
import zlib

want = set(open("/work/ids.txt").read().split())
for path in sorted(glob.glob("/raw/*.jsonl")):
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["question_id"] not in want:
                continue
            pub = json.loads(row["public_test_cases"])
            try:
                priv = json.loads(row["private_test_cases"])
            except json.JSONDecodeError:
                priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(row["private_test_cases"].encode()))))
            meta = json.loads(row["metadata"]) if row.get("metadata") else {}
            tests = pub + priv
            io = {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                  "fn_name": meta.get("func_name")}
            print(json.dumps({"id": row["question_id"], "input_output": json.dumps(io), "n_tests": len(tests)}))

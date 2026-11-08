"""Out-of-domain held-out code corpus (data/heldout/ood-v0.txt) for KLD scoring: six permissively licensed projects
in six languages, none of them in SWE-bench, Exercism/Aider, HumanEval/MBPP or LiveCodeBench, and none of them
llama.cpp (the bring-up calibration source). Pinned by tag + commit. Files are interleaved round-robin across
projects because llama-perplexity only reads the first chunks*ctx tokens."""
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

REPOS = [  # (repo, tag, license, extensions)
    ("encode/httpx", "0.28.1", "BSD-3-Clause", (".py",)),
    ("BurntSushi/ripgrep", "15.2.0", "Unlicense", (".rs",)),
    ("junegunn/fzf", "v0.74.5", "MIT", (".go",)),
    ("expressjs/express", "v5.3.0", "MIT", (".js",)),
    ("colinhacks/zod", "v4.6.7", "MIT", (".ts",)),
    ("google/gson", "gson-parent-2.15.0", "Apache-2.0", (".java",)),
]
src_root, out = Path(sys.argv[1]), Path(sys.argv[2])
per_repo, manifest = {}, []
for repo, tag, lic, exts in REPOS:
    d = src_root / repo.replace("/", "__")
    if not d.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", tag, f"https://github.com/{repo}", str(d)], check=True)
    sha = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    files = sorted(p for p in d.rglob("*") if p.suffix in exts and p.is_file() and ".git" not in p.parts
                   and "node_modules" not in p.parts and 800 < p.stat().st_size < 40_000)
    random.Random(f"{repo}@{sha}").shuffle(files)
    texts, n = [], 0
    for p in files:
        t = p.read_text(errors="replace")
        texts.append(f"# ==== {repo}/{p.relative_to(d)} ====\n{t}\n")
        n += len(t)
        if n > 120_000:
            break
    per_repo[repo] = texts
    manifest.append({"repo": repo, "tag": tag, "commit": sha, "license": lic, "files": len(texts), "chars": n})
chunks, i = [], 0
while any(per_repo.values()):
    for repo in list(per_repo):
        if per_repo[repo]:
            chunks.append(per_repo[repo].pop(0))
text = "".join(chunks)
out.write_text(text)
meta = {"file": str(out), "sha256": hashlib.sha256(text.encode()).hexdigest(), "chars": len(text), "sources": manifest}
out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))

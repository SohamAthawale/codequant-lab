"""Static parts of the code-calibration corpus (plan §7.2): source code, technical prose, git history (diffs and
log output), and the generic imatrix file. Model-generated parts (conversations, agent episodes) come from
calib/gen_calib.py. Output: calib/parts/<part>.jsonl, one {"text", "source", ...} document per line.

  uv run python calib/build_calib.py [--src work/calib-src]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "calib"
CHARS_PER_TOKEN = 4.6      # measured on gpt-oss (o200k): ~4.3 chars/token for code; a little over so each part fills
SKIP_DIRS = {".git", "node_modules", "vendor", "third_party", "dist", "build", "target"}


def clone(repo: str, ref: str, dest: Path, depth: int = 1) -> str:
    if not dest.exists():
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", f"https://github.com/{repo}"], check=True)
        subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", str(depth), "origin", ref], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def files_matching(d: Path, exts: list[str]) -> list[Path]:
    out = []
    for p in d.rglob("*"):
        if not p.is_file() or SKIP_DIRS & set(p.relative_to(d).parts):
            continue
        if any(p.name == e or p.suffix == e for e in exts) and 300 < p.stat().st_size < 60_000:
            out.append(p)
    return sorted(out)


def take(files: list[Path], d: Path, budget_chars: int, seed: str, *, header: str) -> list[dict]:
    files = list(files)
    random.Random(seed).shuffle(files)
    docs, n = [], 0
    for p in files:
        if n >= budget_chars:
            break
        t = p.read_text(errors="replace")
        if "\x00" in t:
            continue
        t = t[: budget_chars - n + 2000]
        docs.append({"text": f"{header}{p.relative_to(d)}\n{t}\n", "path": str(p.relative_to(d))})
        n += len(t)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "work" / "calib-src"))
    a = ap.parse_args()
    src = Path(a.src)
    src.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((CAL / "sources.yaml").read_text())
    total_chars = cfg["target_tokens"] * CHARS_PER_TOKEN
    mix = cfg["mix"]
    parts = {"code": [], "prose": [], "agent_git": []}
    manifest = {"repos": []}
    n_repos = len(cfg["repos"])
    for r in cfg["repos"]:
        depth = 60 if r["repo"] in cfg["git_history"] else 1
        d = src / r["repo"].replace("/", "__")
        sha = clone(r["repo"], r["ref"], d, depth=depth)
        tag = f"{r['repo']}@{r['ref']}"
        code = take(files_matching(d, r["ext"]), d, int(total_chars * mix["code"] / n_repos), f"code-{sha}",
                    header=f"// file: {r['repo']}/")
        prose = take(files_matching(d, [".md", ".rst"]), d, int(total_chars * mix["prose"] / n_repos),
                     f"prose-{sha}", header=f"<!-- {r['repo']}/")
        for doc in code:
            parts["code"].append({**doc, "source": tag, "lang": r["lang"]})
        for doc in prose:
            parts["prose"].append({**doc, "source": tag, "lang": "prose"})
        manifest["repos"].append({"repo": r["repo"], "ref": r["ref"], "commit": sha, "license": r["license"],
                                  "code_docs": len(code), "prose_docs": len(prose)})
    # real git output: `git log --stat` and `git show` diffs from recent history (a share of the agent budget)
    git_budget = int(total_chars * mix["agent"] * 0.4 / len(cfg["git_history"]))
    for repo in cfg["git_history"]:
        d = src / repo.replace("/", "__")
        log = subprocess.run(["git", "-C", str(d), "log", "--stat", "-n", "15"], capture_output=True, text=True).stdout
        docs, n = [{"text": f"$ git log --stat -n 15\n{log}", "source": repo, "kind": "git_log"}], len(log)
        shas = subprocess.run(["git", "-C", str(d), "log", "--format=%H", "-n", "50"], capture_output=True,
                              text=True).stdout.split()
        for s in shas[1:]:
            show = subprocess.run(["git", "-C", str(d), "show", "--stat", "-p", s], capture_output=True,
                                  text=True).stdout
            if not 300 < len(show) < 12_000:
                continue
            docs.append({"text": f"$ git show {s[:10]}\n{show}", "source": repo, "kind": "git_show"})
            n += len(show)
            if n > git_budget:
                break
        parts["agent_git"] += docs
    # generic imatrix file, verified by size + recorded sha256
    g = cfg["generic"]
    gpath = CAL / "generic.txt"
    if not gpath.exists():
        data = urllib.request.urlopen(g["url"], timeout=60).read()
        if len(data) != g["bytes"]:
            raise SystemExit(f"generic: expected {g['bytes']} bytes, got {len(data)}")
        gpath.write_bytes(data)
    manifest["generic"] = {**g, "sha256": hashlib.sha256(gpath.read_bytes()).hexdigest()}
    (CAL / "parts").mkdir(exist_ok=True)
    for name, docs in parts.items():
        with open(CAL / "parts" / f"{name}.jsonl", "w") as f:
            for doc in docs:
                f.write(json.dumps(doc) + "\n")
        manifest[name] = {"docs": len(docs), "chars": sum(len(x["text"]) for x in docs)}
        print(f"{name}: {len(docs)} docs, {manifest[name]['chars']:,} chars")
    (CAL / "parts" / "static-manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

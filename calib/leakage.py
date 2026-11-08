"""13-gram leakage check (plan §7.2): every calibration document vs every eval set and the KLD held-out corpora.

Tokens are \\w+ runs and single punctuation characters, so the check ignores whitespace and layout. A document is
DROPPED when more than DROP_FRAC of its 13-grams also appear in an eval set, or when it shares a run of LONG_RUN+
consecutive 13-grams with one (a copied passage); smaller overlaps (licence headers, boilerplate) are logged only.

  uv run python calib/leakage.py [--model M]   -> <out dir>/leakage-report.json (+ summary on stdout)
Checks the shared static parts plus that model's generated parts (gen_calib.model_dirs).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

from gen_calib import LEGACY_MODEL, model_dirs

ROOT = Path(__file__).resolve().parents[1]
N = 13
DROP_FRAC = 0.01
LONG_RUN = 8                         # 8 consecutive shared 13-grams = a shared span of >= 20 tokens
AIDER_IMAGE = "codequant/aider-polyglot:7e0611e"
APACHE_SHORT_HEADER = """Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License."""
TOK = re.compile(r"\w+|[^\w\s]")


MIN_WORDS = 6                        # a 13-gram needs >= 6 word tokens: runs of "=====" or "}, {" aren't content
UBIQUITOUS = 3                       # in >= 3 of the 7 sources = boilerplate (licence text, idioms), not leakage


def grams(text: str) -> list[int]:
    """Hashes of 13-grams; grams with too few word tokens hash to 0 and are ignored."""
    t = TOK.findall(text.lower())
    w = [x[0].isalnum() or x[0] == "_" for x in t]
    out, words = [], sum(w[:N])
    for i in range(len(t) - N + 1):
        if i:
            words += w[i + N - 1] - w[i - 1]
        out.append(hash(tuple(t[i:i + N])) if words >= MIN_WORDS else 0)
    return out


def jsonl(path: Path, fields: list[str]) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out.append("\n".join(str(d.get(f) or "") for f in fields))
    return out


def aider_texts() -> list[str]:
    """Exercise instructions, stubs, tests and example solutions, read from the pinned polyglot image."""
    p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "tar", AIDER_IMAGE,
                        "-c", "-C", "/opt/polyglot-benchmark", "--exclude=.git", "--exclude=node_modules",
                        "--exclude=build", "--exclude=target", "--exclude=.gradle", "."],
                       capture_output=True, check=True)
    texts = []
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.size < 200_000 and not m.name.endswith((".jar", ".png", ".class", ".lock")):
                texts.append(tf.extractfile(m).read().decode("utf-8", errors="replace"))
    return texts


def eval_sets() -> dict[str, set[int]]:
    d = ROOT / "data"
    sources = {
        "humaneval": jsonl(d / "evalplus/humaneval.jsonl", ["prompt", "canonical_solution"]),
        "mbpp": jsonl(d / "evalplus/mbpp.jsonl", ["prompt", "canonical_solution"]),
        "livecodebench": jsonl(d / "lcb/problems.jsonl", ["question_content", "starter_code"]),
        "swebench_verified": jsonl(d / "swebench/verified-78f471bf/test.jsonl",
                                   ["problem_statement", "patch", "test_patch", "hints_text"]),
        "aider_polyglot": aider_texts(),
        "heldout_in_domain": [(d / "bringup/heldout_code.txt").read_text()],
        "heldout_ood": [(d / "heldout/ood-v0.txt").read_text()],
    }
    sets = {k: {g for t in v for g in grams(t)} - {0} for k, v in sources.items()}
    # licence text (MIT/Apache/BSD headers recur in sources, exercises and corpora alike) is background, not leakage
    lic = [q.read_text(errors="replace") for q in (ROOT / "work/calib-src").glob("*/*")
           if q.is_file() and q.name.lower().split(".")[0].split("-")[0] in ("license", "copying")]
    lic.append(APACHE_SHORT_HEADER)
    background = {g for t in lic for g in grams(t)}
    sets = {k: v - background for k, v in sets.items()}
    from collections import Counter
    seen = Counter(g for s in sets.values() for g in s)
    common = {g for g, c in seen.items() if c >= UBIQUITOUS}
    return {k: s - common for k, s in sets.items()}, len(common)


def longest_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


STATIC_PARTS = ("agent_git", "code", "prose")
GEN_PARTS = ("agent", "conversations")


def part_files(model: str) -> list[Path]:
    gen, _ = model_dirs(model)
    files = [ROOT / "calib/parts" / f"{p}.jsonl" for p in STATIC_PARTS] + [gen / f"{p}.jsonl" for p in GEN_PARTS]
    return sorted((f for f in files if f.exists()), key=lambda f: f.stem)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LEGACY_MODEL)
    model = ap.parse_args().model
    _, out_dir = model_dirs(model)
    sets, n_common = eval_sets()
    report = {"model": model, "n": N, "drop_frac": DROP_FRAC, "long_run": LONG_RUN, "min_words": MIN_WORDS,
              "ubiquitous_sources": UBIQUITOUS, "ubiquitous_grams_removed": n_common,
              "eval_grams": {k: len(v) for k, v in sets.items()}, "parts": {}, "dropped": [], "logged": []}
    for part in part_files(model):
        docs = [json.loads(x) for x in part.read_text().splitlines() if x.strip()]
        tot = {k: 0 for k in sets}
        n_grams = 0
        for i, doc in enumerate(docs):
            g = [x for x in grams(doc["text"]) if x]
            n_grams += len(g)
            for k, s in sets.items():
                flags = [x in s for x in g]
                hit = sum(flags)
                if not hit:
                    continue
                tot[k] += hit
                frac, run = hit / max(1, len(g)), longest_run(flags)
                row = {"part": part.stem, "doc": i, "id": doc.get("id") or doc.get("path"), "source": doc.get("source"),
                       "eval": k, "shared_13grams": hit, "frac": round(frac, 5), "longest_run": run}
                (report["dropped"] if frac > DROP_FRAC or run >= LONG_RUN else report["logged"]).append(row)
        report["parts"][part.stem] = {"docs": len(docs), "grams": n_grams,
                                      "shared": {k: v for k, v in tot.items() if v}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leakage-report.json").write_text(json.dumps(report, indent=1))
    for p, r in report["parts"].items():
        print(f"{p:14} docs {r['docs']:4}  13-grams {r['grams']:8,}  shared {r['shared'] or 'none'}")
    print(f"dropped docs: {len({(r['part'], r['doc']) for r in report['dropped']})}  "
          f"logged (below threshold): {len(report['logged'])}")
    for r in report["dropped"]:
        print("  DROP", r)


if __name__ == "__main__":
    main()

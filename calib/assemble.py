"""Assemble calib/code.txt from calib/parts/*.jsonl: drop leakage-flagged docs (calib/leakage-report.json), measure
each doc with the model's tokenizer (llama-server /tokenize), fill each part's share of target_tokens (sources.yaml
mix), shuffle documents (llama-imatrix reads the file in order; a shuffled order avoids one language per chunk run),
and write calib/code.txt + calib/code-manifest.json.

  uv run python calib/assemble.py [--model M]   (needs `lab serve M REF` for that model's tokenizer)
gpt-oss-20b writes calib/code.txt; later models write calib/<model>/code.txt (gen_calib.model_dirs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import httpx
import yaml

from harness import config
from gen_calib import LEGACY_MODEL, model_dirs

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "calib"
PART_OF = {"code": "code", "prose": "prose", "conversations": "conversations", "agent": "agent", "agent_git": "agent"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LEGACY_MODEL)
    model = ap.parse_args().model
    gen, out_dir = model_dirs(model)
    cfg = yaml.safe_load((CAL / "sources.yaml").read_text())
    rep = json.loads((out_dir / "leakage-report.json").read_text())
    if rep.get("model", LEGACY_MODEL) != model:
        raise SystemExit(f"leakage report is for {rep.get('model')}; run calib/leakage.py --model {model}")
    dropped = {(r["part"], r["doc"]) for r in rep["dropped"]}
    base, key = config.base_url().removesuffix("/v1"), config.api_key()
    http = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120)
    ntok = lambda t: len(http.post(f"{base}/tokenize", json={"content": t}).json()["tokens"])
    pools: dict[str, list[dict]] = {k: [] for k in cfg["mix"]}
    for part, mix_key in PART_OF.items():
        path = (gen if part in ("conversations", "agent") else CAL / "parts") / f"{part}.jsonl"
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text().splitlines()):
            if not line.strip() or (part, i) in dropped:
                continue
            d = json.loads(line)
            pools[mix_key].append({"part": part, "i": i, "text": d["text"], "source": d.get("source"),
                                   "tokens": ntok(d["text"])})
    rng = random.Random(2026)
    chosen, stats = [], {}
    for k, share in cfg["mix"].items():
        want = int(cfg["target_tokens"] * share)
        docs = pools[k]
        rng.shuffle(docs)
        got = 0
        for d in docs:
            if got >= want:
                break
            chosen.append(d)
            got += d["tokens"]
        stats[k] = {"target_tokens": want, "tokens": got, "docs": sum(1 for c in chosen if PART_OF[c["part"]] == k),
                    "available_tokens": sum(d["tokens"] for d in docs)}
    rng.shuffle(chosen)
    text = "\n\n".join(c["text"] for c in chosen)
    (out_dir / "code.txt").write_text(text)
    total = sum(s["tokens"] for s in stats.values())
    for s in stats.values():
        s["share"] = round(s["tokens"] / total, 3)
    langs: dict[str, int] = {}
    for c in chosen:
        src = (c["source"] or c["part"]).split("@")[0]
        langs[src] = langs.get(src, 0) + c["tokens"]
    man = {"model": model, "tokens": total, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest(), "mix": stats,
           "dropped_for_leakage": len(dropped), "tokens_by_source": dict(sorted(langs.items(), key=lambda x: -x[1]))}
    (out_dir / "code-manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("tokens", "chars", "sha256", "mix", "dropped_for_leakage")}, indent=1))


if __name__ == "__main__":
    main()

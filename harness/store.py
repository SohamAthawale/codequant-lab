"""Per-sample result storage: results/<model>/<variant>/<suite>.jsonl (+ <suite>.json summary).

* append() writes one JSON line and fsyncs, so a crash loses at most the sample in flight;
* load() tolerates a truncated last line; later records for the same id win;
* run_samples() skips ids already stored (resumable, idempotent) and turns harness exceptions
  into failed samples tagged error_kind="harness" so they're visible, never silently fatal.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Callable, Iterable


class AbortRun(RuntimeError):
    """Infrastructure failure (server down): stop the run WITHOUT recording the sample, so a resumed
    run retries it. Distinct from a failed generation (HTTP 500, timeout), which is a failed sample."""


class SuiteStore:
    def __init__(self, results_root: Path | str, model: str, variant: str, suite: str):
        self.dir = Path(results_root) / model / variant
        self.suite = suite
        self.samples_path = self.dir / f"{suite}.jsonl"
        self.summary_path = self.dir / f"{suite}.json"

    def append(self, record: dict) -> None:
        if "id" not in record:
            raise ValueError("record needs an 'id'")
        self.dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with open(self.samples_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not self.samples_path.exists():
            return out
        with open(self.samples_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated write from a crash
                out[str(rec["id"])] = rec
        return out

    def write_summary(self, summary: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.summary_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        os.replace(tmp, self.summary_path)

    def read_summary(self) -> dict | None:
        return json.loads(self.summary_path.read_text()) if self.summary_path.exists() else None

    def reset(self) -> None:
        """--force: move existing results aside (never delete)."""
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        for p in (self.samples_path, self.summary_path):
            if p.exists():
                p.rename(p.with_name(f"{p.name}.bak-{stamp}"))


def run_samples(
    store: SuiteStore,
    samples: Iterable[dict],
    fn: Callable[[dict], dict],
    *,
    limit: int | None = None,
    on_record: Callable[[dict], None] | None = None,
) -> dict[str, dict]:
    """Run fn on every sample not yet stored. fn returns a record (without id); id is added here."""
    samples = list(samples)
    if limit is not None:
        samples = samples[:limit]
    wanted = [str(s["id"]) for s in samples]
    done = store.load()
    for s in samples:
        sid = str(s["id"])
        if sid in done:
            continue
        t0 = time.monotonic()
        try:
            rec = dict(fn(s))
        except AbortRun:
            raise
        except Exception as e:  # harness bug: record it loudly, keep going
            rec = {
                "passed": False,
                "error_kind": "harness",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=8),
            }
        rec["id"] = sid
        rec.setdefault("wall_s", round(time.monotonic() - t0, 3))
        store.append(rec)
        done[sid] = rec
        if on_record:
            on_record(rec)
    return {sid: done[sid] for sid in wanted if sid in done}

"""Layer 1 — fidelity screen: KL divergence of a variant's next-token distribution vs the reference
(llama-perplexity --kl-divergence-base / --kl-divergence) on a held-out code corpus (plan §7.4).

The base file stores the reference's log-probs: ~ (chunks * ctx/2) tokens * n_vocab * 2 bytes.
Runs in the `tools` container (same llama.cpp build, same GGML_CUDA_MMQ_PREC as serving).
"""
from __future__ import annotations

import re
import shlex
import subprocess

from . import config, dockrun

_NUM = r"(-?[\d.]+(?:e[-+]?\d+)?)"
_PATTERNS = {
    "ppl_q": rf"Mean PPL\(Q\)\s+:\s+{_NUM}",
    "ppl_base": rf"Mean PPL\(base\)\s+:\s+{_NUM}",
    "ln_ppl_cor_pct": rf"Cor\(ln\(PPL\(Q\)\), ln\(PPL\(base\)\)\):\s+{_NUM}%",
    "ln_ppl_ratio": rf"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s+:\s+{_NUM}",
    "ppl_ratio": rf"Mean PPL\(Q\)/PPL\(base\)\s+:\s+{_NUM}",
    "delta_ppl": rf"Mean PPL\(Q\)-PPL\(base\)\s+:\s+{_NUM}",
    "kld_mean": rf"Mean\s+KLD:\s+{_NUM}",
    "kld_mean_se": rf"Mean\s+KLD:\s+{_NUM}\s+±\s+{_NUM}",
    "kld_max": rf"Maximum KLD:\s+{_NUM}",
    "kld_p99_9": rf"99\.9%\s+KLD:\s+{_NUM}",
    "kld_p99": rf"99\.0%\s+KLD:\s+{_NUM}",
    "kld_p95": rf"95\.0%\s+KLD:\s+{_NUM}",
    "kld_median": rf"Median\s+KLD:\s+{_NUM}",
    "dp_mean_pct": rf"Mean\s+Δp:\s+{_NUM}",
    "rms_dp": rf"RMS Δp\s+:\s+{_NUM}",
    "same_top_p": rf"Same top p:\s+{_NUM}",
}


def parse_kld_report(text: str) -> dict:
    out = {}
    for key, pat in _PATTERNS.items():
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(m.lastindex))
    if "kld_mean" not in out or "same_top_p" not in out:
        raise ValueError("no KL-divergence report found in llama-perplexity output")
    return out


def kld_args(model_file: str, corpus: str | None, base_path: str, *, base: bool, ctx: int, chunks: int) -> list[str]:
    args = ["llama-perplexity", "-m", f"/models/{model_file}", "-ngl", "999", "-fa", "on", "-c", str(ctx),
            "--chunks", str(chunks), "--kl-divergence-base", base_path]
    if base:
        if not corpus:
            raise ValueError("base run needs a corpus")
        args += ["-f", corpus]
    else:
        args += ["--kl-divergence"]
    return args


def run_tools(cmd: list[str], *, timeout_s: int = 7200) -> subprocess.CompletedProcess:
    line = " ".join(shlex.quote(c) for c in cmd)
    name = dockrun.new_name("cq-tools")
    return dockrun.run_owned(["docker", "compose", "--profile", "tools", "run", "--rm", "--name", name, "-T", "tools",
                              "-c", line], name, cwd=config.LAB_DIR, capture_output=True, text=True, timeout=timeout_s)

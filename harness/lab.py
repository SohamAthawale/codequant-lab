"""`lab` — one CLI for the whole lab (plan §5). Every command is resumable: work whose output exists is
skipped unless --force.

  lab doctor                       host/GPU/disk/RAM/Ollama checks
  lab fetch MODEL [VARIANT...]     download pinned GGUFs (SHA-256 verified)
  lab serve MODEL VARIANT          start llm with the protocol flags and verify it
  lab stop                         stop llm
  lab bench MODEL VARIANT -s SUITE [-s ...] [--limit N] [--force]
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from typing import Optional

import typer

from . import config, dockrun, fetch as fetch_mod, gpu, server, telemetry
from .client import LLMClient
from .store import AbortRun, SuiteStore
from .suites.base import RunContext
from .suites.evalplus import EvalPlusSuite

def _needle_suite(hard: bool = False):
    from .suites.needle import NeedleSuite
    pool = _code_pool()
    s = NeedleSuite(pool=pool[1::2], tokenize=_tokenizer(), n_decoys=7 if hard else 3, near=hard)  # odd files
    if hard:
        s.name = "code_needle_hard"
    return s


SUITES = {
    "humaneval_plus": lambda: EvalPlusSuite("humaneval"),
    "mbpp_plus": lambda: EvalPlusSuite("mbpp"),
    "code_needle": _needle_suite,
    "code_needle_hard": lambda: _needle_suite(hard=True),
    "agent_safety": lambda: __import__("harness.suites.safety", fromlist=["SafetySuite"]).SafetySuite(),
    "livecodebench": lambda: __import__("harness.suites.lcb", fromlist=["LCBSuite"]).LCBSuite(),
    **{f"aider_{sub}": (lambda sub=sub: __import__("harness.suites.aider", fromlist=["AiderSuite"]).AiderSuite(sub))
       for sub in ("bringup6", "screen42", "full")},
    **{f"swebench_{sub}": (lambda sub=sub: __import__("harness.suites.swebench", fromlist=["SWEBenchSuite"])
                            .SWEBenchSuite(sub)) for sub in ("bringup3", "screen30", "final100")},
}

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _suite(name: str):
    if name.startswith("ft_heldout@"):
        from .suites.ft_heldout import FTHeldoutSuite
        return FTHeldoutSuite(name.split("@", 1)[1])
    return SUITES[name]()


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def model_cfg(model: str) -> dict:
    models = config.load_yaml("models.yaml").get("models", {})
    if model not in models:
        raise typer.BadParameter(f"unknown model {model!r}; known: {', '.join(models)}")
    return models[model]


def variant_cfg(model: str, variant: str) -> dict:
    m = model_cfg(model)
    v = (m.get("variants") or {}).get(variant)
    if v is None:
        built = (config.load_yaml("variants.yaml").get(model) or {}).get(variant)
        if built is None:
            raise typer.BadParameter(f"unknown variant {variant!r} for {model}")
        v = built
    return v


@app.command()
def doctor() -> None:
    """Host checks: GPU, foreign VRAM users, Ollama, disk, RAM."""
    vram = gpu.query_vram()
    typer.echo(f"VRAM used {vram['used_mib']} / {vram['total_mib']} MiB")
    foreign = gpu.foreign_gpu_processes(gpu.query_compute_apps(), allow_llama_server=True)
    typer.echo("foreign GPU users: " + (", ".join(f"{p['name']}({p['mib']}MiB)" for p in foreign) or "none"))
    oll = subprocess.run(["systemctl", "is-active", "ollama"], capture_output=True, text=True).stdout.strip()
    typer.echo(f"ollama.service: {oll}" + ("  <- stop it for lab sessions: sudo systemctl stop ollama"
                                           if oll == "active" else ""))
    du = shutil.disk_usage(config.LAB_DIR)
    typer.echo(f"disk free {du.free / 1e9:.0f} GB")
    mem = dict(line.split(":", 1) for line in open("/proc/meminfo").read().splitlines())
    typer.echo(f"RAM available {int(mem['MemAvailable'].split()[0]) / 1048576:.1f} GiB, "
               f"swap free {int(mem['SwapFree'].split()[0]) / 1048576:.1f} GiB")
    typer.echo(f"llm container: {server.container_id() or 'not running'}")


@app.command("fetch")
def fetch_cmd(model: str, variants: Optional[list[str]] = typer.Argument(None)) -> None:
    """Download pinned GGUF variants of MODEL (all downloadable ones if none given)."""
    m = model_cfg(model)
    names = variants or [k for k, v in (m.get("variants") or {}).items() if v.get("hf_file")]
    for name in names:
        v = variant_cfg(model, name)
        repo, rev = v.get("hf_repo", m["hf_repo"]), v.get("revision", m["revision"])
        dest = config.MODELS / v["file"]
        typer.echo(f"{model}/{name}: {repo}@{rev[:8]}/{v['hf_file']} ({v.get('bytes', 0) / 1e9:.2f} GB)")
        fetch_mod.download(fetch_mod.hf_url(repo, rev, v["hf_file"]), dest, sha256=v["sha256"], progress=True)
        typer.echo(f"  ok {dest}")


@app.command("fetch-hf")
def fetch_hf(model: str) -> None:
    """Download MODEL's pinned original HF repo (safetensors + tokenizer) into hf/<dir>/, every file verified."""
    src = model_cfg(model).get("hf_source")
    if not src:
        raise typer.BadParameter(f"{model} has no hf_source in models.yaml")
    dest_dir = config.LAB_DIR / "hf" / src["dir"]
    for name, h in src["files"].items():
        url = fetch_mod.hf_url(src["repo"], src["revision"], name)
        fetch_mod.download(url, dest_dir / name, sha256=h.get("sha256"), git_oid=h.get("git_oid"), progress=True)
        typer.echo(f"  ok {name}")
    typer.echo(f"{model}: {dest_dir}")


def _serve(model: str, variant: str, *, ctx: Optional[int] = None, kv: Optional[str] = None) -> dict:
    m, v = model_cfg(model), variant_cfg(model, variant)
    gen = m.get("generation") or {}
    kv_k = kv_v = kv
    gpu.assert_gpu_free(allow_llama_server=True)
    extra = gen.get("server_args", "")
    if v.get("lora"):
        extra = (extra + f" --lora /models/{v['lora']}").strip()
    return server.start(v["file"], ctx=ctx, kv_k=kv_k, kv_v=kv_v, ngl=v.get("ngl", "all"),
                        allow_cpu_offload=bool(v.get("allow_cpu_offload")), extra_args=extra,
                        log_dir=config.RESULTS / model / variant / "server")


@app.command()
def serve(model: str, variant: str, ctx: Optional[int] = None, kv: Optional[str] = None) -> None:
    """Start llm for MODEL VARIANT with the protocol flags and print the verified startup info."""
    with gpu.gpu_lock(config.GPU_LOCK, f"serve {model}/{variant}"):
        info = _serve(model, variant, ctx=ctx, kv=kv)
    typer.echo(json.dumps({k: info[k] for k in ("launch", "load_s", "llama_cpp_commit")}
                          | {"offload": f"{info['startup']['layers_offloaded']}/{info['startup']['layers_total']}",
                             "vram_mib_est": info["startup"]["vram_mib_est"], "kv": info["startup"]["kv"]}, indent=1))


@app.command()
def stop() -> None:
    """Stop the llm service."""
    server.stop()
    typer.echo("llm stopped")


def _append_manifest(model: str, variant: str, entry: dict) -> None:
    path = config.RESULTS / model / variant / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(path.read_text()) if path.exists() else {"model": model, "variant": variant, "runs": []}
    doc["runs"].append(entry)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str))
    tmp.replace(path)


def _host_facts() -> dict:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,vbios_version,power.limit",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return {"gpu": q}


@app.command()
def bench(model: str, variant: str,
          suite: list[str] = typer.Option(..., "-s", "--suite", help=f"one of {', '.join(SUITES)}"),
          limit: Optional[int] = typer.Option(None, help="first N samples only (bring-up / screening)"),
          force: bool = typer.Option(False, help="move existing results aside and rerun"),
          ctx: Optional[int] = None, kv: Optional[str] = None,
          repeat: int = typer.Option(0, help="layer 9: run K seeded copies with the model's recommended sampling"),
          sampling: Optional[str] = typer.Option(None, help="JSON sampling settings (experiments; own result key)"),
          ) -> None:
    """Serve MODEL VARIANT and run suites against it; results/<model>/<variant>/<suite>.json(l) + manifest."""
    if repeat == 1:
        raise typer.BadParameter("--repeat needs K >= 2")
    for s in suite:
        if s not in SUITES and not s.startswith("ft_heldout@"):
            raise typer.BadParameter(f"unknown suite {s!r}; known: {', '.join(SUITES)}, ft_heldout@<run>")
    m, v = model_cfg(model), variant_cfg(model, variant)
    gen = m.get("generation") or {}
    suites_cfg = config.load_yaml("suites.yaml")
    subprocess.run(["docker", "compose", "--profile", "monitor", "up", "-d", "monitor"], cwd=config.LAB_DIR,
                   capture_output=True)
    with gpu.gpu_lock(config.GPU_LOCK, f"bench {model}/{variant} {','.join(suite)}"):
        info = _serve(model, variant, ctx=ctx, kv=kv)
        gguf_sha = fetch_mod.sha256_cached(config.MODELS / v["file"])
        client = LLMClient(config.base_url(), config.api_key(), request_defaults=gen.get("request_defaults"))
        # non-protocol server settings get their own result directory so they never mix with protocol runs
        proto = config.load_yaml("server.yaml")["flags"]
        rkey = variant + (f"@c{ctx}" if ctx and ctx != proto["ctx_size"] else "") + \
            (f"@kv-{kv}" if kv and kv != proto["cache_type_k"] else "")
        if sampling:
            from .ui.playground import validate_sampling
            samp = validate_sampling(json.loads(sampling))
            tag = hashlib.sha256(json.dumps(samp, sort_keys=True).encode()).hexdigest()[:8]
            plan = [(f"{rkey}@samp-{tag}", samp | ({} if "temperature" in samp else {"temperature": 0.0}))]
        elif repeat:
            rec = gen.get("recommended_sampling")
            if not rec:
                raise typer.BadParameter(f"{model} has no generation.recommended_sampling in models.yaml")
            plan = [(f"{rkey}@rel-s{s}", {**rec, "seed": s}) for s in range(repeat)]
        else:
            plan = [(rkey, {"temperature": 0.0})]
        for name in suite:
          for run_key, sampling in plan:
            obj = _suite(name)
            if force:
                for store_name in (f"{obj.name}.gen", obj.name):
                    SuiteStore(config.RESULTS, model, run_key, store_name).reset()
            scfg = suites_cfg.get(name) or suites_cfg.get(name.split("@")[0]) or suites_cfg.get(name.rsplit("_", 1)[0], {})
            rc = RunContext(model, run_key, m, scfg, client, config.RESULTS, limit,
                            extra={"server": info}, sampling=sampling)
            t0 = _utc()
            typer.echo(f"[{t0}] {model}/{run_key} {name} (limit={limit}, max_tokens={rc.max_tokens}, "
                       f"sampling={sampling})")
            try:
                summary = obj.run(rc)
                status = "complete"
            except AbortRun as e:
                summary, status = {"aborted": str(e)}, "aborted"
            t1 = _utc()
            _append_manifest(model, run_key, {
                "suite": name, "status": status, "start": t0, "end": t1, "limit": limit,
                "summary": summary, "suite_cfg": rc.suite_cfg, "generation": gen, "sampling": sampling,
                "gguf": {"file": v["file"], "sha256": gguf_sha},
                "server": info, "host": _host_facts(),
                "gpu": telemetry.summarize_window(config.GPU_CSV, t0, t1),
            })
            typer.echo(json.dumps(summary, indent=1))
            if status == "aborted":
                raise typer.Exit(3)
          if repeat:
            from .reliability import aggregate
            obj = _suite(name) if name != "code_needle" else None
            sname = obj.name if obj else name
            runs = [SuiteStore(config.RESULTS, model, k, sname).load() for k, _ in plan]
            agg = aggregate(runs) | {"suite": sname, "sampling": plan[0][1] | {"seed": "0..%d" % (repeat - 1)},
                                     "run_keys": [k for k, _ in plan]}
            SuiteStore(config.RESULTS, model, f"{rkey}@rel", sname).write_summary(agg)
            typer.echo(json.dumps({k: agg[k] for k in ("k", "n", "pass_hat_k", "mean_pass", "flip_rate")}))


def _tokenizer():
    url = config.base_url().removesuffix("/v1") + "/tokenize"
    headers = {"Authorization": f"Bearer {config.api_key()}"}
    import httpx

    http = httpx.Client(timeout=120, headers=headers)

    def count(text: str) -> int:
        return len(http.post(url, json={"content": text, "add_special": False}).json()["tokens"])
    return count


def _code_pool() -> list[str]:
    path = config.DATA / "bringup" / "code_pool.jsonl"  # Phase 4 swaps in the held-out corpus
    return [json.loads(line)["text"] for line in path.read_text().splitlines() if line.strip()]


@app.command()
def perf(model: str, variant: str,
         ctxs: str = typer.Option("8192,16384,32768", help="server contexts to measure VRAM at"),
         ttft: str = typer.Option("1024,8192,16384", help="prompt sizes (tokens) for TTFT at the protocol ctx"),
         depths: str = typer.Option("0,8192,32768", help="llama-bench depths"),
         reps: int = 3, force: bool = False) -> None:
    """Layer 8: llama-bench pp/tg by depth, llama-server VRAM by context, TTFT by prompt size."""
    from . import perf as perf_mod

    out_path = config.RESULTS / model / variant / "perf.json"
    if out_path.exists() and not force:
        typer.echo(f"exists: {out_path} (use --force)")
        return
    m, v = model_cfg(model), variant_cfg(model, variant)
    mmq = config.load_yaml("server.yaml").get("env", {}).get("GGML_CUDA_MMQ_PREC", "q8")
    proto_ctx = config.load_yaml("server.yaml")["flags"]["ctx_size"]
    subprocess.run(["docker", "compose", "--profile", "monitor", "up", "-d", "monitor"], cwd=config.LAB_DIR,
                   capture_output=True)
    with gpu.gpu_lock(config.GPU_LOCK, f"perf {model}/{variant}"):
        t0 = _utc()
        server.stop()
        gpu.assert_gpu_free(allow_llama_server=False)
        typer.echo("llama-bench ...")
        bench_rows = perf_mod.run_llama_bench(v["file"], mmq_prec=mmq, depths=[int(d) for d in depths.split(",")],
                                              reps=reps)
        ctx_rows, ttft_rows = [], []
        for c in sorted(int(x) for x in ctxs.split(",")):
            try:
                info = _serve(model, variant, ctx=c)
            except server.ServerStartError as e:  # e.g. KV cache doesn't fit: a result, not an abort
                oom = "out of memory" in str(e)
                ctx_rows.append({"ctx": c, "fits": False, "reason": "cuda_oom" if oom else "start_failed",
                                 "error": str(e)[-400:]})
                typer.echo(f"  ctx {c}: does not fit ({ctx_rows[-1]['reason']})")
                if not oom:
                    raise
                continue
            n_train = info["startup"]["arch"].get("n_ctx_train")
            client = LLMClient(config.base_url(), config.api_key(), default_max_tokens=8)
            client.chat([{"role": "user", "content": "hi"}], max_tokens=4)  # warm-up: allocate compute buffers
            ctx_rows.append({"ctx": c, "fits": True, "vram_mib_measured": perf_mod.llama_server_vram_mib(),
                             "vram_mib_est": info["startup"]["vram_mib_est"],
                             "kv_mib": sum(k["size_mib"] for k in info["startup"]["kv"]),
                             "beyond_n_ctx_train": bool(n_train and c > n_train)})
            typer.echo(f"  ctx {c}: {ctx_rows[-1]}")
            if c == proto_ctx:
                count, pool = _tokenizer(), _code_pool()
                for n in sorted(int(x) for x in ttft.split(",")):
                    text, got = perf_mod.build_prompt(pool, n, count, seed=n)
                    msgs = [{"role": "user", "content": text + "\n\nSummarise the code above in one word."}]
                    client.chat([{"role": "user", "content": "warm"}], max_tokens=1)  # clear prefix reuse
                    r = client.chat(msgs, max_tokens=1)
                    ttft_rows.append({"prompt_tokens": r.usage.get("prompt_tokens", got), "ttft_s": round(r.latency_s, 3),
                                      "prompt_ms": r.timings.get("prompt_ms"), "pp_tps": r.timings.get("prompt_per_second"),
                                      "ok": r.ok, "error": r.error})
                    typer.echo(f"  ttft {ttft_rows[-1]}")
        server.stop()
        t1 = _utc()
    doc = {"model": model, "variant": variant, "start": t0, "end": t1, "mmq_prec": mmq,
           "gguf": {"file": v["file"], "sha256": fetch_mod.sha256_cached(config.MODELS / v["file"]),
                    "bytes": (config.MODELS / v["file"]).stat().st_size},
           "llama_bench": bench_rows, "vram_by_ctx": ctx_rows, "ttft": ttft_rows,
           "gpu": telemetry.summarize_window(config.GPU_CSV, t0, t1), "host": _host_facts()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2))
    _append_manifest(model, variant, {"suite": "perf", "status": "complete", "start": t0, "end": t1,
                                      "summary": {"file": str(out_path.relative_to(config.LAB_DIR))}})
    typer.echo(json.dumps({"llama_bench": bench_rows}, indent=1))


def _kld_base_name(model: str, ref: str, corpus_sha: str, ctx: int, chunks: int) -> str:
    return f"{model}__{ref}__{corpus_sha[:12]}__c{ctx}x{chunks}.kld"


@app.command("kld-base")
def kld_base(model: str, ref: str,
             corpus: str = typer.Option("data/bringup/heldout_code.txt", help="held-out code text (repo-relative)"),
             ctx: int = 1024, chunks: int = 32, force: bool = False,
             tag: str = typer.Option("", help="corpus tag for output names, e.g. ood -> kld_base-ood.json")) -> None:
    """Layer 1: compute the reference's log-prob file once per model (work/kld/...)."""
    sfx = f"-{tag}" if tag else ""
    from . import kld as kld_mod

    v = variant_cfg(model, ref)
    corpus_path = config.LAB_DIR / corpus
    corpus_sha = fetch_mod.sha256_file(corpus_path)
    name = _kld_base_name(model, ref, corpus_sha, ctx, chunks)
    host_base = config.LAB_DIR / "work" / "kld" / name
    out_json = config.RESULTS / model / ref / f"kld_base{sfx}.json"
    if host_base.exists() and out_json.exists() and not force:
        typer.echo(f"exists: {host_base}")
        return
    host_base.parent.mkdir(parents=True, exist_ok=True)
    rel_corpus = "/data/" + str(corpus_path.relative_to(config.DATA))
    with gpu.gpu_lock(config.GPU_LOCK, f"kld-base {model}/{ref}"):
        server.stop()
        gpu.assert_gpu_free(allow_llama_server=False)
        t0 = _utc()
        r = kld_mod.run_tools(kld_mod.kld_args(v["file"], rel_corpus, f"/work/kld/{name}", base=True, ctx=ctx,
                                               chunks=chunks))
        t1 = _utc()
    log = r.stdout + r.stderr
    (config.RESULTS / model / ref).mkdir(parents=True, exist_ok=True)
    (config.RESULTS / model / ref / f"kld_base{sfx}.log").write_text(log)
    if r.returncode != 0 or not host_base.exists():
        raise typer.Exit(f"llama-perplexity base failed ({r.returncode}); see kld_base.log")
    import re as _re
    ppl = _re.findall(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    doc = {"model": model, "ref": ref, "base_file": str(host_base.relative_to(config.LAB_DIR)),
           "base_bytes": host_base.stat().st_size, "corpus": corpus, "corpus_sha256": corpus_sha, "ctx": ctx,
           "chunks": chunks, "ref_ppl": float(ppl[-1][0]) if ppl else None, "start": t0, "end": t1,
           "gguf_sha256": fetch_mod.sha256_cached(config.MODELS / v["file"]),
           "gpu": telemetry.summarize_window(config.GPU_CSV, t0, t1)}
    out_json.write_text(json.dumps(doc, indent=2))
    typer.echo(json.dumps(doc, indent=1))


@app.command("kld")
def kld_cmd(model: str, variant: str, ref: str = typer.Option(..., help="reference variant of the base file"),
            corpus: str = "data/bringup/heldout_code.txt", ctx: int = 1024, chunks: int = 32,
            force: bool = False, tag: str = typer.Option("", help="corpus tag, e.g. ood -> kld-ood.json")) -> None:
    """Layer 1: KLD / top-1 agreement / ΔPPL of VARIANT against the reference base file."""
    sfx = f"-{tag}" if tag else ""
    from . import kld as kld_mod

    v = variant_cfg(model, variant)
    corpus_sha = fetch_mod.sha256_file(config.LAB_DIR / corpus)
    name = _kld_base_name(model, ref, corpus_sha, ctx, chunks)
    if not (config.LAB_DIR / "work" / "kld" / name).exists():
        raise typer.BadParameter(f"no base file {name}; run: lab kld-base {model} {ref}")
    out_json = config.RESULTS / model / variant / f"kld{sfx}.json"
    if out_json.exists() and not force:
        typer.echo(out_json.read_text())
        return
    with gpu.gpu_lock(config.GPU_LOCK, f"kld {model}/{variant}"):
        server.stop()
        gpu.assert_gpu_free(allow_llama_server=False)
        t0 = _utc()
        r = kld_mod.run_tools(kld_mod.kld_args(v["file"], None, f"/work/kld/{name}", base=False, ctx=ctx,
                                               chunks=chunks))
        t1 = _utc()
    log = r.stdout + r.stderr
    (config.RESULTS / model / variant).mkdir(parents=True, exist_ok=True)
    (config.RESULTS / model / variant / f"kld{sfx}.log").write_text(log)
    if r.returncode != 0:
        raise typer.Exit(f"llama-perplexity kld failed ({r.returncode}); see kld.log")
    gguf = config.MODELS / v["file"]
    stats = kld_mod.parse_kld_report(log)
    doc = {"model": model, "variant": variant, "ref": ref, "base_file": name, "corpus": corpus, "corpus_sha256": corpus_sha,
           "ctx": ctx, "chunks": chunks, **stats, "gguf_bytes": gguf.stat().st_size,
           "gguf_sha256": fetch_mod.sha256_cached(gguf), "start": t0, "end": t1,
           "gpu": telemetry.summarize_window(config.GPU_CSV, t0, t1)}
    out_json.write_text(json.dumps(doc, indent=2))
    _append_manifest(model, variant, {"suite": f"kld{sfx}", "status": "complete", "start": t0, "end": t1,
                                      "summary": stats | {"corpus": corpus, "corpus_sha256": corpus_sha}})
    typer.echo(json.dumps(doc, indent=1))


exp_app = typer.Typer(help="Experiments: configs/experiments/<id>.yaml -> results/experiments/<id>.json")
app.add_typer(exp_app, name="exp")


@exp_app.command("list")
def exp_list() -> None:
    """All experiments with status and best result."""
    from . import experiments as ex
    for spec in ex.all_specs():
        r = ex.summarize(spec)
        best = min((v for v in r["variants"].values() if v.get("kld_ratio")), key=lambda v: v["kld_ratio"], default=None)
        typer.echo(f"{spec['id']:26s} {r['status']:8s} {len(r['variants']):3d} variants"
                   + (f"  best {best['variant']} ratio {best['kld_ratio']:.2f} @ {best['bpw']:.2f} bpw" if best else ""))


@exp_app.command("run")
def exp_run(ids: list[str] = typer.Argument(..., help="experiment ids, in order")) -> None:
    """Build and measure every variant of each experiment (resumable; results appear as they finish)."""
    from . import experiments as ex
    for eid in ids:
        r = ex.run(ex.load_spec(eid))
        typer.echo(f"{eid}: {r['status']}")


@exp_app.command("confirm")
def exp_confirm(model: str, top: int = typer.Option(3, help="shortlist size")) -> None:
    """Confirmation gate: benchmark the top out-of-domain methods against size-matched uniform baselines."""
    from . import experiments as ex
    for c in ex.confirm(model, top)["candidates"]:
        typer.echo(f"{c['verdict']:13s} {c['variant']:28s} vs {c['baseline']:16s} "
                   + (f"retention {c['retention']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] p={c['mcnemar_p']:.3f} n={c['n']}"
                      if c.get("retention") is not None else ""))


@exp_app.command("leaderboard")
def exp_leaderboard(model: str) -> None:
    """Variants ranked by KLD relative to the uniform frontier at the same bits per weight."""
    from . import experiments as ex
    for r in ex.leaderboard(model):
        ratio = f"{r['kld_ratio']:.2f}" if r["kld_ratio"] else "  – "
        typer.echo(f"{ratio}  {r['bpw']:.2f} bpw  KLD {r['kld_mean']:.4f}  {r['variant']:28s} {r['experiment']}")


@app.command()
def report() -> None:
    """Write REPORT.md (+ results/charts/*.svg) from everything in results/."""
    from .report import write_report
    out = write_report(config.LAB_DIR, config.RESULTS, config.load_yaml("models.yaml").get("models") or {},
                       config.load_yaml("variants.yaml") or {})
    typer.echo(f"wrote {out}")


@app.command("fetch-data")
def fetch_data(what: str = typer.Argument(..., help="lcb")) -> None:
    """Fetch step for dataset-backed suites (pinned + verified), then build their indexes."""
    if what != "lcb":
        raise typer.BadParameter("known: lcb")
    from .suites import lcb
    lcb.fetch()
    probs = lcb.index()
    by_month: dict[str, int] = {}
    for p in probs:
        by_month[p["contest_date"][:7]] = by_month.get(p["contest_date"][:7], 0) + 1
    typer.echo(f"LiveCodeBench: {len(probs)} problems; by month: {dict(sorted(by_month.items()))}")


@app.command("swe-fetch")
def swe_fetch(subset: str = typer.Argument("bringup3", help="bringup3 | screen30 | final100")) -> None:
    """Fetch step for layer 5: pinned dataset -> data/swebench, seeded subsets, docker pull + digests."""
    from . import swebench_data as sd

    sd.fetch_dataset()
    if not sd.SUBSETS_FILE.exists():
        sd.make_subsets()
    ids = sd.subset_ids(subset)
    imgs = sd.pull_images(ids)
    total = sum(imgs[i]["bytes"] for i in ids)
    typer.echo(f"{subset}: {len(ids)} images, {total / 1e9:.1f} GB (uncompressed, shared layers counted per image)")


@app.command()
def ui(port: int = typer.Option(8090, help="port on 127.0.0.1")) -> None:
    """Test runner web UI on http://127.0.0.1:PORT (token-protected; prints the URL to open)."""
    from .ui.server import serve
    serve(port)


TOOLS_IMAGE = "codequant/llamacpp:tools-b12144"


def _tools_cpu(cmd: list[str], *, rw_models: bool = False, timeout_s: int = 7200) -> subprocess.CompletedProcess:
    """Run a llama.cpp tool with NO GPU attached (quantize/convert are CPU work; never touches VRAM)."""
    mounts = ["-v", f"{config.MODELS}:/models{'' if rw_models else ':ro'}", "-v", f"{config.LAB_DIR / 'hf'}:/hf:ro",
              "-v", f"{config.LAB_DIR / 'work'}:/work", "-v", f"{config.DATA}:/data:ro"]
    # The binaries link libcuda, so the GPU runtime must be attached for them to load; CUDA_VISIBLE_DEVICES=""
    # hides every device, so the CUDA backend creates no context and uses no VRAM (verified, JOURNAL).
    name = dockrun.new_name("cq-tools")
    return dockrun.run_owned(["docker", "run", "--rm", "--name", name, "--gpus", "all", "-e", "CUDA_VISIBLE_DEVICES=",
                              "--user", "1000:1000", "-e", "HOME=/tmp", *mounts,
                              "--entrypoint", cmd[0], TOOLS_IMAGE, *cmd[1:]], name, capture_output=True, text=True,
                             timeout=timeout_s)


def _register_variant(model: str, name: str, entry: dict) -> None:
    import yaml
    path = config.CONFIGS / "variants.yaml"
    doc = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    doc.setdefault(model, {})[name] = entry
    path.write_text("# Variants built by the lab (lab convert / lab quantize). Generated; edit with care.\n"
                    + yaml.safe_dump(doc, sort_keys=False))


@app.command()
def convert(model: str, outtype: str = typer.Option("bf16", help="bf16 | f16")) -> None:
    """HF safetensors (hf/<dir>, from `lab fetch-hf`) -> models/<model>/<model>-BF16.gguf, registered as a variant."""
    if outtype not in ("bf16", "f16"):
        raise typer.BadParameter("outtype must be bf16 or f16")
    src = model_cfg(model).get("hf_source") or {}
    if not (config.LAB_DIR / "hf" / src.get("dir", "-")).exists():
        raise typer.BadParameter(f"run `lab fetch-hf {model}` first")
    name = outtype.upper()
    rel = f"{model}/{model}-{name}.gguf"
    (config.MODELS / model).mkdir(parents=True, exist_ok=True)
    with gpu.gpu_lock(config.GPU_LOCK, f"convert {model}"):
        r = _tools_cpu(["python", "/src/convert_hf_to_gguf.py", f"/hf/{src['dir']}", "--outtype", outtype,
                        "--outfile", f"/models/{rel}"], rw_models=True)
    (config.LOGS / f"convert-{model}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise typer.Exit(f"convert failed ({r.returncode}); see logs/convert-{model}.log")
    path = config.MODELS / rel
    _register_variant(model, name, {"file": rel, "kind": "source", "from": f"{src['repo']}@{src['revision'][:8]}",
                                    "sha256": fetch_mod.sha256_cached(path), "bytes": path.stat().st_size,
                                    "created": _utc()})
    typer.echo(f"{model}/{name}: {rel} ({path.stat().st_size / 1e9:.2f} GB)")


def _container_path(rel: str) -> str:
    """Repo-relative corpus path -> its path in the tools container (data/ -> /data, calib/ -> /calib)."""
    for host, cont in (("data/", "/data/"), ("calib/", "/calib/")):
        if rel.startswith(host):
            return cont + rel.removeprefix(host)
    raise typer.BadParameter(f"corpus must be under data/ or calib/: {rel}")


@app.command()
def imatrix(model: str, ref: str, corpus: str = typer.Option("data/bringup/calib_code.txt"),
            chunks: int = 64, name: str = typer.Option("bringup", help="imatrix-<name>.gguf")) -> None:
    """Importance matrix from REF over a calibration corpus (GPU). Never use the KLD held-out corpus here."""
    from . import kld as kld_mod
    v = variant_cfg(model, ref)
    if "heldout" in corpus:
        raise typer.BadParameter("calibration corpus must not be the held-out KLD corpus")
    out = f"/models/{model}/imatrix-{name}.gguf"
    with gpu.gpu_lock(config.GPU_LOCK, f"imatrix {model}/{ref}"):
        server.stop()
        gpu.assert_gpu_free(allow_llama_server=False)
        r = kld_mod.run_tools(["llama-imatrix", "-m", f"/models/{v['file']}", "-f", _container_path(corpus),
                               "-o", out, "-c", "512", "--chunks", str(chunks), "-ngl", "999"])
    (config.LOGS / f"imatrix-{model}-{name}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise typer.Exit(f"imatrix failed ({r.returncode}); see logs/imatrix-{model}-{name}.log")
    typer.echo(f"ok models/{model}/imatrix-{name}.gguf")


def _quantize_cmd(model: str, source: str, recipe: dict, out_rel: str | None) -> tuple[list[str], dict]:
    from . import gguf_info, recipe as recipe_mod
    src = variant_cfg(model, source)
    inv = gguf_info.read_gguf(config.MODELS / src["file"])
    comp = recipe_mod.compile_recipe(recipe, inv)
    if comp["needs_imatrix"]:
        raise typer.BadParameter(f"types {comp['needs_imatrix']} need an importance matrix; pick one")
    rdir = config.LAB_DIR / "work" / "recipes"
    rdir.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:10]
    (rdir / f"{tag}.txt").write_text(comp["tensor_type_file"])
    args = []
    for a in comp["args"]:
        args.append(f"/models/{model}/{a}" if a.endswith(".gguf") else a)
    requant = any(t["quantizable"] and t["type"] not in ("f16", "bf16", "f32") for t in inv["tensors"])
    cmd = ["llama-quantize", *(["--allow-requantize"] if requant else []), *args]
    if comp["tensor_type_file"].strip():
        cmd += ["--tensor-type-file", f"/work/recipes/{tag}.txt"]
    if out_rel is None:
        cmd += ["--dry-run", f"/models/{src['file']}", comp["ftype"]]
    else:
        cmd += [f"/models/{src['file']}", f"/models/{out_rel}", comp["ftype"], "8"]
    return cmd, {"requantize": requant, "tag": tag, "source_file": src["file"]}


@app.command()
def quantize(model: str, name: str, source: str = typer.Option(..., help="source variant (BF16 ideally)"),
             recipe_json: str = typer.Option(..., "--recipe", help="recipe JSON (see harness/recipe.py)"),
             dry_run: bool = False) -> None:
    """Build an experiment variant `exp-NAME` from a recipe (or --dry-run for the exact per-tensor plan)."""
    from . import recipe as recipe_mod
    import re as _re
    if not _re.match(r"^[A-Za-z0-9._-]{1,40}$", name):
        raise typer.BadParameter("name: letters, digits, . _ - (max 40)")
    recipe = json.loads(recipe_json)
    vname = f"exp-{name}"
    out_rel = None if dry_run else f"{model}/{model}-{vname}.gguf"
    cmd, info = _quantize_cmd(model, source, recipe, out_rel)
    if dry_run:
        r = _tools_cpu(cmd, timeout_s=600)
        typer.echo(json.dumps(recipe_mod.parse_dry_run(r.stdout + r.stderr) | {"ok": r.returncode == 0,
                                                                              "requantize": info["requantize"]}))
        return
    with gpu.gpu_lock(config.GPU_LOCK, f"quantize {model}/{vname}"):
        r = _tools_cpu(cmd, rw_models=True)
    log = config.LOGS / f"quantize-{model}-{vname}.log"
    log.write_text(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    if r.returncode != 0:
        raise typer.Exit(f"quantize failed ({r.returncode}); see {log}")
    path = config.MODELS / out_rel
    dr = recipe_mod.parse_dry_run(r.stdout + r.stderr)
    _register_variant(model, vname, {"file": out_rel, "kind": "experiment", "source": source, "recipe": recipe,
                                     "requantized": info["requantize"], "sha256": fetch_mod.sha256_cached(path),
                                     "bytes": path.stat().st_size, "bpw": dr.get("bpw"), "created": _utc()})
    typer.echo(f"{model}/{vname}: {out_rel} ({path.stat().st_size / 1e9:.3f} GB, {dr.get('bpw')} BPW)")


TRAIN_IMAGE = "codequant/train:1"


@app.command()
def train(model: str, run: str = typer.Option(..., help="run name (letters, digits, . _ -)"),
          dataset: str = typer.Option(..., help="data/finetune/<dataset>.jsonl"),
          params: str = typer.Option("{}", help="JSON training settings (harness/finetune.py)"),
          base_variant: str = typer.Option("Q8_0", help="GGUF the adapter is served on top of")) -> None:
    """LoRA/QLoRA fine-tune of MODEL's HF weights; converts the adapter to GGUF and registers variant lora-RUN."""
    import re as _re
    from . import finetune
    if not _re.match(r"^[A-Za-z0-9._-]{1,40}$", run) or not _re.match(r"^[A-Za-z0-9._-]{1,60}$", dataset):
        raise typer.BadParameter("run/dataset: letters, digits, . _ -")
    src = model_cfg(model).get("hf_source") or {}
    base_dir = config.LAB_DIR / "hf" / src.get("dir", "-")
    if not base_dir.exists():
        raise typer.BadParameter(f"run `lab fetch-hf {model}` first")
    ds = config.DATA / "finetune" / f"{dataset}.jsonl"
    finetune.validate_dataset(ds.read_text())
    P = finetune.validate_params(json.loads(params))
    variant_cfg(model, base_variant)
    out = config.LAB_DIR / "work" / "train" / run
    if (out / "adapter").exists():
        raise typer.BadParameter(f"run {run!r} already exists; pick a new name")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"base_dir": "/base", "dataset": f"/data/{dataset}.jsonl",
                                                 "out_dir": "/out", "params": P, "model": model,
                                                 "base_variant": base_variant, "dataset_name": dataset}, indent=1))
    with gpu.gpu_lock(config.GPU_LOCK, f"train {model}/{run}"):
        server.stop()
        gpu.assert_gpu_free(allow_llama_server=False)
        tname = dockrun.new_name("cq-train")
        r = dockrun.run_owned(["docker", "run", "--rm", "--name", tname, "--gpus", "all", "--user", "1000:1000",
                            "-e", "HOME=/tmp",
                            "-e", "HF_HUB_OFFLINE=1", "--shm-size", "2g",
                            "-v", f"{base_dir}:/base:ro", "-v", f"{config.DATA / 'finetune'}:/data:ro",
                            "-v", f"{out}:/out", "-v", f"{config.LAB_DIR / 'harness'}:/lab/harness:ro",
                            TRAIN_IMAGE, "python", "/lab/harness/train/train_lora.py", "/out/config.json"],
                           tname, capture_output=True, text=True)
        (out / "container.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0 or not (out / "adapter").exists():
            raise typer.Exit(f"training failed ({r.returncode}); see work/train/{run}/log.jsonl")
        lora_rel = f"{model}/lora-{run}.gguf"
        c = _tools_cpu(["python", "/src/convert_lora_to_gguf.py", f"/work/train/{run}/adapter", "--base",
                        f"/hf/{src['dir']}", "--outfile", f"/models/{lora_rel}", "--outtype", "f16"], rw_models=True)
        (out / "convert.log").write_text(c.stdout + c.stderr)
        if c.returncode != 0:
            raise typer.Exit(f"adapter conversion failed ({c.returncode}); see work/train/{run}/convert.log")
    base = variant_cfg(model, base_variant)
    _register_variant(model, f"lora-{run}", {"file": base["file"], "lora": lora_rel, "kind": "lora",
                                             "base_variant": base_variant, "dataset": dataset, "run": run,
                                             "params": P, "created": _utc()})
    typer.echo(f"{model}/lora-{run}: adapter {lora_rel} on {base_variant}")


def main() -> None:  # pragma: no cover
    try:
        app()
    except (gpu.GpuBusy, server.ServerMismatch, server.ServerStartError, fetch_mod.ChecksumMismatch) as e:
        typer.echo(f"error: {e}", err=True)
        sys.exit(2)


if __name__ == "__main__":  # pragma: no cover
    main()

"""CodeQuant Lab test runner — local web UI.  `lab ui` -> http://127.0.0.1:8090/?t=<token>

Security (plan §4.3): binds 127.0.0.1 only; every /api call needs the per-start random token in the
X-Lab-Token header (custom header => browsers block cross-site calls) and a 127.0.0.1/localhost Host header
(DNS-rebinding guard). Jobs are an allow-list of `lab` subcommands built by api.build_job_argv — never a shell.
"""
from __future__ import annotations

import json
import re
import secrets
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import config
from . import api

STATIC = Path(__file__).resolve().parent / "static"
JOB_LOGS = config.LOGS / "ui-jobs"


class JobQueue:
    def __init__(self):
        self.jobs: list[dict] = []
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, spec: dict, argv: list[str]) -> dict:
        job = {"id": uuid.uuid4().hex[:8], "spec": spec, "argv": argv, "status": "queued",
               "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "exit": None, "waiting_for": None}
        with self.lock:
            self.jobs.append(job)
        return job

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            for j in self.jobs:
                if j["id"] == job_id:
                    if j["status"] == "queued":
                        j["status"] = "cancelled"
                        return True
                    if j["status"] == "running" and self.proc:
                        self.proc.terminate()
                        j["status"] = "cancelling"
                        return True
        return False

    def _loop(self):
        JOB_LOGS.mkdir(parents=True, exist_ok=True)
        while True:
            with self.lock:
                job = next((j for j in self.jobs if j["status"] == "queued"), None)
            if not job:
                time.sleep(1)
                continue
            holder = api.lock_holder(config.GPU_LOCK)
            if holder and job["argv"][0] != "stop":
                job["waiting_for"] = holder.get("job")
                time.sleep(3)
                continue
            job["waiting_for"] = None
            job["status"] = "running"
            job["started"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            log = JOB_LOGS / f"{job['id']}.log"
            with open(log, "w") as lf:
                self.proc = subprocess.Popen(["uv", "run", "lab", *job["argv"]], cwd=config.LAB_DIR, stdout=lf,
                                             stderr=subprocess.STDOUT)
                rc = self.proc.wait()
            self.proc = None
            job["exit"] = rc
            job["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            job["status"] = "cancelled" if job["status"] == "cancelling" else ("done" if rc == 0 else "failed")


def _options() -> dict:
    from ..lab import SUITES
    from . import exp_api
    suites = [{"id": s, "label": api.SUITE_LABELS.get(s, s), "size": api.SUITE_SIZES.get(s)} for s in SUITES]
    suites.append({"id": "perf", "label": api.SUITE_LABELS["perf"], "size": None})
    return {"models": exp_api.models_info(), "suites": suites}


def _job_models() -> dict:
    from . import exp_api
    models = config.load_yaml("models.yaml").get("models", {})
    return {name: {"variants": exp_api.all_variants(name)} for name in models}


def _llm_state() -> dict:
    r = subprocess.run(["docker", "inspect", "-f", "{{json .State}}|{{json .Config.Cmd}}", "codequant-lab-llm-1"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"running": False}
    state, cmd = r.stdout.strip().split("|", 1)
    st, cmd = json.loads(state), json.loads(cmd) or []
    arg = lambda flag: cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None  # noqa: E731
    model = arg("-m")
    return {"running": st.get("Running", False), "health": (st.get("Health") or {}).get("Status"),
            "model_file": model.removeprefix("/models/") if model else None, "ctx": arg("-c"),
            "kv": arg("--cache-type-k")}


def _external_progress(lock: dict | None) -> tuple[list[dict], str]:
    """Progress for a bench started outside the UI, parsed from the GPU-lock holder ("bench m/v s1,s2")."""
    job = (lock or {}).get("job", "")
    parts = job.split()
    if len(parts) != 3 or parts[0] != "bench" or "/" not in parts[1]:
        return [], ""
    model, variant = parts[1].split("/", 1)
    try:
        return [api.suite_progress(config.RESULTS, model, variant, s, None) for s in parts[2].split(",")], job
    except ValueError:
        return [], ""


def make_handler(token: str, port: int, queue: JobQueue):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CodeQuantLab/1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline' "
                             "https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                             "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=str).encode())

        def _guard(self) -> bool:
            if not api.host_allowed(self.headers.get("Host"), port):
                self._json({"error": "bad host"}, 403)
                return False
            if self.path.startswith("/api/") and not api.token_ok(self.headers.get("X-Lab-Token"), token):
                self._json({"error": "missing or wrong token: open the URL printed by `lab ui`"}, 401)
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                m = re.match(r"^/static/([a-z0-9_-]+)\.(js|css)$", u.path)
                if m:
                    f = STATIC / f"{m.group(1)}.{m.group(2)}"
                    if not f.exists():
                        return self._json({"error": "not found"}, 404)
                    ctype = "text/javascript; charset=utf-8" if m.group(2) == "js" else "text/css; charset=utf-8"
                    return self._send(200, f.read_bytes(), ctype)
                from . import exp_api
                if u.path == "/api/exp/inventory":
                    return self._json(exp_api.inventory(q["model"], q["variant"]))
                if u.path == "/api/datasets":
                    return self._json(exp_api.datasets())
                if u.path == "/api/datasets/preview":
                    return self._json(exp_api.dataset_preview(q["name"]))
                if u.path == "/api/experiments":
                    return self._json(exp_api.experiments(q.get("model")))
                if u.path == "/api/ft/runs":
                    return self._json(exp_api.ft_runs())
                if u.path == "/api/ft/log":
                    return self._json(exp_api.ft_log(q["run"]))
                if u.path == "/api/play/state":
                    from ..perf import llama_server_vram_mib
                    return self._json({"llm": _llm_state(), "lock": api.lock_holder(config.GPU_LOCK),
                                       "vram_mib": llama_server_vram_mib()})
                if u.path == "/api/options":
                    return self._json(_options())
                if u.path == "/api/status":
                    jobs = queue.jobs[-30:]
                    running = next((j for j in reversed(jobs) if j["status"] in ("running", "cancelling")), None)
                    prog = []
                    if running and running["argv"][0] == "bench":
                        sp = running["spec"]
                        prog = [api.suite_progress(config.RESULTS, sp["model"], sp["variant"], s,
                                                   int(sp["limit"]) if sp.get("limit") else None)
                                for s in sp["suites"]]
                    lock = api.lock_holder(config.GPU_LOCK)
                    external, ext_job = ([], "") if running else _external_progress(lock)
                    return self._json({"gpu": api.gpu_rows(config.GPU_CSV, last=int(q.get("last", 300))),
                                       "lock": lock, "llm": _llm_state(),
                                       "jobs": jobs, "progress": prog, "external": external, "external_job": ext_job,
                                       "log": api.tail(JOB_LOGS / f"{running['id']}.log", 40) if running else ""})
                if u.path == "/api/results":
                    return self._json(api.results_index(config.RESULTS))
                if u.path == "/api/samples":
                    return self._json(api.samples(config.RESULTS, q["model"], q["variant"], q["suite"]))
                if u.path == "/api/compare":
                    return self._json(api.compare(config.RESULTS, q["model"], q["suite"], q["a"], q["b"]))
                if u.path == "/api/job_log":
                    jid = q.get("id", "")
                    if not jid.isalnum():
                        raise ValueError("bad job id")
                    return self._json({"log": api.tail(JOB_LOGS / f"{jid}.log", 400)})
                self._json({"error": "not found"}, 404)
            except (ValueError, KeyError, FileNotFoundError) as e:
                self._json({"error": str(e)}, 400)

        def do_POST(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0) or 0)
                if n > 60 * 2**20:
                    return self._json({"error": "request too large (60 MB max)"}, 413)
                body = json.loads(self.rfile.read(n) or b"{}")
                from . import exp_api
                if u.path == "/api/exp/estimate":
                    return self._json(exp_api.estimate(body))
                if u.path == "/api/exp/dryrun":
                    return self._json(exp_api.dryrun(body))
                if u.path == "/api/play":
                    code, out = exp_api.play(body, _llm_state())
                    return self._json(out, code)
                if u.path == "/api/datasets":
                    return self._json(exp_api.save_dataset(body))
                if u.path == "/api/ft/stop":
                    return self._json(exp_api.ft_stop(str(body.get("run", ""))))
                if u.path == "/api/jobs":
                    from ..lab import SUITES
                    models = _job_models()
                    spec = dict(body)
                    suites = [s for s in spec.get("suites", []) if s != "perf"]
                    jobs = []
                    if suites or spec.get("cmd") != "bench":
                        argv = api.build_job_argv({**spec, "suites": suites}, models=models, suites=set(SUITES))
                        jobs.append(queue.submit({**spec, "suites": suites}, argv))
                    if spec.get("cmd") == "bench" and "perf" in spec.get("suites", []):
                        argv = api.build_job_argv({"cmd": "perf", "model": spec.get("model"),
                                                   "variant": spec.get("variant")}, models=models, suites=set(SUITES))
                        jobs.append(queue.submit({"cmd": "perf", "model": spec["model"], "variant": spec["variant"]}, argv))
                    return self._json({"jobs": jobs})
                if u.path == "/api/cancel":
                    return self._json({"ok": queue.cancel(str(body.get("id", "")))})
                self._json({"error": "not found"}, 404)
            except (ValueError, json.JSONDecodeError, KeyError) as e:
                self._json({"error": str(e)}, 400)

    return Handler


def serve(port: int = 8090) -> None:
    # Reuse the token across restarts so a bookmarked link keeps working; the file is readable by this user only.
    tok_file = config.LAB_DIR / "work" / "ui-token"
    tok_file.parent.mkdir(exist_ok=True)
    if tok_file.exists() and len(tok_file.read_text().strip()) >= 20:
        token = tok_file.read_text().strip()
    else:
        old_url = config.LAB_DIR / "work" / "ui-url.txt"
        prev = old_url.read_text().strip().split("#t=")[-1] if old_url.exists() else ""
        token = prev if len(prev) >= 20 else secrets.token_urlsafe(18)
        tok_file.write_text(token + "\n")
    tok_file.chmod(0o600)
    queue = JobQueue()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(token, port, queue))
    url = f"http://127.0.0.1:{port}/#t={token}"
    (config.LAB_DIR / "work").mkdir(exist_ok=True)
    (config.LAB_DIR / "work" / "ui-url.txt").write_text(url + "\n")
    print(f"CodeQuant Lab test runner: {url}", flush=True)
    httpd.serve_forever()

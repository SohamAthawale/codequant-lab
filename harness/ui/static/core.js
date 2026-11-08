// LLM Experiment Bench: shared helpers, tab navigation, GPU strip and activity bar.
window.LAB = (() => {
  let token = null, startView = null;
  const tm = location.hash.match(/t=([A-Za-z0-9_-]+)/);
  const vm = location.hash.match(/[#&]v=([a-z]+)/);
  if (vm) startView = vm[1];
  if (tm) { token = tm[1]; try { sessionStorage.setItem("cq-token", token); } catch (e) {} history.replaceState(null, "", location.pathname); }
  if (!token) { try { token = sessionStorage.getItem("cq-token"); } catch (e) {} }

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x, d = 1) => (x == null || isNaN(x)) ? "–" : (100 * x).toFixed(d) + "%";
  const gib = (mib) => (mib == null || isNaN(mib)) ? "–" : (mib / 1024).toFixed(2) + " GiB";
  async function api(path, opts = {}) {
    const r = await fetch(path, { ...opts, headers: { "X-Lab-Token": token || "", "Content-Type": "application/json", ...(opts.headers || {}) } });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
    return j;
  }
  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
  function chip(el, cls, text) { if (!el) return; el.className = "chip " + cls; el.innerHTML = `<i></i>${esc(text)}`; el.title = text; }
  function spark(svg, vals, lo, hi) {
    const w = +svg.getAttribute("width"), h = +svg.getAttribute("height");
    if (!vals.length) { svg.innerHTML = ""; return; }
    const x = (i) => (vals.length === 1 ? w - 3 : (i / (vals.length - 1)) * (w - 4)) + 1;
    const y = (v) => h - 2 - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * (h - 4);
    const pts = vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    svg.innerHTML = `<polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-linejoin="round"/>` +
      `<circle cx="${x(vals.length - 1).toFixed(1)}" cy="${y(vals[vals.length - 1]).toFixed(1)}" r="2.2" fill="var(--accent)"/>`;
  }
  // ---- tooltip for any [data-tip] -------------------------------------------------------------------------------
  const tip = document.createElement("div"); tip.id = "tip"; tip.hidden = true; document.body.appendChild(tip);
  document.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-tip]"); if (t) { tip.textContent = t.dataset.tip; tip.hidden = false; } });
  document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-tip]")) tip.hidden = true; });
  document.addEventListener("mousemove", (e) => {
    if (tip.hidden) return;
    const x = Math.min(window.innerWidth - tip.offsetWidth - 8, e.clientX + 14), y = Math.min(window.innerHeight - tip.offsetHeight - 8, e.clientY + 14);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  });

  // ---- state + subscriptions -------------------------------------------------------------------------------------
  const state = { options: { models: [], suites: [] }, status: null };
  const subs = { status: [], options: [], view: [] };
  const on = (k, f) => subs[k].push(f);
  async function reloadOptions() {
    state.options = await api("/api/options");
    subs.options.forEach((f) => { try { f(state.options); } catch (e) { console.error(e); } });
    return state.options;
  }
  async function submitJob(spec, msgEl) {
    try {
      const r = await post("/api/jobs", spec);
      if (msgEl) { msgEl.className = "msg ok"; msgEl.textContent = "Queued: lab " + r.jobs.map((j) => j.argv.join(" ")).join(" ; "); }
      poll();
      return r;
    } catch (e) { if (msgEl) { msgEl.className = "msg"; msgEl.textContent = e.message; } throw e; }
  }
  function modelSelect(sel, filter) {
    const old = sel.value;
    const models = state.options.models.filter(filter || (() => true));
    sel.innerHTML = models.map((m) => `<option>${esc(m.model)}</option>`).join("");
    const pref = models.find((m) => m.model === old) || models.find((m) => m.model.includes("1.5b")) || models[0];
    if (pref) sel.value = pref.model;
  }
  function variantSelect(sel, model, filter) {
    const m = state.options.models.find((x) => x.model === model);
    const old = sel.value;
    const vs = m ? m.variants.filter((v) => !filter || filter(v, m)) : [];
    sel.innerHTML = vs.map((v) => `<option value="${esc(v)}">${esc(v)}${m.kinds[v] && m.kinds[v] !== "download" ? " · " + esc(m.kinds[v]) : ""}</option>`).join("");
    if (vs.includes(old)) sel.value = old;
  }

  // ---- navigation ----------------------------------------------------------------------------------------------
  const VIEWS = ["experiments", "tests", "quantize", "runtime", "finetune"];
  function show(view) {
    if (!VIEWS.includes(view)) view = "tests";
    document.querySelectorAll("section[data-view]").forEach((s) => { s.hidden = s.dataset.view !== view; });
    document.querySelectorAll("nav.tabsbar button").forEach((b) => b.setAttribute("aria-current", b.dataset.go === view ? "page" : "false"));
    if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
    try { localStorage.setItem("cq-view", view); } catch (e) {}
    subs.view.forEach((f) => f(view));
  }
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-go]"); if (b) show(b.dataset.go); });
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));

  // ---- polling: GPU strip + activity ------------------------------------------------------------------------------
  async function poll() {
    let st;
    try { st = await api("/api/status?last=120"); } catch (e) { chip($("c-llm"), "err", e.message); return; }
    state.status = st;
    const g = st.gpu, last = g[g.length - 1];
    if (last) {
      $("g-temp").textContent = last.temp.toFixed(0); $("g-power").textContent = last.power.toFixed(0);
      $("g-vram").textContent = (last.vram / 1024).toFixed(1); $("g-vram-t").textContent = `/ ${(last.vram_total / 1024).toFixed(1)} GiB`;
      $("g-util").textContent = last.util.toFixed(0); $("g-sm").textContent = last.sm.toFixed(0);
      spark($("sp-temp"), g.map((r) => r.temp), 30, 95); spark($("sp-power"), g.map((r) => r.power), 0, last.power_limit || 180);
      const thr = last.throttle.filter((t) => t !== "applications_clocks_setting");
      chip($("c-throttle"), thr.length ? "busy" : "on", thr.length ? "limited: " + thr.join(", ").replace(/_/g, " ") : "clocks unthrottled");
    }
    const llm = st.llm;
    chip($("c-llm"), llm.running ? (llm.health === "healthy" ? "on" : "busy") : "",
      llm.running ? `loaded: ${(llm.model_file || "").split("/").pop()} · ${llm.ctx || "?"} ctx · KV ${llm.kv || "?"}` : "no model loaded");
    chip($("c-lock"), st.lock ? "busy" : "on", st.lock ? `GPU busy: ${st.lock.job}` : "GPU free");
    const run = st.jobs.slice().reverse().find((j) => ["running", "cancelling"].includes(j.status));
    const queued = st.jobs.filter((j) => j.status === "queued").length;
    const a = $("activity");
    if (run) {
      const p = (st.progress || [])[0];
      const tot = p ? (p.total || 0) : 0, done = p ? p.done : 0;
      a.innerHTML = `<span class="pill running">running</span><code>lab ${esc(run.argv.join(" "))}</code>` +
        (tot ? `<span class="mini" aria-hidden="true"><div style="width:${(100 * done / tot).toFixed(1)}%"></div></span><span>${done}/${tot}</span>` : "") +
        (queued ? `<span>${queued} queued</span>` : "") + `<button class="ghost" data-go="tests">Details</button>`;
    } else if (st.lock) {
      a.innerHTML = `<span class="pill running">busy</span><span>GPU held by <code>${esc(st.lock.job)}</code></span>` + (queued ? `<span>${queued} queued</span>` : "");
    } else {
      a.innerHTML = queued ? `<span>${queued} queued</span>` : "";
    }
    subs.status.forEach((f) => { try { f(st); } catch (e) { console.error(e); } });
  }

  function boot() {
    if (!token) {
      document.querySelector("main").innerHTML = `<section class="panel"><h2>Open the full link</h2><p>This page needs the link printed by <code>uv run lab ui</code> (it ends with <code>#t=…</code>). The same link is saved in <code>work/ui-url.txt</code>.</p></section>`;
      return;
    }
    let start = startView || location.hash.slice(1);
    if (!VIEWS.includes(start)) { try { start = localStorage.getItem("cq-view") || "tests"; } catch (e) { start = "tests"; } }
    show(start);
    reloadOptions().catch((e) => chip($("c-llm"), "err", e.message));
    poll(); setInterval(poll, 2000);
  }
  return { $, esc, pct, gib, api, post, chip, spark, state, on, reloadOptions, submitJob, modelSelect, variantSelect, show, poll, boot };
})();

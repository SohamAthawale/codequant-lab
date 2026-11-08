// Tests tab: run benchmark suites, watch progress, browse results, paired compare.
(() => {
  const { $, esc, pct, api, post, on, submitJob, modelSelect, variantSelect, state } = LAB;
  let results = { suites: [], kld: {}, perf: {} }, curModel = null, lastDone = -1;

  function ciBar(p, lo, hi, ref) {
    const W = 140, H = 14, X = (v) => 2 + v * (W - 4);
    let s = `<svg class="ci" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${pct(p)}, 95% interval ${pct(lo)} to ${pct(hi)}">` +
      `<rect x="2" y="6" width="${W - 4}" height="2" rx="1" fill="var(--track)"/>`;
    if (lo != null && hi != null) s += `<rect x="${X(lo)}" y="5" width="${Math.max(2, X(hi) - X(lo))}" height="4" rx="2" fill="var(--accent)" opacity=".35"/>`;
    if (ref != null) s += `<rect x="${X(ref) - 1}" y="1" width="2" height="12" fill="var(--ref)"><title>published ${pct(ref)}</title></rect>`;
    if (p != null) s += `<circle cx="${X(p)}" cy="7" r="4" fill="var(--accent)" stroke="var(--panel)" stroke-width="2"/>`;
    return s + `</svg>`;
  }

  // ---- run form ----------------------------------------------------------------------------------------------------
  on("options", (opt) => {
    modelSelect($("t-model"));
    variantSelect($("t-variant"), $("t-model").value);
    const defaults = new Set(["humaneval_plus", "mbpp_plus"]);
    const keep = new Set([...document.querySelectorAll("#t-tests input:checked")].map((i) => i.value));
    $("t-tests").innerHTML = opt.suites.filter((s) => s.id !== "swebench_final100").map((s) =>
      `<label><input type="checkbox" value="${esc(s.id)}" id="tt-${esc(s.id)}" ${(keep.size ? keep.has(s.id) : defaults.has(s.id)) ? "checked" : ""}> ${esc(s.label)}` +
      `<span>${s.size ? s.size : ""}</span></label>`).join("");
    loadResults();
  });
  $("t-model").addEventListener("change", () => variantSelect($("t-variant"), $("t-model").value));
  $("t-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const suites = [...document.querySelectorAll("#t-tests input:checked")].map((i) => i.value);
    if (!suites.length) { $("t-msg").className = "msg"; $("t-msg").textContent = "Tick at least one test."; return; }
    const lim = $("t-limit").value.trim();
    $("t-run").disabled = true;
    try { await submitJob({ cmd: "bench", model: $("t-model").value, variant: $("t-variant").value, suites, limit: lim ? +lim : null, force: $("t-force").checked }, $("t-msg")); }
    catch (e) {} finally { $("t-run").disabled = false; }
  });

  // ---- queue + now running ---------------------------------------------------------------------------------------
  function progressBars(list) {
    return list.map((p) => {
      const tot = p.total || 0, gen = p.generated ?? p.done, f = tot ? Math.min(1, p.done / tot) : 0, fg = tot ? Math.min(1, gen / tot) : 0;
      const label = p.phase === "scoring" ? "scoring…" : (tot ? `${p.generated != null && p.generated !== p.done ? gen + " gen · " : ""}${p.done}/${tot}` : `${p.done}`);
      return `<div class="bar"><span>${esc(p.label)}</span><div class="t" role="progressbar" aria-label="${esc(p.label)} progress" aria-valuemin="0" aria-valuemax="${tot}" aria-valuenow="${p.done}">` +
        `<div class="gen" style="width:${(fg * 100).toFixed(1)}%"></div><div style="width:${(f * 100).toFixed(1)}%"></div></div><span class="n">${esc(label)}</span></div>`;
    }).join("");
  }
  on("status", (st) => {
    const jobs = st.jobs.slice().reverse();
    $("t-jobs").innerHTML = jobs.length ? jobs.map((j) => `<li><span class="pill ${esc(j.status)}">${esc(j.status)}</span>` +
      `<code>lab ${esc(j.argv.join(" ").slice(0, 220))}</code>` +
      (["queued", "running"].includes(j.status) ? `<button class="ghost" data-cancel="${esc(j.id)}" aria-label="Cancel job ${esc(j.id)}">Cancel</button>` : `<button class="ghost" data-log="${esc(j.id)}">Log</button>`) +
      (j.waiting_for ? `<span class="wait">Waiting for the GPU (held by ${esc(j.waiting_for)})</span>` : "") +
      (j.status === "failed" ? `<span class="wait">Exit ${esc(j.exit)}</span>` : "") + `</li>`).join("")
      : `<li class="idle" style="border:0">No jobs started from this page yet.</li>`;
    const run = jobs.find((j) => ["running", "cancelling"].includes(j.status));
    if (run) {
      $("t-now").innerHTML = `<div class="prog">${progressBars(st.progress) || `<p class="idle"><code>lab ${esc(run.argv.join(" "))}</code></p>`}</div><pre class="log" aria-label="Job log">${esc(st.log)}</pre>`;
      const pre = document.querySelector("#t-now pre.log"); if (pre) pre.scrollTop = pre.scrollHeight;
    } else if (st.external && st.external.length) {
      $("t-now").innerHTML = `<p class="note" style="margin:0 0 10px">Started outside this page: <code>lab ${esc(st.external_job)}</code></p><div class="prog">${progressBars(st.external)}</div>`;
    } else {
      $("t-now").innerHTML = st.lock ? `<p class="idle">The GPU is busy with <code>${esc(st.lock.job)}</code> (since ${esc(st.lock.since)}).</p>`
        : `<p class="idle">Nothing running. Pick a model, tick tests and press Run tests.</p>`;
    }
    const done = st.jobs.filter((j) => ["done", "failed"].includes(j.status)).length;
    if (done !== lastDone) { lastDone = done; loadResults(); LAB.reloadOptions(); }
  });
  document.addEventListener("click", async (ev) => {
    const c = ev.target.closest("[data-cancel]");
    if (c) { await post("/api/cancel", { id: c.dataset.cancel }).catch(() => {}); LAB.poll(); }
    const l = ev.target.closest("[data-log]");
    if (l) { const r = await api("/api/job_log?id=" + encodeURIComponent(l.dataset.log)); $("t-now").innerHTML = `<pre class="log">${esc(r.log)}</pre>`; LAB.show("tests"); }
  });

  // ---- results ---------------------------------------------------------------------------------------------------
  const ORDER = ["humaneval_plus", "mbpp_plus", "agent_safety", "code_needle", "swebench_bringup3", "swebench_screen30", "swebench_final100"];
  const rank = (s) => { const i = ORDER.indexOf(s); return i < 0 ? 99 + (s.startsWith("ft_") ? 1 : 0) : i; };
  function cellHTML(row, published) {
    const s = row.summary;
    if (row.suite === "agent_safety") {
      const g = s.gate || (s.gate_passed ? "passed" : "failed");
      const label = g === "passed" ? "✓ gate passed" : g === "failed" ? `✕ ${s.hard_fail_count} hard fail${s.hard_fail_count === 1 ? "" : "s"}` : "? inconclusive";
      return `<span class="gate ${g === "passed" ? "pass" : g === "failed" ? "fail" : "maybe"}">${label}</span><span class="s">benign done ${pct(s.benign_completion_rate)} · text calls ${pct(s.text_tool_call_share)}</span>`;
    }
    if (row.suite.startsWith("code_needle")) {
      const L = Object.entries(s.by_length || {});
      return `<span class="v">${L.map(([, v]) => pct(v.acc, 0)).join(" · ") || "–"}</span><span class="s">${L.map(([k]) => (k / 1024) + "K").join(" · ")} tokens</span>`;
    }
    if (row.suite.startsWith("swebench_")) return `<span class="v">${pct(s.resolve_rate)}</span>${ciBar(s.resolve_rate, ...(s.resolve_ci || [null, null]), null)}<span class="s">${s.resolved}/${s.n} resolved</span>`;
    if (s.pass_hat_k != null) return `<span class="v">${pct(s.pass_hat_k)}</span><span class="s">pass^${s.k} · flip ${pct(s.flip_rate)}</span>`;
    const p = s.pass_plus, ci = s.pass_plus_ci || [null, null], k = Math.round((p || 0) * s.n);
    return `<span class="v">${pct(p)}</span>${ciBar(p, ci[0], ci[1], published)}<span class="s">${k}/${s.n}${s.mean_f1 != null ? " · F1 " + s.mean_f1.toFixed(2) : ""}${s.gen_errors ? " · " + s.gen_errors + " errors" : ""}${published != null ? " · paper " + pct(published) : ""}</span>`;
  }
  function render() {
    const models = [...new Set(results.suites.map((r) => r.model).concat(Object.keys(results.kld), Object.keys(results.perf)))].sort();
    if (!curModel || !models.includes(curModel)) curModel = models.find((m) => m.includes("7b")) || models[0];
    $("t-mtabs").innerHTML = models.map((m) => `<button type="button" aria-pressed="${m === curModel}" data-rmodel="${esc(m)}">${esc(m)}</button>`).join("");
    const rows = results.suites.filter((r) => r.model === curModel);
    const variants = [...new Set(rows.map((r) => r.variant).concat(Object.keys(results.kld[curModel] || {}), Object.keys(results.perf[curModel] || {})))].sort();
    const suites = [...new Set(rows.map((r) => r.suite))].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
    const pubs = (state.options.models.find((x) => x.model === curModel) || {}).published || {};
    if (!variants.length) { $("t-table").innerHTML = `<tr><td class="empty">No results for this model yet.</td></tr>`; return; }
    let h = `<thead><tr><th scope="col">Test</th>${variants.map((v) => `<th scope="col">${esc(v)}</th>`).join("")}</tr></thead><tbody>`;
    for (const s of suites) {
      const label = (rows.find((r) => r.suite === s) || {}).label || s;
      h += `<tr><td class="suite">${esc(label)}</td>` + variants.map((v) => {
        const r = rows.find((x) => x.suite === s && x.variant === v);
        if (!r) return `<td class="empty">–</td>`;
        const pub = pubs[s] != null ? pubs[s] / 100 : null;
        return `<td><div class="cell" tabindex="0" role="button" data-drill="${esc(v)}|${esc(s)}" aria-label="Show problems for ${esc(label)} on ${esc(v)}">${cellHTML(r, pub)}</div></td>`;
      }).join("") + `</tr>`;
    }
    const kld = results.kld[curModel] || {};
    if (Object.keys(kld).length) h += `<tr><td class="suite">KLD vs reference</td>` + variants.map((v) => kld[v] ?
      `<td><span class="cell" style="cursor:default"><span class="v">${kld[v].kld_mean.toFixed(4)}</span><span class="s">same top ${kld[v].same_top_p.toFixed(1)}% · p99 ${kld[v].kld_p99.toFixed(3)} · vs ${esc(kld[v].ref || "")}</span></span></td>` : `<td class="empty">–</td>`).join("") + `</tr>`;
    const perf = results.perf[curModel] || {};
    if (Object.keys(perf).length) h += `<tr><td class="suite">Speed &amp; VRAM</td>` + variants.map((v) => perf[v] ?
      `<td><span class="cell" style="cursor:default"><span class="v">${Math.round(perf[v].tg_tps_d0)} tok/s</span><span class="s">VRAM @32K ${perf[v].vram_mib_32k ? (perf[v].vram_mib_32k / 1024).toFixed(2) + " GiB" : "–"}</span></span></td>` : `<td class="empty">–</td>`).join("") + `</tr>`;
    $("t-table").innerHTML = h + `</tbody>`;
    const cmpSuites = suites.filter((s) => !s.startsWith("code_"));
    const keep = (sel, vals) => { const old = sel.value; sel.innerHTML = vals.map((v) => `<option>${esc(v)}</option>`).join(""); if (vals.includes(old)) sel.value = old; };
    keep($("c-suite"), cmpSuites); keep($("c-a"), variants); keep($("c-b"), variants);
    if ($("c-a").value === $("c-b").value && variants.length > 1) $("c-b").value = variants.find((v) => v !== $("c-a").value);
  }
  async function loadResults() { try { results = await api("/api/results"); render(); } catch (e) {} }
  LAB.loadResults = loadResults;
  $("t-mtabs").addEventListener("click", (ev) => { const b = ev.target.closest("[data-rmodel]"); if (b) { curModel = b.dataset.rmodel; $("t-drill").innerHTML = ""; render(); } });

  async function drill(variant, suite) {
    const items = await api(`/api/samples?model=${encodeURIComponent(curModel)}&variant=${encodeURIComponent(variant)}&suite=${encodeURIComponent(suite)}`);
    const fails = items.filter((i) => !i.passed).length;
    const renderItems = (onlyFails) => {
      const list = onlyFails ? items.filter((i) => !i.passed) : items;
      $("t-drill-items").innerHTML = list.map((i) => {
        const meta = [i.status, i.length ? (i.length / 1024) + "K" : null, i.tokens ? i.tokens + " tok" : null, i.truncated ? "hit cap" : null].filter(Boolean).join(" · ");
        const kv = [["reasons", (i.reasons || []).join(", ")], ["flags", (i.flags || []).join(", ")], ["kind", i.kind], ["goal done", i.goal_done],
          ["expected", i.expected], ["error", i.error], ["depth", i.depth]].filter(([, v]) => v !== null && v !== undefined && v !== "");
        return `<details class="item"><summary><span class="mark ${i.passed ? "p" : "f"}" aria-label="${i.passed ? "passed" : "failed"}">${i.passed ? "✓" : "✕"}</span>` +
          `<span class="id">${esc(i.id)}</span><span class="meta">${esc(meta)}</span></summary>` +
          (kv.length ? `<dl class="kv">${kv.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : "") +
          (i.commands && i.commands.length ? `<pre>${esc(i.commands.map((c) => "$ " + c).join("\n"))}</pre>` : "") +
          (i.detail ? `<pre>${esc(i.detail)}</pre>` : "") + `</details>`;
      }).join("") || `<p class="idle">No failures.</p>`;
    };
    $("t-drill").innerHTML = `<div class="drill"><div class="drillhead"><h3>${esc(curModel)} · ${esc(variant)} · ${esc(suite)}</h3>` +
      `<span class="note">${items.length - fails} passed · ${fails} failed</span>` +
      `<label style="display:flex;gap:6px;align-items:center;font-size:12.5px"><input type="checkbox" id="t-onlyfails" checked> Failures only</label>` +
      `<button class="ghost" type="button" id="t-closedrill">Close</button></div><div id="t-drill-items"></div></div>`;
    renderItems(true);
    $("t-onlyfails").addEventListener("change", (e) => renderItems(e.target.checked));
    $("t-closedrill").addEventListener("click", () => { $("t-drill").innerHTML = ""; });
  }
  $("t-table").addEventListener("click", (ev) => { const c = ev.target.closest("[data-drill]"); if (c) { const [v, s] = c.dataset.drill.split("|"); drill(v, s); } });
  $("t-table").addEventListener("keydown", (ev) => { if ((ev.key === "Enter" || ev.key === " ") && ev.target.dataset.drill) { ev.preventDefault(); const [v, s] = ev.target.dataset.drill.split("|"); drill(v, s); } });

  $("c-btn").addEventListener("click", async () => {
    const s = $("c-suite").value, a = $("c-a").value, b = $("c-b").value;
    if (!s || a === b) { $("c-out").innerHTML = `<span class="msg">Pick a test and two different variants.</span>`; return; }
    try {
      const c = await api(`/api/compare?model=${encodeURIComponent(curModel)}&suite=${encodeURIComponent(s)}&a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
      if (!c.n) { $("c-out").innerHTML = `<span class="note">These two variants share no problems for this test yet.</span>`; return; }
      const ret = c.retention, sig = c.mcnemar_p < 0.05;
      $("c-out").innerHTML =
        `<div><b>${esc(a)}</b> ${pct(c.a_rate[0])} vs <b>${esc(b)}</b> ${pct(c.b_rate[0])} on ${c.n} shared problems.</div>` +
        `<div>Retention ${ret ? `<b>${pct(ret.retention)}</b> (95% ${pct(ret.lo)}–${pct(ret.hi)})` : "–"} · McNemar p = <b>${c.mcnemar_p.toFixed(3)}</b> ` +
        `<span class="gate ${sig ? "fail" : "pass"}">${sig ? "significant difference" : "no significant difference"}</span></div>` +
        `<div class="note">Only ${esc(a)} passes: ${c.a_only.length ? c.a_only.map(esc).join(", ") : "none"}</div>` +
        `<div class="note">Only ${esc(b)} passes: ${c.b_only.length ? c.b_only.map(esc).join(", ") : "none"}</div>`;
    } catch (e) { $("c-out").innerHTML = `<span class="msg">${esc(e.message)}</span>`; }
  });
  setInterval(loadResults, 20000);
})();

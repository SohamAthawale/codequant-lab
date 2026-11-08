// Fine-tune tab: pick or upload a chat dataset, train a LoRA adapter with a live loss curve, then compare the
// base model and the adapter on the run's held-out questions.
(() => {
  const { $, esc, pct, api, post, on, submitJob, modelSelect, variantSelect, state } = LAB;
  let curRun = null, runsCache = [];
  const TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
  $("f-targets").innerHTML = TARGETS.map((t) => `<label><input type="checkbox" value="${t}" checked> ${t}</label>`).join("");

  on("options", () => {
    modelSelect($("f-model"), (m) => m.has_hf);
    variantSelect($("f-base"), $("f-model").value, (v, m) => !m.loras[v] && m.kinds[v] !== "experiment");
    if ([...$("f-base").options].some((o) => o.value === "Q8_0")) $("f-base").value = "Q8_0";
    $("f-nohf").hidden = state.options.models.some((m) => m.has_hf);
  });
  $("f-model").addEventListener("change", () => variantSelect($("f-base"), $("f-model").value, (v, m) => !m.loras[v]));

  // ---- datasets -------------------------------------------------------------------------------------------------
  async function loadDatasets() {
    const ds = await api("/api/datasets").catch(() => []);
    const old = $("f-dataset").value;
    $("f-dataset").innerHTML = ds.map((d) => `<option value="${esc(d.name)}">${esc(d.name)}${d.error ? " (invalid)" : ` · ${d.n} examples`}</option>`).join("");
    if (ds.some((d) => d.name === old)) $("f-dataset").value = old;
    preview();
  }
  async function preview() {
    const name = $("f-dataset").value;
    if (!name) { $("f-preview").innerHTML = `<p class="idle">No datasets yet. Upload one below.</p>`; return; }
    try {
      const p = await api("/api/datasets/preview?name=" + encodeURIComponent(name));
      $("f-preview").innerHTML = `<p class="note">${p.stats.n} examples · ${p.stats.avg_chars} chars on average` +
        (p.stats.n_with_check ? ` · ${p.stats.n_with_check} with answer checks` : "") + `</p>` +
        p.examples.slice(0, 2).map((ex) => `<pre class="box">${esc(ex.messages.map((m) => `${m.role}: ${m.content}`).join("\n"))}</pre>`).join("");
    } catch (e) { $("f-preview").innerHTML = `<span class="msg">${esc(e.message)}</span>`; }
  }
  $("f-dataset").addEventListener("change", preview);
  $("f-file").addEventListener("change", () => {
    const f = $("f-file").files[0];
    if (!f) return;
    if (!$("f-newname").value) $("f-newname").value = f.name.replace(/\.jsonl?$/i, "").replace(/[^A-Za-z0-9._-]/g, "-").slice(0, 60);
    const rd = new FileReader();
    rd.onload = () => { $("f-paste").value = rd.result; };
    rd.readAsText(f);
  });
  $("f-upload").addEventListener("click", async () => {
    try {
      const r = await post("/api/datasets", { name: $("f-newname").value.trim(), content: $("f-paste").value });
      $("f-upmsg").className = "msg ok"; $("f-upmsg").textContent = `Saved ${r.name}: ${r.n} examples.`;
      await loadDatasets(); $("f-dataset").value = r.name; preview();
    } catch (e) { $("f-upmsg").className = "msg"; $("f-upmsg").textContent = e.message; }
  });

  // ---- start training -------------------------------------------------------------------------------------------
  $("f-start").addEventListener("click", () => {
    const num = (id) => +$(id).value;
    const params = { r: num("f-r"), alpha: num("f-alpha"), dropout: num("f-dropout"), lr: num("f-lr"), epochs: num("f-epochs"),
      batch: num("f-batch"), grad_accum: num("f-accum"), max_len: num("f-maxlen"), quant: $("f-quant").value,
      targets: [...document.querySelectorAll("#f-targets input:checked")].map((i) => i.value) };
    const run = $("f-run").value.trim();
    if (!/^[A-Za-z0-9._-]{1,40}$/.test(run)) { $("f-msg").className = "msg"; $("f-msg").textContent = "Name the run (letters, digits, . _ -)."; return; }
    curRun = run;
    submitJob({ cmd: "train", model: $("f-model").value, run, dataset: $("f-dataset").value, params, base_variant: $("f-base").value }, $("f-msg"));
  });

  // ---- runs + live curve ------------------------------------------------------------------------------------------
  async function loadRuns() {
    runsCache = await api("/api/ft/runs").catch(() => []);
    $("f-runs").innerHTML = runsCache.length ? runsCache.map((r) => `<li><span class="pill ${esc(r.status)}">${esc(r.status)}</span>` +
      `<code>${esc(r.run)}</code> <span class="note">${esc(r.model || "")} · ${esc(r.dataset || "")}</span>` +
      `<button class="ghost" data-frun="${esc(r.run)}">Open</button></li>`).join("") : `<li class="idle" style="border:0">No runs yet.</li>`;
    if (!curRun && runsCache[0]) curRun = runsCache[0].run;
    if (curRun) showRun(curRun);
  }
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-frun]"); if (b) { curRun = b.dataset.frun; showRun(curRun); } });

  async function showRun(run) {
    const meta = runsCache.find((r) => r.run === run) || {};
    const { entries } = await api("/api/ft/log?run=" + encodeURIComponent(run)).catch(() => ({ entries: [] }));
    const start = entries.find((e) => e.kind === "start"), steps = entries.filter((e) => e.kind === "step"),
      evals = entries.filter((e) => e.kind === "eval" && e.eval_loss != null), err = entries.find((e) => e.kind === "error"),
      done = entries.find((e) => e.kind === "done"), lastStep = steps[steps.length - 1];
    $("f-runtitle").textContent = `Run ${run}`;
    $("f-runstats").innerHTML = start ? [
      `${lastStep ? lastStep.step : 0}/${start.total_steps} steps`, lastStep ? `loss ${lastStep.loss.toFixed(3)}` : null,
      evals.length ? `held-out loss ${evals[evals.length - 1].eval_loss.toFixed(3)} (start ${evals[0].eval_loss.toFixed(3)})` : null,
      lastStep ? `${lastStep.tokens_per_s} tok/s` : null, lastStep ? `peak VRAM ${lastStep.vram_gb} GB` : null,
      `${(start.trainable_params / 1e6).toFixed(1)}M trainable of ${(start.total_params / 1e9).toFixed(2)}B`, done ? `done in ${done.seconds}s` : null,
    ].filter(Boolean).map((x) => `<span>${esc(x)}</span>`).join("") : `<span class="note">${meta.status === "starting" ? "Starting: loading the model…" : "No log yet."}</span>`;
    $("f-err").hidden = !err; $("f-err").textContent = err ? err.error : "";
    $("f-stop").hidden = meta.status !== "running";
    $("f-chart").innerHTML = lossChart(steps, evals, start ? start.total_steps : 0);
    const loraVariant = `lora-${run}`;
    const m = state.options.models.find((x) => x.model === meta.model);
    const hasLora = m && m.variants.includes(loraVariant);
    $("f-compare").hidden = !(meta.status === "done" && hasLora);
    if (meta.status === "done" && hasLora) compare(meta.model, meta.base_variant, loraVariant, run);
  }
  $("f-stop").addEventListener("click", async () => { await post("/api/ft/stop", { run: curRun }).catch(() => {}); });
  $("f-testba").addEventListener("click", () => {
    const meta = runsCache.find((r) => r.run === curRun);
    const suite = `ft_heldout@${curRun}`;
    submitJob({ cmd: "bench", model: meta.model, variant: meta.base_variant, suites: [suite] }, $("f-cmpmsg"))
      .then(() => submitJob({ cmd: "bench", model: meta.model, variant: `lora-${curRun}`, suites: [suite] }, $("f-cmpmsg")));
  });

  async function compare(model, base, lora, run) {
    const suite = `ft_heldout@${run}`;
    const get = (v) => api(`/api/samples?model=${encodeURIComponent(model)}&variant=${encodeURIComponent(v)}&suite=${encodeURIComponent(suite)}`).catch(() => []);
    const [b, l] = await Promise.all([get(base), get(lora)]);
    if (!b.length && !l.length) { $("f-cmpout").innerHTML = `<p class="idle">Not tested yet. Press <b>Test before &amp; after</b>.</p>`; return; }
    const acc = (xs) => xs.length ? xs.filter((x) => x.passed).length / xs.length : null;
    const byId = Object.fromEntries(l.map((x) => [x.id, x]));
    $("f-cmpout").innerHTML =
      `<div class="tiles">${tile(`Before · ${base}`, pct(acc(b)), `${b.filter((x) => x.passed).length}/${b.length} correct`)}` +
      `${tile(`After · ${lora}`, pct(acc(l)), `${l.filter((x) => x.passed).length}/${l.length} correct`)}</div>` +
      `<div class="tablewrap" style="margin-top:12px"><table><thead><tr><th>Question</th><th>Before</th><th>After</th></tr></thead><tbody>` +
      b.map((x) => { const y = byId[x.id] || {};
        return `<tr><td style="min-width:200px">${esc(x.question || x.id)}<br><span class="note">${esc(x.expected || "")}</span></td>` +
          `<td><span class="mark ${x.passed ? "p" : "f"}" style="display:inline-grid">${x.passed ? "✓" : "✕"}</span> <span class="note">${esc((x.detail || "").slice(0, 220))}</span></td>` +
          `<td><span class="mark ${y.passed ? "p" : "f"}" style="display:inline-grid">${y.passed ? "✓" : "✕"}</span> <span class="note">${esc((y.detail || "").slice(0, 220))}</span></td></tr>`;
      }).join("") + `</tbody></table></div>`;
  }
  const tile = (l, v, s) => `<div class="tile"><div class="l">${esc(l)}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;

  function lossChart(steps, evals, total) {
    const W = 640, H = 240, M = { l: 46, r: 14, t: 12, b: 34 };
    if (!steps.length && !evals.length) return `<p class="idle">The loss curve appears here once training starts.</p>`;
    const xs = steps.map((s) => s.step).concat(evals.map((e) => e.step)), ys = steps.map((s) => s.loss).concat(evals.map((e) => e.eval_loss));
    const x1 = Math.max(total || 0, ...xs, 1), y1 = Math.max(...ys) * 1.08, y0 = 0;
    const X = (v) => M.l + v / x1 * (W - M.l - M.r), Y = (v) => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Training loss per step and held-out loss per epoch">`;
    const ticks = [0, y1 / 4, y1 / 2, 3 * y1 / 4];
    for (const t of ticks) s += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--line)"/><text x="${M.l - 6}" y="${Y(t) + 3}" text-anchor="end">${t.toFixed(2)}</text>`;
    s += `<line x1="${M.l}" x2="${W - M.r}" y1="${H - M.b}" y2="${H - M.b}" stroke="var(--line-2)"/>`;
    s += `<text x="${M.l}" y="${H - M.b + 14}">0</text><text x="${W - M.r}" y="${H - M.b + 14}" text-anchor="end">${x1} steps</text>`;
    if (steps.length) s += `<polyline fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" points="${steps.map((p) => `${X(p.step).toFixed(1)},${Y(p.loss).toFixed(1)}`).join(" ")}"/>`;
    if (evals.length > 1) s += `<polyline fill="none" stroke="var(--series-2)" stroke-width="2" stroke-dasharray="4 3" points="${evals.map((e) => `${X(e.step).toFixed(1)},${Y(e.eval_loss).toFixed(1)}`).join(" ")}"/>`;
    for (const e of evals) s += `<circle cx="${X(e.step)}" cy="${Y(e.eval_loss)}" r="4.5" fill="var(--series-2)" stroke="var(--panel)" stroke-width="2" data-tip="epoch ${e.epoch}: held-out loss ${e.eval_loss.toFixed(4)}"/>`;
    const ls = steps[steps.length - 1];
    if (ls) s += `<circle cx="${X(ls.step)}" cy="${Y(ls.loss)}" r="3.5" fill="var(--accent)" data-tip="step ${ls.step}: loss ${ls.loss.toFixed(4)}"/>`;
    s += `</svg><div class="legend"><span><i style="background:var(--accent)"></i>training loss (per step)</span><span><i style="background:var(--series-2)"></i>held-out loss (per epoch)</span></div>`;
    return s;
  }
  on("options", () => { loadDatasets(); loadRuns(); });
  setInterval(() => { if (!document.querySelector('section[data-view="finetune"]').hidden) loadRuns(); }, 3000);
})();

// Quantize tab: build a selective-quantization recipe, see its bit map / size / VRAM fit, build and screen it.
(() => {
  const { $, esc, pct, gib, api, post, on, submitJob, modelSelect, variantSelect, state } = LAB;
  let inv = null, est = null, exact = null, timer = null, results = null;
  const BUCKETS = [[2.7, "--b1"], [3.1, "--b2"], [3.7, "--b3"], [4.6, "--b4"], [5.6, "--b5"], [6.7, "--b6"], [99, "--b7"]];
  const color = (bits) => `var(${BUCKETS.find(([b]) => bits <= b)[1]})`;
  const bitsOf = (t) => (inv && inv.bits[t]) || (t === "f16" || t === "bf16" ? 16 : 8);

  function typeOptions(withBase = true) {
    const types = inv ? inv.rule_types : [];
    return (withBase ? `<option value="">base mix</option>` : "") + types.map((t) => `<option value="${esc(t)}">${esc(t)} · ${bitsOf(t).toFixed(2)} bpw</option>`).join("");
  }

  // ---- form population -------------------------------------------------------------------------------------------
  on("options", () => {
    modelSelect($("q-model"), (m) => m.variants.length);
    fillSources();
  });
  function fillSources() {
    const m = state.options.models.find((x) => x.model === $("q-model").value);
    variantSelect($("q-source"), $("q-model").value, (v, mm) => !mm.loras[v]);
    if (m && m.variants.includes("BF16")) $("q-source").value = "BF16";
    $("q-imatrix").innerHTML = `<option value="">none</option>` + (m ? m.imatrices : []).map((f) => `<option>${esc(f)}</option>`).join("");
    $("q-convert").hidden = !(m && m.has_hf && !m.converted);
    loadInventory();
  }
  $("q-model").addEventListener("change", fillSources);
  $("q-source").addEventListener("change", loadInventory);
  $("q-convert").addEventListener("click", () => submitJob({ cmd: "convert", model: $("q-model").value }, $("q-msg")));

  async function loadInventory() {
    const model = $("q-model").value, source = $("q-source").value;
    if (!model || !source) return;
    try { inv = await api(`/api/exp/inventory?model=${encodeURIComponent(model)}&variant=${encodeURIComponent(source)}`); }
    catch (e) { $("q-msg").textContent = e.message; return; }
    $("q-base").innerHTML = inv.ftypes.map((f) => `<option>${esc(f)}</option>`).join("");
    $("q-base").value = inv.ftypes.includes("Q4_K_M") ? "Q4_K_M" : inv.ftypes[0];
    $("q-embd").innerHTML = typeOptions(); $("q-output").innerHTML = typeOptions();
    for (const id of ["q-first-t", "q-last-t", "q-range-t"]) $(id).innerHTML = typeOptions(false);
    $("q-first-t").value = "q6_K"; $("q-last-t").value = "q6_K"; $("q-range-t").value = "q6_K";
    $("q-rules").innerHTML = inv.groups.filter((g) => g.per_layer).map((g) =>
      `<span class="g">${esc(g.group)} <small>${g.tensors} × · ${(g.params / 1e6).toFixed(1)}M</small></span>` +
      `<select data-group="${esc(g.group)}" aria-label="type for ${esc(g.group)}">${typeOptions()}</select>`).join("");
    $("q-layers-n").textContent = `${inv.arch.n_layer} layers`;
    $("q-requant").hidden = !inv.requantize;
    exact = null; $("q-exact").textContent = "";
    schedule();
  }

  function recipe() {
    const r = { base: $("q-base").value, groups: {}, layers: [] };
    if ($("q-imatrix").value) r.imatrix = $("q-imatrix").value;
    if ($("q-embd").value) r.token_embd = $("q-embd").value;
    if ($("q-output").value) r.output = $("q-output").value;
    document.querySelectorAll("#q-rules select[data-group]").forEach((s) => { if (s.value) r.groups[s.dataset.group] = s.value; });
    const n = (id) => parseInt($(id).value, 10);
    if (n("q-first") > 0) r.layers.push({ first: n("q-first"), type: $("q-first-t").value });
    if (n("q-last") > 0) r.layers.push({ last: n("q-last"), type: $("q-last-t").value });
    if ($("q-range-on").checked && !isNaN(n("q-range-a")) && !isNaN(n("q-range-b"))) r.layers.push({ from: n("q-range-a"), to: n("q-range-b"), type: $("q-range-t").value });
    return r;
  }
  function schedule() { clearTimeout(timer); timer = setTimeout(estimate, 180); exact = null; $("q-exact").textContent = ""; }
  document.getElementById("q-form").addEventListener("input", schedule);
  document.getElementById("q-form").addEventListener("change", schedule);

  async function estimate() {
    if (!inv) return;
    try {
      est = await post("/api/exp/estimate", { model: $("q-model").value, source: $("q-source").value, recipe: recipe(),
        ctx: +$("q-ctx").value, kv: $("q-kv").value, budget_mib: parseFloat($("q-budget").value) * 1024 });
      $("q-msg").textContent = est.needs_imatrix.length ? `Types ${est.needs_imatrix.join(", ")} need an importance matrix. Pick one or build it.` : "";
      $("q-msg").className = "msg";
      render();
    } catch (e) { $("q-msg").className = "msg"; $("q-msg").textContent = e.message; }
  }

  // ---- rendering -------------------------------------------------------------------------------------------------
  function render() {
    const e = est.estimate, budget = est.budget_mib, fits = e.total_mib <= budget;
    const exactType = exact ? Object.fromEntries(exact.tensors.map((t) => [t.name, t.type])) : null;
    $("q-tiles").innerHTML =
      tile("File size", gib(e.file_mib), exact ? `exact ${gib(exact.quant_mib)}` : "estimate") +
      tile("Bits per weight", e.bpw.toFixed(2), exact ? `exact ${exact.bpw.toFixed(2)}` : "estimate") +
      tile(`VRAM @ ${(+$("q-ctx").value / 1024)}K ctx`, gib(e.total_mib), `<span class="fit ${fits ? "ok" : "no"}">${fits ? "✓ fits" : "✕ over"} ${gib(budget)} budget</span>`) +
      tile("KV cache", gib(e.kv_mib), `${$("q-kv").value} · ${inv.arch.n_head_kv} KV heads × ${inv.arch.head_dim}`);
    // VRAM bar
    const parts = [["weights on GPU", e.weights_gpu_mib, "var(--accent)"], ["KV cache", e.kv_mib, "var(--series-2)"],
      ["compute buffer", e.compute_mib, "var(--muted)"], ["CUDA context", e.overhead_mib, "var(--line-2)"]];
    const scale = Math.max(budget * 1.08, e.total_mib * 1.02);
    $("q-vbar").innerHTML = parts.map(([l, v, c]) => `<div style="width:${(100 * v / scale).toFixed(2)}%;background:${c}" data-tip="${esc(l)}: ${gib(v)}"></div>`).join("") +
      `<div class="budget" style="left:${(100 * budget / scale).toFixed(2)}%" data-tip="budget ${gib(budget)}"></div>`;
    $("q-vlegend").innerHTML = parts.map(([l, v, c]) => `<span><i style="background:${c}"></i>${esc(l)} ${gib(v)}</span>`).join("") + `<span>│ budget ${gib(budget)}</span>`;
    // heatmap
    const groups = inv.groups.filter((g) => g.per_layer).map((g) => g.group);
    const byKey = {};
    let special = [];
    for (const c of est.cells) {
      const t = exactType && exactType[c.n] ? exactType[c.n] : c.t;
      if (c.l === null || c.l === undefined) special.push({ ...c, t }); else byKey[c.g + "|" + c.l] = { ...c, t };
    }
    const L = inv.arch.n_layer;
    let h = `<table role="img" aria-label="Bits per weight for each tensor group and layer"><thead><tr><th></th>`;
    for (let l = 0; l < L; l++) h += `<th>${l % 4 === 0 ? l : ""}</th>`;
    h += `</tr></thead><tbody>`;
    for (const g of groups) {
      h += `<tr><th scope="row">${esc(g)}</th>`;
      for (let l = 0; l < L; l++) {
        const c = byKey[g + "|" + l];
        if (!c) { h += `<td style="background:var(--track)"></td>`; continue; }
        const b = bitsOf(c.t);
        h += `<td style="background:${color(b)};${c.s === "rule" ? "box-shadow:inset 0 0 0 1.5px var(--ink)" : ""}" data-tip="${esc(c.n)}\n${esc(c.t)} · ${b.toFixed(2)} bpw · ${c.mib.toFixed(2)} MiB\n${c.s === "rule" ? "set by your rule" : "base mix"}${exactType ? " (exact)" : " (estimate)"}"></td>`;
      }
      h += `</tr>`;
    }
    $("q-heat").innerHTML = h + `</tbody></table>`;
    $("q-special").innerHTML = special.map((c) => `<span class="chip" data-tip="${esc(c.n)}: ${c.mib.toFixed(1)} MiB${c.g === "token_embd" ? " (kept in host RAM by llama.cpp)" : ""}"><i style="background:${color(bitsOf(c.t))}"></i>${esc(c.g)}: ${esc(c.t)} · ${c.mib.toFixed(0)} MiB</span>`).join(" ");
    const legendTypes = [["≤2.7", "q2_K, iq2"], ["≤3.1", "iq3_xxs"], ["≤3.7", "q3_K, iq3_s"], ["≤4.6", "q4_K, iq4_xs"], ["≤5.6", "q5_K"], ["≤6.7", "q6_K"], [">6.7", "q8_0, f16"]];
    $("q-legend").innerHTML = BUCKETS.map(([, v], i) => `<span><i style="background:var(${v})"></i>${legendTypes[i][0]} bpw <small>${legendTypes[i][1]}</small></span>`).join("") +
      `<span><i style="background:var(--b4);box-shadow:inset 0 0 0 1.5px var(--ink)"></i>outlined = set by a rule</span>`;
  }
  const tile = (l, v, s) => `<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;

  $("q-dry").addEventListener("click", async () => {
    $("q-dry").disabled = true; $("q-exact").textContent = "Running llama-quantize --dry-run…";
    try {
      exact = await post("/api/exp/dryrun", { model: $("q-model").value, source: $("q-source").value, recipe: recipe() });
      const diff = Math.abs(exact.quant_mib - est.estimate.file_mib);
      $("q-exact").textContent = `Exact: ${gib(exact.quant_mib)} at ${exact.bpw.toFixed(2)} BPW from a ${gib(exact.source_mib)} source` +
        (diff < 0.5 ? " · matches the estimate" : ` · estimate was off by ${diff.toFixed(1)} MiB (llama-quantize's base mix changed some unruled tensors)`) +
        (exact.requantize ? " · requantizing an already-quantized source loses some quality" : "");
      render();
    } catch (e) { $("q-exact").textContent = e.message; }
    finally { $("q-dry").disabled = false; }
  });
  $("q-build").addEventListener("click", () => {
    const name = $("q-name").value.trim();
    if (!/^[A-Za-z0-9._-]{1,40}$/.test(name)) { $("q-msg").className = "msg"; $("q-msg").textContent = "Name the variant (letters, digits, . _ -)."; return; }
    submitJob({ cmd: "quantize", model: $("q-model").value, name, source: $("q-source").value, recipe: recipe() }, $("q-msg"));
  });
  $("q-imx").addEventListener("click", () => submitJob({ cmd: "imatrix", model: $("q-model").value, ref: $("q-source").value }, $("q-msg")));

  // ---- experiments table + trade-off charts ------------------------------------------------------------------------
  async function loadExperiments() {
    const model = $("q-model").value;
    if (!model) return;
    try { results = await api("/api/results"); } catch (e) { return; }
    const m = state.options.models.find((x) => x.model === model);
    if (!m) return;
    const kld = Object.fromEntries(Object.entries(results.kld[model] || {}).filter(([, k]) => k.ref === m.reference));
    const he = Object.fromEntries(results.suites.filter((r) => r.model === model && r.suite === "humaneval_plus").map((r) => [r.variant, r.summary]));
    const ref = m.reference;
    const rows = m.variants.filter((v) => !m.loras[v]);
    $("q-exps").innerHTML = `<thead><tr><th>Variant</th><th class="num">Size</th><th class="num">KLD vs ${esc(ref)}</th><th class="num">Same top</th><th class="num">HumanEval+</th><th></th></tr></thead><tbody>` +
      rows.map((v) => {
        const k = kld[v], h = he[v], size = m.sizes ? m.sizes[v] : null;
        return `<tr><td><code>${esc(v)}</code> <span class="note">${esc(m.kinds[v] || "")}</span></td><td class="num">${size ? (size / 2 ** 30).toFixed(2) + " GiB" : "–"}</td>` +
          `<td class="num">${k ? k.kld_mean.toFixed(4) : "–"}</td><td class="num">${k ? k.same_top_p.toFixed(1) + "%" : "–"}</td>` +
          `<td class="num">${h ? pct(h.pass_plus) + ` <span class="note">n=${h.n}</span>` : "–"}</td>` +
          `<td><div class="inline"><button class="ghost" data-qkld="${esc(v)}">KLD</button><button class="ghost" data-qtest="${esc(v)}">Quick test</button></div></td></tr>`;
      }).join("") + `</tbody>`;
    const pts = rows.map((v) => ({ v, x: m.sizes && m.sizes[v] ? m.sizes[v] / 2 ** 30 : null, kld: kld[v] ? kld[v].kld_mean : null,
      he: he[v] ? he[v].pass_plus : null, kind: m.kinds[v] }));
    $("q-chart1").innerHTML = scatter(pts.filter((p) => p.x != null && p.kld != null).map((p) => ({ ...p, y: p.kld })), "file size (GiB)", "mean KLD vs " + ref + " (lower is closer)", (y) => y.toFixed(3));
    $("q-chart2").innerHTML = scatter(pts.filter((p) => p.x != null && p.he != null).map((p) => ({ ...p, y: p.he })), "file size (GiB)", "HumanEval+ pass@1", (y) => pct(y, 0));
    $("q-kldbase").hidden = Object.keys(kld).length > 0;
    $("q-kldbase").textContent = `Make reference logits (${ref})`;
  }
  $("q-kldbase").addEventListener("click", () => { const m = state.options.models.find((x) => x.model === $("q-model").value); submitJob({ cmd: "kld-base", model: m.model, ref: m.reference }, $("q-msg")); });
  document.addEventListener("click", (ev) => {
    const k = ev.target.closest("[data-qkld]"), t = ev.target.closest("[data-qtest]");
    const m = state.options.models.find((x) => x.model === $("q-model").value);
    if (k) submitJob({ cmd: "kld", model: m.model, variant: k.dataset.qkld, ref: m.reference }, $("q-msg"));
    if (t) submitJob({ cmd: "bench", model: m.model, variant: t.dataset.qtest, suites: ["humaneval_plus"], limit: +$("q-qlimit").value || 40 }, $("q-msg"));
  });
  on("options", loadExperiments);
  setInterval(() => { if (!document.querySelector('section[data-view="quantize"]').hidden) loadExperiments(); }, 20000);

  function niceTicks(lo, hi, n = 4) {
    if (lo === hi) { lo -= 1; hi += 1; }
    const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), r = step0 / mag;
    const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function scatter(points, xl, yl, fy) {
    const W = 520, H = 230, M = { l: 52, r: 16, t: 12, b: 38 };
    if (points.length < 1) return `<p class="idle">Build variants and run ${yl.includes("KLD") ? "KLD" : "a quick test"} to see them here.</p>`;
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(0, ...ys), y1 = Math.max(...ys);
    const padx = (x1 - x0) * 0.12 || 0.2; x0 = Math.max(0, x0 - padx); x1 += padx; y1 = y1 * 1.15 || 1;
    const X = (v) => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r), Y = (v) => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(yl)} against ${esc(xl)}">`;
    for (const t of niceTicks(y0, y1)) s += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--line)" stroke-width="1"/><text x="${M.l - 6}" y="${Y(t) + 3}" text-anchor="end">${esc(fy(t))}</text>`;
    for (const t of niceTicks(x0, x1)) s += `<text x="${X(t)}" y="${H - M.b + 14}" text-anchor="middle">${t}</text>`;
    s += `<line x1="${M.l}" x2="${W - M.r}" y1="${H - M.b}" y2="${H - M.b}" stroke="var(--line-2)"/>`;
    s += `<text x="${(M.l + W - M.r) / 2}" y="${H - 6}" text-anchor="middle">${esc(xl)}</text><text x="12" y="${M.t + 4}" transform="rotate(-90 12 ${M.t + 4})" text-anchor="end">${esc(yl)}</text>`;
    for (const p of points) {
      const isExp = p.kind === "experiment", isSrc = p.kind === "source";
      s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="5" fill="${isExp ? "var(--accent)" : isSrc ? "var(--ink)" : "var(--muted)"}" stroke="var(--panel)" stroke-width="2" data-tip="${esc(p.v)}\n${p.x.toFixed(2)} GiB · ${esc(fy(p.y))}"/>` +
        `<text x="${X(p.x) + 8}" y="${Y(p.y) - 6}" style="fill:var(--ink-2)">${esc(p.v)}</text>`;
    }
    return s + `</svg>`;
  }
})();

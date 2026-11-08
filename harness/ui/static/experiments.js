// Experiments tab: every quantization experiment, scored against the uniform frontier on TWO held-out corpora
// (in-domain: shares a source project with the calibration text; out-of-domain: six other projects), then a
// benchmark confirmation gate. The leaderboard is a shortlist until the gate says otherwise.
(() => {
  const { $, esc, pct, api, on, submitJob } = LAB;
  const SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
  let data = null, model = null, corpus = null;

  async function load() {
    try { data = await api("/api/experiments" + (model ? "?model=" + encodeURIComponent(model) : "")); } catch (e) { $("x-msg").textContent = e.message; return; }
    model = data.model;
    if (!corpus) corpus = data.frontier_ood.length > 1 ? "ood" : "in";
    $("x-model").innerHTML = data.models.map((m) => `<option ${m === model ? "selected" : ""}>${esc(m)}</option>`).join("");
    render();
  }
  $("x-model").addEventListener("change", () => { model = $("x-model").value; load(); });
  $("x-runall").addEventListener("click", () => {
    const ids = data.experiments.filter((e) => e.status !== "done" || Object.values(e.variants || {}).some((v) => v.kld_ood_mean == null)).map((e) => e.id);
    if (!ids.length) { $("x-msg").className = "msg ok"; $("x-msg").textContent = "Every experiment is complete."; return; }
    submitJob({ cmd: "exp-run", ids }, $("x-msg"));
  });
  $("x-confirm").addEventListener("click", () => submitJob({ cmd: "exp-confirm", model }, $("x-msg")));
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-xrun]"); if (b) submitJob({ cmd: "exp-run", ids: [b.dataset.xrun] }, $("x-msg"));
    const c = e.target.closest("[data-xcorpus]"); if (c) { corpus = c.dataset.xcorpus; render(); }
  });

  const colorOf = (id) => {
    const ids = data.experiments.filter((e) => !e.frontier).map((e) => e.id);
    return SLOTS[Math.max(0, ids.indexOf(id)) % SLOTS.length];
  };
  const rt = (r) => r == null ? "–" : r.toFixed(2) + "×";
  const VERD = { confirmed: ["done", "confirmed"], better: ["done", "better than uniform"], rejected: ["failed", "rejected"],
    inconclusive: ["running", "inconclusive"], "not tested": ["", "not tested"] };
  function verdictPill(c) {
    if (!c) return `<span class="note">–</span>`;
    const [cls, label] = VERD[c.verdict] || ["", c.verdict];
    const tip = c.retention != null ? `vs ${c.baseline}: retention ${(100 * c.retention).toFixed(1)}% [${(100 * c.lo).toFixed(1)}–${(100 * c.hi).toFixed(1)}], McNemar p=${c.mcnemar_p.toFixed(3)}, n=${c.n}` : "";
    return `<span class="pill ${cls}" data-tip="${esc(tip)}">${esc(label)}</span>`;
  }

  function render() {
    const lb = data.leaderboard.filter((r) => !r.frontier);
    const lead = lb[0];
    const conf = lead && lead.confirmation;
    $("x-best").innerHTML = lead
      ? `Leading candidate: <b><code>${esc(lead.variant)}</code></b> (${esc(lead.title)}) at ${lead.bpw.toFixed(2)} bpw. ` +
        `KLD ${rt(lead.kld_ood_ratio)} the uniform frontier on <b>out-of-domain</b> code (${rt(lead.kld_ratio)} in-domain). ` +
        (conf ? `Benchmark gate: ${verdictPill(conf)}.` : `<b>Not yet confirmed on benchmarks</b>: it is a shortlist entry until the gate runs.`) +
        (data.confirm && data.confirm.partial ? ` <span class="gate maybe">The last gate run used partial results (${esc(data.confirm.pending_experiments.join(", "))} unfinished); it re-runs when the campaign completes.</span>` : "")
      : `No scored experiments yet. The uniform frontier (e00) has to finish first.`;
    $("x-corpus").innerHTML = [["ood", "Out-of-domain code"], ["in", "In-domain code"]].map(([k, l]) =>
      `<button type="button" aria-pressed="${corpus === k}" data-xcorpus="${k}">${l}</button>`).join("");
    $("x-chart").innerHTML = chart();
    $("x-lb").innerHTML = `<thead><tr><th>#</th><th>Variant</th><th>Experiment</th><th class="num">bpw</th>` +
      `<th class="num">KLD out-of-domain</th><th class="num">× frontier (OOD)</th><th class="num">× frontier (in-domain)</th><th>holds off-domain</th>` +
      `<th>benchmark gate</th><th class="num">HumanEval+</th><th class="num">MBPP+</th></tr></thead><tbody>` +
      data.leaderboard.map((r, i) => `<tr><td class="num">${r.frontier ? "" : i + 1}</td><td><code>${esc(r.variant)}</code></td>` +
        `<td><span class="chip"><i style="background:${r.frontier ? "var(--ink)" : colorOf(r.experiment)}"></i>${esc(r.experiment)}</span></td>` +
        `<td class="num">${r.bpw.toFixed(2)}</td><td class="num">${r.kld_ood_mean != null ? r.kld_ood_mean.toFixed(4) : "–"}</td>` +
        `<td class="num"><b>${r.frontier ? "frontier" : rt(r.kld_ood_ratio)}</b></td><td class="num">${r.frontier ? "frontier" : rt(r.kld_ratio)}</td>` +
        `<td>${r.frontier || r.generalizes == null ? "" : r.generalizes ? `<span class="gate pass">✓ yes</span>` : `<span class="gate fail" data-tip="In-domain gain does not hold on other projects' code (open-book effect).">✕ in-domain only</span>`}</td>` +
        `<td>${r.frontier ? "" : verdictPill(r.confirmation)}</td>` +
        `<td class="num">${pct(r.humaneval_plus)}</td><td class="num">${pct(r.mbpp_plus)}</td></tr>`).join("") + `</tbody>`;
    $("x-cards").innerHTML = data.experiments.map(card).join("");
  }

  function card(e) {
    const vs = Object.entries(e.variants || {});
    const done = vs.filter(([, v]) => v.kld_mean != null).length, doneOod = vs.filter(([, v]) => v.kld_ood_mean != null).length;
    const best = vs.map(([, v]) => v).filter((v) => v.kld_ood_ratio != null || v.kld_ratio != null)
      .sort((a, b) => (a.kld_ood_ratio ?? a.kld_ratio) - (b.kld_ood_ratio ?? b.kld_ratio))[0];
    const status = e.status === "done" ? "done" : e.status === "not run" ? "queued" : "running";
    let body = "";
    if (e.id.includes("sensitivity")) body = sensTable(vs);
    else if (vs.length) body = `<div class="tablewrap"><table><thead><tr><th>Variant</th><th class="num">bpw</th><th class="num">KLD in</th><th class="num">KLD OOD</th><th class="num">× frontier OOD</th><th class="num">× frontier in</th><th>recipe</th></tr></thead><tbody>` +
      vs.map(([, v]) => `<tr><td><code>${esc(v.variant)}</code></td><td class="num">${v.bpw ? v.bpw.toFixed(2) : "–"}</td>` +
        `<td class="num">${v.kld_mean != null ? v.kld_mean.toFixed(4) : "–"}</td><td class="num">${v.kld_ood_mean != null ? v.kld_ood_mean.toFixed(4) : "–"}</td>` +
        `<td class="num">${e.frontier ? "–" : rt(v.kld_ood_ratio)}</td><td class="num">${e.frontier ? "–" : rt(v.kld_ratio)}</td>` +
        `<td><span class="note">${esc(recipeTxt(v.recipe))}</span></td></tr>`).join("") + `</tbody></table></div>`;
    return `<section class="panel" aria-labelledby="xc-${esc(e.id)}"><div class="inline" style="justify-content:space-between">` +
      `<h3 id="xc-${esc(e.id)}" style="margin:0"><span class="chip"><i style="background:${e.frontier ? "var(--ink)" : colorOf(e.id)}"></i>${esc(e.id)}</span> ${esc(e.title)}</h3>` +
      `<div class="inline"><span class="pill ${status === "done" ? "done" : "running"}">${esc(e.status)}</span>` +
      `<span class="note">in-domain ${done}/${vs.length || "?"} · out-of-domain ${doneOod}/${vs.length || "?"}</span>` +
      (e.status !== "done" || doneOod < vs.length ? `<button class="ghost" data-xrun="${esc(e.id)}">Run</button>` : "") + `</div></div>` +
      `<p style="margin:8px 0"><span class="note">Hypothesis.</span> ${esc(e.hypothesis)}</p>` +
      (best ? `<p style="margin:0 0 8px"><span class="note">Best.</span> <code>${esc(best.variant)}</code> at ${best.bpw.toFixed(2)} bpw: ${rt(best.kld_ood_ratio)} out-of-domain, ${rt(best.kld_ratio)} in-domain.</p>` : "") +
      (e.conclusion ? `<p class="banner info" style="margin:0 0 8px">${esc(e.conclusion)}</p>` : "") +
      `<details><summary class="note" style="cursor:pointer">Variants and recipes</summary>${body}</details>` +
      (e.log_tail && status !== "done" ? `<pre class="log">${esc(e.log_tail)}</pre>` : "") + `</section>`;
  }
  function recipeTxt(r) {
    if (!r) return "";
    if (r.use) return "existing variant";
    const parts = [r.base];
    if (r.imatrix) parts.push("code imatrix");
    if (r.token_embd) parts.push("embd " + r.token_embd);
    if (r.output) parts.push("output " + r.output);
    for (const [g, t] of Object.entries(r.groups || {})) parts.push(`${g} ${t}`);
    for (const l of r.layers || []) parts.push(l.first ? `first ${l.first} ${l.type}` : l.last ? `last ${l.last} ${l.type}` : `layers ${l.from}-${l.to} ${l.type}`);
    return parts.join(" · ");
  }
  function sensTable(vs) {
    const key = corpus === "ood" ? "kld_ood_mean" : "kld_mean";
    const base = ((vs.find(([n]) => n === "s-baseline") || [, {}])[1] || {})[key] || 0;
    const cells = {}, levels = new Set(), groups = new Set();
    for (const [n, v] of vs) {
      const m = n.match(/^s-(.+)-([a-z0-9_K]+)$/);
      if (!m || v[key] == null) continue;
      groups.add(m[1]); levels.add(m[2]); cells[m[1] + "|" + m[2]] = Math.max(0, v[key] - base);
    }
    const L = [...levels].sort(), G = [...groups].sort();
    if (!G.length) return `<p class="idle">Measurements appear here as each group finishes.</p>`;
    const mx = Math.max(...Object.values(cells), 1e-9);
    return `<p class="note">KLD added by quantizing ONLY that group (rest Q8_0; baseline ${base.toFixed(4)} subtracted), ${corpus === "ood" ? "out-of-domain" : "in-domain"} corpus. Darker = more sensitive.</p>` +
      `<div class="tablewrap"><table><thead><tr><th>group</th>${L.map((l) => `<th class="num">${esc(l)}</th>`).join("")}</tr></thead><tbody>` +
      G.map((g) => `<tr><td><code>${esc(g)}</code></td>${L.map((l) => { const v = cells[g + "|" + l];
        if (v == null) return `<td class="num empty">–</td>`;
        const a = Math.sqrt(v / mx);
        return `<td class="num" style="background:color-mix(in srgb, var(--accent) ${(a * 70).toFixed(0)}%, transparent)">${v.toFixed(4)}</td>`; }).join("")}</tr>`).join("") +
      `</tbody></table></div>`;
  }

  function chart() {
    const key = corpus === "ood" ? "kld_ood_mean" : "kld_mean";
    const pts = data.leaderboard.filter((p) => p[key] != null);
    if (!pts.length) return `<p class="idle">Points appear as experiments measure their variants${corpus === "ood" ? " on the out-of-domain corpus" : ""}.</p>`;
    const W = 760, H = 330, M = { l: 62, r: 20, t: 14, b: 42 };
    const xs = pts.map((p) => p.bpw), ly = pts.map((p) => Math.log10(Math.max(1e-5, p[key])));
    const x0 = Math.floor(Math.min(...xs) - 0.2), x1 = Math.ceil(Math.max(...xs) + 0.2);
    const y0 = Math.floor(Math.min(...ly) - 0.1), y1 = Math.ceil(Math.max(...ly) + 0.1);
    const X = (v) => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r), Y = (v) => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="KLD against bits per weight, uniform frontier and experiments">`;
    for (let e = y0; e <= y1; e++) s += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(e)}" y2="${Y(e)}" stroke="var(--line)"/><text x="${M.l - 6}" y="${Y(e) + 3}" text-anchor="end">${(10 ** e).toPrecision(1)}</text>`;
    for (let b = x0; b <= x1; b++) s += `<text x="${X(b)}" y="${H - M.b + 15}" text-anchor="middle">${b}</text>`;
    s += `<line x1="${M.l}" x2="${W - M.r}" y1="${H - M.b}" y2="${H - M.b}" stroke="var(--line-2)"/>` +
      `<text x="${(M.l + W - M.r) / 2}" y="${H - 6}" text-anchor="middle">bits per weight (file bytes × 8 / parameters)</text>` +
      `<text x="14" y="${M.t + 4}" transform="rotate(-90 14 ${M.t + 4})" text-anchor="end">mean KLD vs reference (log)</text>`;
    const fr = (corpus === "ood" ? data.frontier_ood : data.frontier).slice().sort((a, b) => a[0] - b[0]);
    if (fr.length > 1) s += `<polyline fill="none" stroke="var(--ink)" stroke-width="2" points="${fr.map(([b, k]) => `${X(b).toFixed(1)},${Y(Math.log10(k)).toFixed(1)}`).join(" ")}"/>`;
    for (const p of pts) {
      const c = p.frontier ? "var(--ink)" : colorOf(p.experiment), ratio = corpus === "ood" ? p.kld_ood_ratio : p.kld_ratio;
      s += `<circle cx="${X(p.bpw).toFixed(1)}" cy="${Y(Math.log10(Math.max(1e-5, p[key]))).toFixed(1)}" r="${p.frontier ? 4 : 5.5}" fill="${c}" stroke="var(--panel)" stroke-width="2" ` +
        `data-tip="${esc(p.variant)}\n${p.bpw.toFixed(2)} bpw · KLD ${p[key].toFixed(4)}${p.frontier ? " (uniform frontier)" : " · " + rt(ratio) + " frontier"}"/>`;
    }
    s += `</svg><div class="legend"><span><i style="background:var(--ink)"></i>uniform frontier (e00)</span>` +
      data.experiments.filter((e) => !e.frontier).map((e) => `<span><i style="background:${colorOf(e.id)}"></i>${esc(e.id)}</span>`).join("") +
      `<span>Below the line = better than uniform at the same size.</span></div>`;
    return s;
  }
  on("view", (v) => { if (v === "experiments") load(); });
  on("options", () => { if (!document.querySelector('section[data-view="experiments"]').hidden) load(); });
  setInterval(() => { if (!document.querySelector('section[data-view="experiments"]').hidden) load(); }, 10000);
})();

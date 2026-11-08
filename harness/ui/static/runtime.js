// Runtime & sampling tab: load a variant with a context/KV setting, A/B two sampling setups on the same prompt,
// see every token coloured by the model's confidence, then run quick tests with those settings.
(() => {
  const { $, esc, pct, gib, api, post, on, submitJob, modelSelect, variantSelect, state } = LAB;
  const FIELDS = [["temperature", 0, 2, 0.05], ["top_p", 0, 1, 0.01], ["top_k", 0, 500, 1], ["min_p", 0, 1, 0.01],
    ["repeat_penalty", 0.5, 2, 0.01], ["seed", 0, 2147483647, 1], ["max_tokens", 1, 8192, 1]];
  const DEF = { temperature: 0, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1, seed: 0, max_tokens: 512 };

  for (const side of ["a", "b"]) {
    $(`r-${side}-fields`).innerHTML = FIELDS.map(([k, lo, hi, step]) =>
      `<label class="f">${k.replace("_", " ")}<input type="number" id="r-${side}-${k}" min="${lo}" max="${hi}" step="${step}" value="${side === "b" && k === "temperature" ? 0.7 : DEF[k]}"></label>`).join("");
  }
  const settings = (side) => {
    const s = {};
    for (const [k] of FIELDS) { const v = $(`r-${side}-${k}`).value; if (v !== "") s[k] = +v; }
    const mt = s.max_tokens; delete s.max_tokens;
    return { sampling: s, max_tokens: mt || 512 };
  };
  $("r-copy").addEventListener("click", () => { for (const [k] of FIELDS) $(`r-b-${k}`).value = $(`r-a-${k}`).value; });

  on("options", () => { modelSelect($("r-model")); variantSelect($("r-variant"), $("r-model").value); });
  $("r-model").addEventListener("change", () => variantSelect($("r-variant"), $("r-model").value));
  $("r-load").addEventListener("click", () => submitJob({ cmd: "serve", model: $("r-model").value, variant: $("r-variant").value,
    ctx: +$("r-ctx").value, kv: $("r-kv").value }, $("r-loadmsg")));

  on("status", (st) => {
    const llm = st.llm;
    $("r-loaded").innerHTML = llm.running
      ? `<b>${esc((llm.model_file || "").split("/").pop())}</b> · ${esc(llm.ctx)} ctx · KV ${esc(llm.kv)} · ${llm.health === "healthy" ? "ready" : "starting…"}`
      : `No model loaded.`;
    $("r-busy").hidden = !st.lock;
    $("r-busy").innerHTML = st.lock ? `Prompts are paused while <code>${esc(st.lock.job)}</code> holds the GPU, so they can't skew a measured run.` : "";
    for (const id of ["r-send-a", "r-send-b", "r-send-both"]) $(id).disabled = !!st.lock || !llm.running;
  });

  function tokenHTML(tokens, colour) {
    if (!colour) return esc(tokens.map((t) => t.t).join(""));
    return tokens.map((t) => {
      const bg = t.p < 0.5 ? "var(--p-lo)" : t.p < 0.85 ? "var(--p-mid)" : "var(--p-hi)";
      const alts = t.top.filter((x) => x.t !== t.t).slice(0, 4).map((x) => `${JSON.stringify(x.t)} ${(100 * x.p).toFixed(1)}%`).join("\n  ");
      return `<span class="tok" style="background:${bg}" data-tip="${esc(JSON.stringify(t.t))} ${(100 * t.p).toFixed(1)}%${alts ? "\nalternatives:\n  " + esc(alts) : ""}">${esc(t.t)}</span>`;
    }).join("");
  }
  const last = { a: null, b: null };
  function show(side) {
    const r = last[side];
    if (!r) return;
    $(`r-${side}-out`).innerHTML = (r.reasoning ? `<details><summary class="note">reasoning (${r.reasoning.length} chars)</summary><pre class="box">${esc(r.reasoning)}</pre></details>` : "") +
      (r.tokens.length ? tokenHTML(r.tokens, $("r-colour").checked) : esc(r.content));
    const low = r.tokens.filter((t) => t.p < 0.5).length;
    $(`r-${side}-stats`).innerHTML = [`${r.completion_tokens ?? "?"} tokens`, r.tg_tps ? `${r.tg_tps.toFixed(1)} tok/s` : null,
      r.prompt_ms != null ? `prompt ${r.prompt_ms.toFixed(0)} ms` : null, `finish: ${r.finish_reason}`, r.vram_mib ? `VRAM ${gib(r.vram_mib)}` : null,
      r.tokens.length ? `${low} low-confidence tokens (<50%)` : null].filter(Boolean).map((x) => `<span>${esc(x)}</span>`).join("");
  }
  $("r-colour").addEventListener("change", () => { show("a"); show("b"); });
  async function send(side) {
    const msgs = [];
    if ($("r-system").value.trim()) msgs.push({ role: "system", content: $("r-system").value });
    if (!$("r-prompt").value.trim()) { $("r-msg").textContent = "Type a prompt first."; return; }
    msgs.push({ role: "user", content: $("r-prompt").value });
    const s = settings(side);
    $(`r-${side}-out`).innerHTML = `<span class="note">Generating…</span>`; $(`r-${side}-stats`).innerHTML = "";
    try {
      last[side] = await post("/api/play", { messages: msgs, max_tokens: s.max_tokens, sampling: s.sampling, logprobs: true, top_logprobs: 5 });
      $("r-msg").textContent = ""; show(side);
    } catch (e) { $(`r-${side}-out`).innerHTML = `<span class="msg">${esc(e.message)}</span>`; }
  }
  $("r-send-a").addEventListener("click", () => send("a"));
  $("r-send-b").addEventListener("click", () => send("b"));
  $("r-send-both").addEventListener("click", async () => { await send("a"); await send("b"); });
  $("r-test").addEventListener("click", () => {
    const s = settings("a");
    const suites = [...document.querySelectorAll("#r-tests input:checked")].map((i) => i.value);
    if (!suites.length) { $("r-testmsg").className = "msg"; $("r-testmsg").textContent = "Tick a test."; return; }
    submitJob({ cmd: "bench", model: $("r-model").value, variant: $("r-variant").value, suites, limit: +$("r-limit").value || 40, sampling: s.sampling }, $("r-testmsg"));
  });
})();

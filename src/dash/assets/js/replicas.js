// The dashboard's live replica panels: one card per ready replica, from GET /status (the router reads
// each replica's /metrics and /slots itself, see src/engine_stats.py), so the page never asks a replica itself.
//
// Borrowed from Strata's web app Monitor view (serve/web/app.js renderMonitor and renderConvCache, and the
// state card, badges and request table of serve/web/index.html; Strata 0.1.41, fb58e0db): MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors (the notice: src/chat/assets/NOTICE.md).
// Generalized to both engines through the router's one stats shape: phase, decode and prefill tok/s,
// queued, slot occupancy and fill, draft acceptance; Strata's extras (the recent-request table with the
// VRAM expert hit rate, experts in VRAM, the conversation cache) only where the engine reports them.
// Not carried over: the hardware cards (the GPU chart above covers them), the MCP panel and settings.
// Plain DOM in a v-pre card, so Vue never touches what this draws.
"use strict";

(() => {
  const box = document.getElementById("replicas");
  const sum = document.getElementById("replicas-sum");
  if (!box) return;

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
  const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
  const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
  const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));
  const isNum = (x) => typeof x === "number" && isFinite(x);   // an engine's value, before formatting it
  const pct = (x, d = 0) => (isNum(x) ? `${fmt(100 * x, d)}%` : "–");

  const BADGES = [["idle", "Idle", ""], ["reading", "Reading", "rp-badge--reading"],
                  ["generating", "Generating", "rp-badge--generating"], ["queued", "Queued", "rp-badge--queued"]];
  const FINISH = {stop: ["", "Done"], length: ["", "Max tokens"], cancel: ["rp-badge--queued", "Stopped"],
                  disconnect: ["rp-badge--queued", "Closed"], error: ["rp-badge--error", "Error"]};
  const showAll = new Set();          // ports whose request table shows every row the engine keeps

  // the state card's label, detail and bar (Strata's renderMonitor, over the shared shape)
  function stateLine(s) {
    const x = s.extras || {};
    let label = "Waiting for a request", detail = "", width = 0, tone = "";
    if (s.phase === "reading") {
      label = "Reading prompt"; tone = "info";
      if (x.prompt_total) { width = (100 * (x.prompt_read || 0)) / x.prompt_total;
        detail = `${fmt(x.prompt_read)} / ${fmt(x.prompt_total)} tokens · ${fmt(width)}%`; }
      else if (s.prefill_tok_s != null) detail = `${fmt(s.prefill_tok_s)} tok/s`;
    } else if (s.phase === "generating") {
      label = x.phase ? x.phase[0].toUpperCase() + x.phase.slice(1) : "Generating";
      const gen = x.generated != null ? x.generated : ((s.slots || {}).items || []).reduce((a, i) => a + (i.busy ? i.generated || 0 : 0), 0);
      width = x.max_tokens ? Math.min(100, (100 * gen) / x.max_tokens) : 0;
      detail = `${fmt(gen)} tokens · ${fmt(s.tok_s, 1)} tok/s`;
    } else if (s.phase === "unloaded") {
      label = "Engine unloaded";
    } else {
      const last = (x.requests || [])[0];
      if (last) detail = `last: ${fmt(last.output_tokens)} tokens${last.decode_tok_s ? ` at ${fmt(last.decode_tok_s, 1)} tok/s` : ""}`;
    }
    return {label, detail, width, tone};
  }

  function stat(label, value, unit, sub) {
    return `<div class="rp-stat"><span class="rp-stat__k">${esc(label)}</span>` +
      `<span class="rp-stat__v">${value == null ? "–" : esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}</span>` +
      `<span class="rp-stat__sub">${esc(sub || "")}</span></div>`;
  }

  function slotBars(s) {
    const items = (s.slots || {}).items || [];
    return items.map((i) => {
      const w = i.fill == null ? 0 : Math.min(100, 100 * i.fill);
      const tone = i.phase === "reading" ? "info" : i.phase === "generating" ? "" : "idle";
      return `<div class="rp-bar-row"><span>Slot ${esc(i.id)} <span class="muted">${esc(i.phase)}</span></span>` +
        `<span class="muted">${i.tokens == null ? "empty" : `${kfmt(i.tokens)} / ${ctxfmt(i.n_ctx)}`}</span></div>` +
        `<div class="rp-progress" data-tone="${tone}"><div class="rp-progress__bar" style="width:${w}%"></div></div>`;
    }).join("");
  }

  function totalsLine(t, since) {
    if (!t || (t.prompt_tokens == null && t.predicted_tokens == null)) return "";
    const pSpeed = t.prompt_s > 0 && t.prompt_tokens > 0 ? ` at ${fmt(t.prompt_tokens / t.prompt_s)} tok/s` : "";
    const oSpeed = t.predicted_s > 0 && t.predicted_tokens > 0 ? ` at ${fmt(t.predicted_tokens / t.predicted_s, 1)} tok/s` : "";
    const when = since ? `Since ${new Date(since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"})}: ` : "Since start: ";
    return `${when}${t.requests != null ? `${fmt(t.requests)} requests · ` : ""}${fmt(t.prompt_tokens)} prompt tokens read${pSpeed} ` +
      `(${fmt(t.cached_tokens)} cached) · ${fmt(t.predicted_tokens)} written${oSpeed}`;
  }

  // Strata's recent-request table; the VRAM hit rate with the PCIe share beside it (Strata #588)
  function requestTable(port, x) {
    const rows = x.requests || [];
    if (!rows.length) return "";
    const all = showAll.has(port);
    const body = rows.slice(0, all ? rows.length : 6).map((r) => {
      const [cls, text] = FINISH[r.finish] || ["", r.finish || "–"];
      const t = isNum(r.time) ? new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"}) : "–";
      const hit = !isNum(r.hit_rate) ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (isNum(r.pcie_share) && r.pcie_share > 0 ? ` <span class="muted" title="routed experts read over PCIe or computed by another GPU">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      return `<tr><td>${esc(t)}</td><td><span class="rp-badge ${cls}">${esc(text)}</span></td><td class="num">${fmt(r.prompt_tokens)}</td>` +
        `<td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>` +
        `<td class="num">${hit}</td><td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
    }).join("");
    const kept = x.requests_kept == null ? rows.length : x.requests_kept;
    const more = rows.length > 6 ? `<button class="seg-btn rp-more" data-port="${port}">${all ? "Show fewer" : `Show all (${rows.length}${kept > rows.length ? ` of ${kept}` : ""})`}</button>` : "";
    return `<div class="rp-sub"><span class="panel-title">Recent requests</span>${more}</div>` +
      `<div class="rp-table-wrap"><table class="rp-table"><thead><tr><th>Time</th><th>Status</th><th class="num">Prompt</th>` +
      `<th class="num">Reused</th><th class="num">Output</th><th class="num">Tok/s</th>` +
      `<th class="num" title="While writing the answer: the share of the experts looked up that were already in VRAM">VRAM hit rate</th>` +
      `<th class="num">Duration</th></tr></thead><tbody>${body}</tbody></table></div>`;
  }

  // Strata's Conversation cache card, as facts
  function convCache(c) {
    if (!c) return "";
    const facts = [];
    if (c.enabled) {
      facts.push(["Parked", `${fmt(c.parked)} / ${fmt(c.slots)} · ${gb(c.bytes)} / ${gb((c.budget_mib || 0) * 1048576)} GB`]);
      facts.push(["Parked / restored", `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? ` · ${fmt(c.evictions)} evicted` : ""}`]);
    }
    if (c.last_prompt != null) facts.push(["Last request", `${fmt(c.last_reused || 0)} of ${fmt(c.last_prompt)} prompt tokens reused`]);
    if (c.requests) facts.push(["Reused", `${fmt(c.requests_reused)} of ${fmt(c.requests)} requests`]);
    if (!facts.length) return "";
    return `<div class="rp-sub"><span class="panel-title">Conversation cache${c.enabled ? "" : " (last conversation only)"}</span></div>` +
      `<dl class="rp-facts">${facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  }

  function card(r, modelRow) {
    const s = r.stats;
    const head = `<div class="rp-head"><span class="rp-model mono" title="${esc(r.model)}">${esc(r.model)}</span>` +
      `<span class="rp-tag">${esc(r.engine)}</span><span class="rp-tag mono">:${esc(r.port)}</span>` +
      `<span class="rp-tag mono">GPU ${esc((r.gpus || []).join(","))}</span></div>`;
    if (!s) return `<div class="rp-card">${head}<div class="rp-error">Stats not readable: ${esc(r.error || "no reply")}</div></div>`;
    const x = s.extras || {};
    const queued = (s.queued || 0) + (modelRow ? modelRow.queued || 0 : 0);
    const on = queued > 0 ? "queued" : s.phase;
    const badges = BADGES.map(([k, l, cls]) => `<span class="rp-badge ${cls}${k === on || k === s.phase ? " on" : ""}">${l}</span>`).join("");
    const st = stateLine(s);
    const slots = s.slots || {total: 0, busy: 0};
    const speed = s.phase === "generating" ? s.tok_s : (x.requests || [])[0] ? x.requests[0].decode_tok_s : null;
    const stats = [
      stat("Decode", speed == null ? null : fmt(speed, 1), "tok/s", s.phase === "generating" ? "now" : speed != null ? "last request" : ""),
      stat("Prefill", s.prefill_tok_s == null ? null : fmt(s.prefill_tok_s), "tok/s", s.phase === "reading" ? "now" : s.prefill_tok_s != null ? "this request" : ""),
      stat("Slots", `${fmt(slots.busy)} / ${fmt(slots.total)}`, "", s.kv_fill != null ? `fullest ${pct(s.kv_fill)}` : ""),
      stat("Queued", fmt(queued), "", `${fmt(r.inflight)} in flight via the router`),
    ];
    if (s.draft) stats.push(stat("Draft accepted", pct(s.draft.acceptance, 1), "", `${kfmt(s.draft.accepted)} of ${kfmt(s.draft.drafted)}`));
    const eng = x.engine || {};
    if (eng.expert_slots) stats.push(stat("Experts in VRAM", fmt(eng.expert_slots), "", `${gb((eng.expert_cache_mib || 0) * 1048576)} GB`));
    const err = r.ok ? "" : `<div class="rp-error">${esc(r.error)}</div>`;
    return `<div class="rp-card">${head}` +
      `<div class="rp-badges">${badges}</div>` +
      `<div class="rp-state"><span>${esc(st.label)}</span><span class="muted">${esc(st.detail)}</span></div>` +
      `<div class="rp-progress" data-tone="${st.tone}"><div class="rp-progress__bar" style="width:${st.width}%"></div></div>` +
      `<div class="rp-stats">${stats.join("")}</div>` +
      `<div class="rp-slots">${slotBars(s)}</div>` +
      `<p class="rp-totals muted">${esc(totalsLine(s.totals, x.totals_since))}</p>` +
      requestTable(r.port, x) + convCache(x.conversation_cache) + err + `</div>`;
  }

  let last = null;
  function render(status) {
    last = status;
    const reps = status.replicas || [];
    sum.textContent = reps.length ? `${reps.length} ready · ${status.queue ? status.queue.depth : 0} queued in the router` : "";
    if (!reps.length) {
      const loading = Object.entries(status.models || {}).filter(([, m]) => m.state === "loading").map(([id]) => id);
      box.innerHTML = `<div class="empty">${loading.length ? `Loading ${esc(loading.join(", "))}…` : "No model loaded"}</div>`;
      return;
    }
    box.innerHTML = reps.map((r) => {
      try { return card(r, (status.models || {})[r.model]); }   // one replica's odd reply must not blank the rest
      catch (e) { return `<div class="rp-card"><div class="rp-error">${esc(r.model)}: cannot show its stats (${esc(e.message || e)})</div></div>`; }
    }).join("");
  }
  box.addEventListener("click", (e) => {
    const b = e.target.closest(".rp-more");
    if (!b) return;
    const port = +b.dataset.port;
    if (showAll.has(port)) showAll.delete(port); else showAll.add(port);
    if (last) render(last);
  });

  async function poll() {
    try {
      const r = await fetch("/status");
      if (r.ok) render(await r.json());
    } catch (e) { /* keep the last panels; the router may be restarting */ }
    setTimeout(poll, document.hidden ? 10000 : 2000);
  }
  poll();
})();

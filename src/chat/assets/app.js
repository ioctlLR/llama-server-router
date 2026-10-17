// src/chat/assets/app.js - the router's chat page. No framework, no build step.
//
// Borrowed from Strata's web app (serve/web/app.js, Strata 0.1.41, fb58e0db): MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors (the notice: NOTICE.md beside this file).
// Kept: the chat view (messages, the Markdown renderer, reasoning that folds away once the answer
// starts, the stop button, attachments, Markdown export, history in this browser) and the sampling
// drawer. Changed: it talks to the router - every configured model from /v1/models, each request
// through /v1/chat/completions (the queue and the leases, like any client), the replica's state from
// /status - shows the reply's timings (tok/s, prompt tokens read and cached), says what a 409
// model_leased means, and is styled by /webui. Dropped: Strata's /settings and /config editing, its
// MCP tools, the API key, the Monitor and About tabs, and every other Strata-only endpoint.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "/chat/assets/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));

const store = {
  get(k, d) { try { const v = localStorage.getItem("llama-router-chat." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("llama-router-chat." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ the "Aa" menu (the /webui theme)
const T = window.LRTheme;
function renderAppearance() {
  const s = T.state;
  $("ap-themes").innerHTML = T.themeNames.map((n) => {
    const t = T.THEMES[n];
    return `<button class="swatch${n === s.theme ? " active" : ""}" data-theme="${esc(n)}" title="${esc(n)}"
      style="background:linear-gradient(135deg, ${t.light.primary} 50%, ${t.dark.primary} 50%)"></button>`;
  }).join("");
  $("ap-modes").innerHTML = [["light", "Light"], ["dark", "Dark"], ["system", "Auto"]].map(([v, l]) =>
    `<button class="seg-btn${v === s.variantMode ? " active" : ""}" data-mode="${v}">${l}</button>`).join("");
  $("ap-sizes").innerHTML = [["small", "S"], ["medium", "M"], ["large", "L"], ["xlarge", "XL"]].map(([v, l]) =>
    `<button class="seg-btn${v === s.fontSize ? " active" : ""}" data-size="${v}">${l}</button>`).join("");
}
$("appearance").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  e.preventDefault();
  if (b.dataset.theme) T.setTheme(b.dataset.theme);
  if (b.dataset.mode) T.setVariant(b.dataset.mode);
  if (b.dataset.size) T.setFontSize(b.dataset.size);
});
T.onChange(renderAppearance);
renderAppearance();

// ------------------------------------------------------------------ models (GET /v1/models) and their state (GET /status)
let models = [];                       // the /v1/models rows
let status = null;                     // the last /status
let model = store.get("model", "");

const rowOf = (id) => models.find((m) => m.id === id) || null;
const takesImages = (id) => {
  const row = rowOf(id);
  return !!row && ((row.architecture || {}).input_modalities || []).includes("image");
};

async function loadModels() {
  try {
    const r = await fetch("/v1/models");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    models = ((await r.json()).data || []).filter((m) => m && m.id);
  } catch (e) {
    setTimeout(loadModels, 3000);
    return;
  }
  if (!rowOf(model)) model = models.length ? models[0].id : "";
  $("model").innerHTML = models.map((m) => `<option value="${esc(m.id)}">${esc(m.id)}</option>`).join("");
  $("model").value = model;
  modelChanged();
}
function modelChanged() {
  model = $("model").value;
  store.set("model", model);
  const images = takesImages(model);
  $("attach-btn").title = images ? "Attach a text file or a picture (or drop it here)" : "Attach a text file (or drop it here)";
  renderState();
}
$("model").onchange = modelChanged;

async function pollStatus() {
  try {
    const r = await fetch("/status");
    if (r.ok) { status = await r.json(); renderState(); }
    else setPill("error", `Router: HTTP ${r.status}`);
  } catch (e) {
    setPill("error", "Router not reachable");
  }
  setTimeout(pollStatus, document.hidden ? 10000 : busy ? 1000 : 2500);
}

function setPill(state, text) {
  $("pill").dataset.state = state;
  $("pill-text").textContent = text;
}

// the picked model's state beside the picker, and what its replica is doing in the pill
function renderState() {
  const row = status && status.models ? status.models[model] : null;
  let text = "";
  if (row) {
    if (row.state === "ready") text = "loaded";
    else if (row.state === "loading") text = "loading…";
    else text = "loads when you send";
    const leases = (row.leases || []).filter((l) => l.state === "granted");
    if (leases.length) text += ` · leased by ${leases.map((l) => l.holder).join(", ")}`;
  }
  $("model-state").textContent = text;
  if (!status) return;
  const reps = (status.replicas || []).filter((r) => r.model === model && r.stats);
  const st = reps.map((r) => r.stats);
  const gen = st.find((s) => s.phase === "generating"), read = st.find((s) => s.phase === "reading");
  if (row && row.queued > 0) setPill("queued", `${row.queued} queued`);
  else if (gen) setPill("generating", gen.tok_s != null ? `Generating · ${fmt(gen.tok_s, 1)} tok/s` : "Generating");
  else if (read) setPill("reading", "Reading prompt");
  else if (row && row.state === "loading") setPill("reading", "Loading model");
  else setPill("idle", row && row.state === "ready" ? "Idle" : status.status === "swapping" ? "Swapping" : "Ready");
}

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline">${esc(codes[+i])}</code>`);
}
function codeBlock(lang, code) {
  return `<div class="st-code"><div class="st-code__head"><span>${esc(lang || "code")}</span>` +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="Copy code">${icon("copy")}</button></div>` +
    `<pre><code>${esc(code)}</code></pre></div>`;
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest); break; }         // still streaming
    html += codeBlock(m[2].trim(), rest.slice(0, end.index));
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
const DEFAULTS = {thinking: "", temperature: "", top_p: "", top_k: "", max: "", seed: "", show: true};
let settings = {...DEFAULTS, ...store.get("sampling", {})};
let messages = store.get("history", []);
let attachments = [];                 // {kind, name, url | text}
let busy = null;                      // {controller, msg}

// pictures are not kept (a data URL can be megabytes): the history keeps their names
function saveChat() {
  store.set("history", messages.map((m) => ({...m, images: (m.images || []).map((i) => ({name: i.name})),
                                              files: (m.files || []).map((f) => ({name: f.name}))})));
}
function timeStr(t) { return new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        if (im.url) { const img = document.createElement("img"); img.src = im.url; img.alt = im.name || "image"; wrap.appendChild(img); }
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || "image"); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `You · ${timeStr(m.time)}`;
    el.appendChild(meta);
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="model-chip"></span><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="Copy the answer" title="Copy">${icon("copy")}</button></div>`;
    updateAssistant(el, m, false);
  }
  return el;
}
function updateAssistant(el, m, streaming) {
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && !m.text;
    el.querySelector(".think-title").textContent = thinkingNow ? "Thinking…" :
      m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
    const body = el.querySelector(".thinking");
    if (det.open || thinkingNow) body.textContent = m.reasoning;
    else body.dataset.pending = "1";
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
  }
  const bubble = el.querySelector(".st-bubble");
  if (m.error) {
    bubble.innerHTML = `<div class="msg-error"></div>`;
    bubble.firstChild.textContent = m.error;
  } else if (!m.text && streaming) {
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">Writing</span>` :
      `<span class="muted cursor">${esc(m.waiting || "")}</span>`;
  } else if (!m.text && m.stopped) {
    bubble.innerHTML = `<span class="muted">Stopped before the answer started</span>`;
  } else {
    bubble.innerHTML = markdown(m.text || "");
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  el.querySelector(".model-chip").textContent = m.model ? `${m.model} ·` : "";
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? "" : m.stopped ? "Stopped" : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
}
function renderChat() {
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = messages.length > 0;
  messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  scrollDown(true);
}
function nearBottom() { const s = $("chat-scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }
function scrollDown(force) { const s = $("chat-scroll"); if (force || nearBottom()) s.scrollTop = s.scrollHeight; }

$("chat").addEventListener("click", (e) => {
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

function apiMessages() {
  const out = [];
  for (const m of messages) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))] : text});
    } else if (!(busy && busy.msg === m) && !m.error) {   // the answer being asked for now is not history yet
      // a turn with no answer text (a stop before the first token) still goes back, so the history alternates
      const msg = {role: "assistant", content: m.text || ""};
      if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
      out.push(msg);
    }
  }
  return out;
}

function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = on;
  $("model").disabled = on;
  $("composer-hint").textContent = on ? "" : "Shift+Enter: new line";
}

// What a refusal means, in words: a 409 model_leased names the leases in the way (the lease contract's conflicts)
function refusal(status, err, id) {
  const e = err || {};
  if (status === 409 && e.code === "model_leased") {
    const who = (e.conflicts || []).map((c) => `${c.model} (leased by ${c.holder}${c.inflight ? `, ${c.inflight} running` : ""})`);
    return `${id} cannot load now: it would evict ${who.length ? who.join(", ") : "a leased model"}. ` +
           "Pick a model that fits beside it, or try again once the lease ends.";
  }
  if (status === 404 && e.code === "model_not_found") return `${id} is no longer configured (the router's config changed). Pick another model.`;
  if (status === 503) return "The router is stopped (start it from the dashboard).";
  return e.message || `HTTP ${status}`;
}

// The reply's own numbers: llama.cpp's timings (both engines send them), else usage and the page's clock
function replyMeta(timings, usage, firstAt, stopped) {
  const parts = [];
  if (timings && timings.predicted_n != null) {
    parts.push(`${fmt(timings.predicted_n)} tokens`);
    if (timings.predicted_per_second) parts.push(`${fmt(timings.predicted_per_second, 1)} tok/s`);
    const read = timings.prompt_n || 0, cached = timings.cache_n || 0;
    parts.push(`prompt ${fmt(read + cached)} (${fmt(cached)} cached)`);
    if (timings.prompt_per_second && read > 0) parts.push(`prefill ${fmt(timings.prompt_per_second)} tok/s`);
  } else if (usage && usage.completion_tokens) {
    const secs = firstAt ? (performance.now() - firstAt) / 1000 : 0;
    parts.push(`${fmt(usage.completion_tokens)} tokens`);
    if (secs > 0.25) parts.push(`${fmt(usage.completion_tokens / secs, 1)} tok/s`);
    const cached = ((usage.prompt_tokens_details || {}).cached_tokens) || 0;
    if (usage.prompt_tokens != null) parts.push(`prompt ${fmt(usage.prompt_tokens)} (${fmt(cached)} cached)`);
  }
  if (stopped) parts.push("stopped");
  return parts.join(" · ");
}

async function send() {
  const text = $("input").value.trim();
  if ((!text && !attachments.length) || busy) return;
  if (!model) { toast("warn", "No model", "The router lists no model yet."); return; }
  messages.push({role: "user", text, images: attachments.filter((a) => a.kind !== "file"),
                 files: attachments.filter((a) => a.kind === "file"), time: Date.now()});
  attachments = [];
  renderAttachments();
  $("input").value = "";
  autosize();
  const row = status && status.models ? status.models[model] : null;
  const m = {role: "assistant", text: "", reasoning: "", time: Date.now(), model,
             waiting: row && row.state !== "ready" ? "Loading the model" : ""};
  messages.push(m);
  renderChat();
  const el = $("chat").lastElementChild;
  const controller = new AbortController();
  busy = {controller, msg: m};
  setBusy(true);

  // only what the user set: the model's own defaults (and the router's default reasoning effort) apply otherwise
  const body = {model, messages: apiMessages(), stream: true, stream_options: {include_usage: true}};
  if (settings.thinking) body.reasoning_effort = settings.thinking;
  if (settings.temperature !== "") body.temperature = +settings.temperature;
  if (settings.top_p !== "") body.top_p = +settings.top_p;
  if (settings.top_k !== "") body.top_k = +settings.top_k;
  if (settings.seed !== "") body.seed = +settings.seed;
  if (settings.max !== "") body.max_tokens = +settings.max;

  let firstAt = null, thinkStart = null, usage = null, timings = null, frame = 0;
  const paint = () => { frame = 0; updateAssistant(el, m, true); scrollDown(); };
  try {
    const r = await fetch("/v1/chat/completions", {method: "POST", headers: {"Content-Type": "application/json"},
                                                    body: JSON.stringify(body), signal: controller.signal});
    if (!r.ok) {
      let err = null;
      try { err = (await r.json()).error; } catch (e) { /* not json */ }
      throw new Error(refusal(r.status, err, model));
    }
    m.waiting = "";
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || "the engine reported an error");
        if (j.usage) usage = j.usage;
        if (j.timings) timings = j.timings;
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          m.text += d.content;
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
    }
  } catch (e) {
    // the stop button aborts the fetch; the router sees the connection close and cancels the request upstream
    if (e.name === "AbortError") m.stopped = true;
    else { m.error = e.message || String(e); toast("error", "The request failed", m.error, 8000); }
  }
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  m.waiting = "";
  m.meta = replyMeta(timings, usage, firstAt, m.stopped) || (m.stopped ? "Stopped" : "");
  busy = null;
  setBusy(false);
  if (frame) cancelAnimationFrame(frame);
  updateAssistant(el, m, false);
  saveChat();
  scrollDown();
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (busy) busy.controller.abort(); };
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight * 0.4)}px`; }
$("input").addEventListener("input", autosize);

$("new-btn").onclick = () => {
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  if (!messages.length) return;
  const backup = messages;
  messages = [];
  saveChat();
  renderChat();
  toast("info", "New chat", "The last one was cleared.", 6000, {label: "Undo", run: () => { messages = backup; saveChat(); renderChat(); }});
};
$("export-btn").onclick = () => {
  if (!messages.length) { toast("info", "Nothing to save yet"); return; }
  const md = messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${m.model || "assistant"}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}` +
    `${m.text || m.error || ""}\n${m.meta ? `\n_${m.meta}_\n` : ""}`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `llama-router-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures (for a model whose /v1/models row lists image input) and text files: the attach button,
// dropping them on the chat, or pasting a picture
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql|nix)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
function addFiles(files) {
  const images = takesImages(model);
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!images) { toast("warn", "No image input", `${model} takes text only (its /v1/models row lists no image input).`); continue; }
      if (f.size > 20e6) { toast("warn", "Picture too large", `${f.name} is over 20 MB.`); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.push({kind: "image", name: f.name || "pasted image", url: r.result}); renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) { toast("warn", "Not a text file", `${f.name}: attach text files (code, notes, logs, data)${images ? " or pictures" : ""}.`); continue; }
    if (f.size > MAX_TEXT_FILE) { toast("warn", "File too large", `${f.name} is over 512 KB.`); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", "Not a text file", `${f.name} looks like a binary file.`); return; }
      attachments.push({kind: "file", name: f.name, text});
      renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = icon(a.kind === "file" ? "attach" : "image", "st-icon st-icon--sm");
    c.append(a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", "Remove");
    x.innerHTML = icon("trash");
    x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
for (const id of ["chat", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
$("input").addEventListener("paste", (e) => {
  if (!takesImages(model)) return;
  const files = [...(e.clipboardData || {}).files || []].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); }
});

// ------------------------------------------------------------------ the sampling drawer (kept in this browser)
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) loadDrawer();
}
function loadDrawer(s = settings) {
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === (s.thinking || "")));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  outputs();
}
function outputs() {
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  $("o-thinking").textContent = sel ? {"": "the model's default", none: "answers right away", low: "short",
                                       medium: "medium", high: "thorough"}[sel.dataset.v] : "";
}
for (const b of $("s-thinking").children) b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
$("s-show").onclick = () => $("s-show").setAttribute("aria-checked", String($("s-show").getAttribute("aria-checked") !== "true"));
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = () => {
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  const v = (id) => $(id).value.trim();
  settings = {thinking: sel ? sel.dataset.v : "", temperature: v("s-temp"), top_p: v("s-topp"), top_k: v("s-topk"),
              max: v("s-max"), seed: v("s-seed"), show: $("s-show").getAttribute("aria-checked") === "true"};
  store.set("sampling", settings);
  openDrawer(false);
  toast("success", "Sampling saved", "Kept in this browser; empty fields use the model's defaults.");
};
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ start
setBusy(false);
renderChat();
loadModels();
pollStatus();
$("input").focus();

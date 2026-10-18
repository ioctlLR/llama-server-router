// The dashboard's footprint block: the per-replica VRAM the GET /status the page already polls carries
// (src/footprint/estimate.py's projection, the sampler's p95, the correction, and the per-card VRAM no
// replica accounts for), drawn at the top of the replica popover (replicas.js renderReplicas). No fetch:
// it reads only the /status the page polls every 2 s.

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "—" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d}));
const mib = (n) => (n == null || Number.isNaN(n) ? "—" : `${fmt(n)} MiB`);   // a null is a dash, not 0

// The footprint block for one model's popover, from a GET /status reply; "" when it has nothing to show
export function footprintBlock(status, model) {
  const row = (status.models || {})[model];
  const fp = row && row.footprint;
  const foot = status.footprint || {};
  const cards = foot.unattributed || {};
  const device = foot.device || {};
  const cardKeys = Object.keys(cards);
  if (!fp && !cardKeys.length) return "";
  const unloaded = row && row.state === "unloaded";
  const note = unloaded ? ` <span class="muted">from the last window</span>` : "";
  let html = "";
  if (fp) {
    const facts = [
      ["Projected", mib(fp.projected_vram_mib),
       "Sum of the known terms only. llama.cpp's misc is always unknown; an unloaded Strata model's projection leaves out terms it does not know yet (expert cache, compute, MTP), so it jumps when the model loads."],
      ["Measured p95", `${mib(fp.measured_vram_p95_mib)}${note}`,
       "p95 over the sampler's 2 hour window; kept after an unload, so it is history, not live."],
      ["Correction", fp.correction == null ? "—" : `×${Number(fp.correction).toFixed(2)}${note}`,
       "EWMA of measured over projected per replica; survives an unload."],
    ];
    html += `<div class="rp-sub"><span class="panel-title">VRAM footprint (per replica)</span></div>` +
      `<dl class="rp-facts">${facts.map(([k, v, t]) => `<dt title="${esc(t)}">${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`;
  }
  if (cardKeys.length) {
    const rows = cardKeys.map((key) => {
      const c = cards[key] || {};
      const d = device[key];
      const used = d && d.used_mib != null ? ` <span class="muted">· card used ${fmt(d.used_mib)}${d.total_mib != null ? ` of ${fmt(d.total_mib)}` : ""} MiB</span>` : "";
      return `<dt title="Unattributed: VRAM in use on the card that no replica accounts for (last sample, window p95 and max). The card line is its device-wide used and total VRAM.">Card ${esc(key)}</dt><dd>last ${fmt(c.last)} · p95 ${fmt(c.p95)} · max ${fmt(c.max)} MiB${used}</dd>`;
    }).join("");
    html += `<div class="rp-sub"><span class="panel-title" title="VRAM in use on the card that no replica of the router accounts for.">Unattributed VRAM per card</span></div>` +
      `<dl class="rp-facts">${rows}</dl>`;
  }
  return html;
}

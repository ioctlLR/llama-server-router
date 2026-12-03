// Compact numbers for axes and stat cells: 1234 -> 1.2k, 2500000 -> 2.5M.
export function fmtNum(v) {
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(a >= 1e10 ? 0 : 1) + 'B';
  if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + 'M';
  if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + 'k';
  return String(v);
}

// A tok/s rate in four characters or so: 31.2, 412, 1.8k; '–' for none.
export function fmtRate(v) {
  if (v == null || !isFinite(v)) return '–';
  if (v >= 1000) return fmtNum(Math.round(v));
  return v >= 100 ? v.toFixed(0) : v.toFixed(1);
}

// A VRAM size in MiB for a row: 47 MiB, 18.4 GiB; '–' for none (null is not 0).
export function fmtMib(v) {
  if (v == null || !isFinite(v)) return '–';
  return v >= 1024 ? (v / 1024).toFixed(1) + ' GiB' : Math.round(v) + ' MiB';
}

export function formatTime(ts) {
  return new Date(ts * 1000).toLocaleString([], {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

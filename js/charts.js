// Minimal canvas plotting (scatter/line) with axes. No dependencies.

function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 400;
  const h = canvas.clientHeight || Number(canvas.getAttribute("height")) || 220;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}

function fmt(v) {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(1);
  return +v.toPrecision(5) + "";
}

function quantile(arr, q) {
  const a = Array.from(arr).filter(Number.isFinite).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))] : 0;
}

/**
 * plot(canvas, series, opts)
 * series: [{x, y, type: "dots"|"line", color, size}]
 * opts: {xlabel, ylabel, robustY: true (clip y to 0.5–99.5 percentile), vline}
 */
export function plot(canvas, series, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const pad = { l: 58, r: 12, t: 10, b: 34 };
  const xs = series.flatMap((s) => Array.from(s.x));
  const ys = series.flatMap((s) => Array.from(s.y));
  let x0 = opts.xmin ?? Math.min(...xs), x1 = opts.xmax ?? Math.max(...xs);
  let y0 = opts.robustY ? quantile(ys, 0.002) : Math.min(...ys);
  let y1 = opts.robustY ? quantile(ys, 0.998) : Math.max(...ys);
  if (opts.ymin !== undefined) y0 = opts.ymin;
  const yp = (y1 - y0) * 0.08 || 1;
  y0 -= yp; y1 += yp;
  const X = (v) => pad.l + ((v - x0) / (x1 - x0 || 1)) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((v - y0) / (y1 - y0 || 1)) * (h - pad.t - pad.b);

  const css = getComputedStyle(document.documentElement);
  const line = css.getPropertyValue("--line").trim() || "#333";
  const muted = css.getPropertyValue("--muted").trim() || "#999";
  ctx.font = "11px system-ui, sans-serif";
  ctx.strokeStyle = line; ctx.fillStyle = muted; ctx.lineWidth = 1;

  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const v of niceTicks(x0, x1, 6)) {
    ctx.beginPath(); ctx.moveTo(X(v), pad.t); ctx.lineTo(X(v), h - pad.b); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillText(fmt(v), X(v), h - pad.b + 4);
  }
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of niceTicks(y0, y1, 4)) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.globalAlpha = 0.35; ctx.stroke(); ctx.globalAlpha = 1;
    ctx.fillText(fmt(v), pad.l - 6, Y(v));
  }
  if (opts.xlabel) { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(opts.xlabel, (pad.l + w - pad.r) / 2, h - 2); }
  if (opts.ylabel) {
    ctx.save(); ctx.translate(11, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(opts.ylabel, 0, 0); ctx.restore();
  }

  ctx.save();
  ctx.beginPath(); ctx.rect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b); ctx.clip();
  for (const s of series) {
    ctx.fillStyle = ctx.strokeStyle = s.color || "#7c8cff";
    if (s.type === "line") {
      ctx.lineWidth = s.width || 1.2; ctx.beginPath();
      for (let i = 0; i < s.x.length; i++) { const px = X(s.x[i]), py = Y(s.y[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
      ctx.stroke();
    } else {
      const r = s.size || 1.3;
      ctx.globalAlpha = s.alpha ?? 0.55;
      for (let i = 0; i < s.x.length; i++) ctx.fillRect(X(s.x[i]) - r / 2, Y(s.y[i]) - r / 2, r, r);
      ctx.globalAlpha = 1;
    }
  }
  if (opts.vline !== undefined) {
    ctx.strokeStyle = "#ef6b73"; ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(X(opts.vline), pad.t); ctx.lineTo(X(opts.vline), h - pad.b); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
}

/** Reduce a long series to at most n points (keeps the plot fast). */
export function thin(x, y, n = 6000) {
  if (x.length <= n) return { x, y };
  const step = x.length / n, ox = [], oy = [];
  for (let i = 0; i < n; i++) { const j = Math.floor(i * step); ox.push(x[j]); oy.push(y[j]); }
  return { x: ox, y: oy };
}

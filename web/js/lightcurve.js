// Light curve utilities: CSV parsing, detrending, Box Least Squares (BLS) search, folding.

const TIME_NAMES = ["time", "btjd", "bjd", "bkjd", "mjd", "jd", "t"];
const FLUX_NAMES = ["flux", "pdcsap_flux", "sap_flux", "norm_flux", "flux_norm", "f", "rel_flux"];

/** Parse a light-curve CSV/whitespace table into {t, f} arrays (finite values only, sorted). */
export function parseLightCurve(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#"));
  if (lines.length < 10) throw new Error("File has fewer than 10 data rows.");
  const sep = lines[0].includes(",") ? "," : /\s+/;
  const split = (l) => l.trim().split(sep).map((s) => s.trim().replace(/^"|"$/g, ""));
  let header = split(lines[0]);
  let start = 1;
  let ti = -1, fi = -1;
  const hasHeader = header.some((h) => Number.isNaN(parseFloat(h)));
  if (hasHeader) {
    const low = header.map((h) => h.toLowerCase());
    ti = low.findIndex((h) => TIME_NAMES.includes(h));
    fi = low.findIndex((h) => FLUX_NAMES.includes(h));
  } else {
    start = 0;
  }
  if (ti < 0) ti = 0;
  if (fi < 0) fi = ti === 0 ? 1 : 0;
  const t = [], f = [];
  for (let i = start; i < lines.length; i++) {
    const c = split(lines[i]);
    const a = parseFloat(c[ti]), b = parseFloat(c[fi]);
    if (Number.isFinite(a) && Number.isFinite(b)) { t.push(a); f.push(b); }
  }
  if (t.length < 10) throw new Error("Could not find numeric time and flux columns.");
  const idx = t.map((_, i) => i).sort((i, j) => t[i] - t[j]);
  return {
    t: Float64Array.from(idx, (i) => t[i]),
    f: Float64Array.from(idx, (i) => f[i]),
    columns: hasHeader ? [header[ti], header[fi]] : ["col 1", "col 2"],
  };
}

function median(arr) {
  const a = Array.from(arr).sort((x, y) => x - y);
  const n = a.length;
  return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : NaN;
}

/**
 * Normalise and flatten: divide by a running median computed on `window`-day chunks (0.5 d keeps transits up to ~8 h intact)
 * (linearly interpolated), then clip strong upward outliers (flares, cosmic rays).
 */
export function detrend(t, f, window = 0.5, mask = null) {
  const med = median(f);
  const fn = Float64Array.from(f, (v) => v / med);
  const knotsT = [], knotsF = [];
  let i = 0;
  while (i < t.length) {
    const t0 = t[i];
    const chunk = [];
    let tsum = 0;
    // masked points (known transits) are excluded from the trend, not from the output
    while (i < t.length && t[i] < t0 + window) {
      if (!mask || !mask[i]) { chunk.push(fn[i]); tsum += t[i]; }
      i++;
    }
    if (chunk.length >= 5) { knotsT.push(tsum / chunk.length); knotsF.push(median(chunk)); }
  }
  const trend = new Float64Array(t.length);
  let k = 0;
  for (let j = 0; j < t.length; j++) {
    if (knotsT.length < 2) { trend[j] = 1; continue; }
    while (k < knotsT.length - 2 && t[j] > knotsT[k + 1]) k++;
    const a = Math.max(0, Math.min(1, (t[j] - knotsT[k]) / (knotsT[k + 1] - knotsT[k])));
    trend[j] = knotsF[k] + a * (knotsF[k + 1] - knotsF[k]);
  }
  const flat = Float64Array.from(fn, (v, j) => v / trend[j]);
  const resid = Array.from(flat, (v) => Math.abs(v - 1));
  const mad = median(resid) * 1.4826 || 1e-6;
  const keepT = [], keepF = [];
  flat.forEach((v, j) => { if (v - 1 < 5 * mad) { keepT.push(t[j]); keepF.push(v); } });
  return { t: Float64Array.from(keepT), f: Float64Array.from(keepF), norm: fn, trend, noise: mad };
}

const DURATIONS = [0.03, 0.045, 0.06, 0.08, 0.11, 0.15, 0.2, 0.28, 0.36]; // days

/**
 * Box Least Squares over a log-spaced period grid. Runs in slices and yields to the UI.
 * Returns {periods, power, best}.
 */
export async function bls(t, f, { pmin = 0.5, pmax = 20, onProgress } = {}) {
  const n = t.length;
  const T = t[n - 1] - t[0];
  pmax = Math.min(pmax, T / 2);
  if (pmax <= pmin) throw new Error(`Baseline is ${T.toFixed(1)} d. Max period must be at most half of it and above the min period.`);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += f[i];
  mean /= n;
  const y = Float64Array.from(f, (v) => v - mean);

  const dlnP = Math.max(DURATIONS[0] / (3 * T), 2e-5);
  let nP = Math.ceil(Math.log(pmax / pmin) / dlnP);
  const capped = nP > 30000;
  nP = Math.min(nP, 30000);
  const step = Math.log(pmax / pmin) / nP;
  const periods = new Float64Array(nP), power = new Float64Array(nP);
  const best = { power: -1 };

  const binW = 0.01; // days
  for (let p = 0; p < nP; p++) {
    const P = pmin * Math.exp(p * step);
    const nb = Math.max(50, Math.min(3000, Math.ceil(P / binW)));
    const sy = new Float64Array(nb), cnt = new Float64Array(nb);
    for (let i = 0; i < n; i++) {
      let ph = ((t[i] - t[0]) / P) % 1;
      const b = Math.floor(ph * nb);
      sy[b] += y[i]; cnt[b]++;
    }
    // prefix sums over a doubled array to handle wrap-around
    const cs = new Float64Array(2 * nb + 1), cc = new Float64Array(2 * nb + 1);
    for (let b = 0; b < 2 * nb; b++) { cs[b + 1] = cs[b] + sy[b % nb]; cc[b + 1] = cc[b] + cnt[b % nb]; }
    let bestHere = 0, arg = null;
    for (const d of DURATIONS) {
      const k = Math.round((d / P) * nb);
      if (k < 1 || k > nb / 4) continue;
      for (let s = 0; s < nb; s++) {
        const s_ = cs[s + k] - cs[s];
        if (s_ >= 0) continue; // transit = dip
        const nin = cc[s + k] - cc[s];
        if (nin < 3 || nin > n - 3) continue;
        const r = nin / n;
        const pw = (s_ * s_) / (r * (1 - r));
        if (pw > bestHere) { bestHere = pw; arg = { s, k, nb, nin, s_ }; }
      }
    }
    periods[p] = P;
    power[p] = bestHere;
    if (bestHere > best.power && arg) {
      const depth = (-arg.s_ * n) / (arg.nin * (n - arg.nin));
      const phaseCenter = (arg.s + arg.k / 2) / arg.nb;
      best.power = bestHere;
      best.period = P;
      best.duration = (arg.k / arg.nb) * P;
      best.depth = depth;
      best.t0 = t[0] + phaseCenter * P;
      best.nin = arg.nin;
    }
    if (onProgress && p % 400 === 0) { onProgress(p / nP); await new Promise((r) => setTimeout(r)); }
  }
  if (best.power < 0) throw new Error("No transit-like dip found in this period range.");

  // noise outside transit -> SNR
  let ss = 0, m = 0;
  for (let i = 0; i < n; i++) {
    const ph = foldPhase(t[i], best.t0, best.period);
    if (Math.abs(ph) * best.period > best.duration) { ss += y[i] * y[i]; m++; }
  }
  const sigma = Math.sqrt(ss / Math.max(1, m));
  best.snr = (best.depth / sigma) * Math.sqrt(best.nin);
  best.ntransits = Math.floor(T / best.period) + 1;
  best.capped = capped;
  return { periods, power, best };
}

/**
 * Second pass once a period is known: detrend again with the transits masked so the
 * trend doesn't eat into them, then measure the depth from the transit core
 * (central half of the duration) against the out-of-transit median.
 */
export function refine(tRaw, fRaw, best) {
  const mask = Uint8Array.from(tRaw, (x) => Math.abs(foldPhase(x, best.t0, best.period)) * best.period < best.duration);
  const d = detrend(tRaw, fRaw, 0.5, mask);
  const core = [], out = [];
  for (let i = 0; i < d.t.length; i++) {
    const dt = Math.abs(foldPhase(d.t[i], best.t0, best.period)) * best.period;
    if (dt < best.duration / 4) core.push(d.f[i]);
    else if (dt > best.duration) out.push(d.f[i]);
  }
  if (core.length >= 3 && out.length >= 10) {
    const base = median(out);
    const depth = base - core.reduce((a, b) => a + b, 0) / core.length;
    const sigma = Math.sqrt(out.reduce((a, v) => a + (v - base) ** 2, 0) / out.length);
    const nin = d.t.filter((x) => Math.abs(foldPhase(x, best.t0, best.period)) * best.period < best.duration / 2).length;
    if (depth > 0) Object.assign(best, { depth, snr: (depth / sigma) * Math.sqrt(Math.max(1, nin)) });
  }
  return d;
}

/** Phase in [-0.5, 0.5) with transit at 0. */
export function foldPhase(t, t0, P) {
  let ph = ((t - t0) / P) % 1;
  if (ph < -0.5) ph += 1;
  if (ph >= 0.5) ph -= 1;
  return ph;
}

/** Synthetic TESS-like light curve with one transiting planet, for demos. */
export function demoLightCurve() {
  const P = 3.853, t0 = 1.7, dur = 0.11, depth = 0.0016, noise = 0.0007;
  const t = [], f = [];
  let seed = 7;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
  for (let x = 0; x < 27; x += 2 / 1440) {
    if (x > 13.2 && x < 14.4) continue; // mid-sector data gap
    const ph = Math.abs(foldPhase(x, t0, P)) * P;
    let flux = 1 + 0.002 * Math.sin((2 * Math.PI * x) / 6.3) + 0.0008 * Math.sin((2 * Math.PI * x) / 1.7);
    if (ph < dur / 2) {
      // trapezoid-ish transit with short ingress/egress
      const edge = Math.min(1, (dur / 2 - ph) / (dur * 0.12));
      flux -= depth * edge;
    }
    t.push(1325 + x);
    f.push((flux + noise * gauss()) * 51234);
  }
  return { t: Float64Array.from(t), f: Float64Array.from(f), columns: ["time", "flux"], truth: { P, dur, depth } };
}

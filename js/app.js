import { predictProba, sensitivity } from "./models.js";
import { parseLightCurve, detrend, bls, refine, foldPhase, demoLightCurve } from "./lightcurve.js";
import { plot, thin } from "./charts.js";

// ---------------------------------------------------------------------------
// Feature labels / units (keys match the archive column names)
// ---------------------------------------------------------------------------
const FEATURE_INFO = {
  koi_fpflag_nt: ["Not transit-like flag", "", "flag"],
  koi_fpflag_ss: ["Stellar eclipse flag", "", "flag"],
  koi_fpflag_co: ["Centroid offset flag", "", "flag"],
  koi_fpflag_ec: ["Ephemeris match flag", "", "flag"],
  koi_period: ["Orbital period", "days"],
  koi_depth: ["Transit depth", "ppm"],
  koi_duration: ["Transit duration", "hours"],
  koi_model_snr: ["Transit SNR", ""],
  koi_prad: ["Planet radius", "R⊕"],
  koi_srad: ["Stellar radius", "R☉"],
  koi_impact: ["Impact parameter", ""],
  koi_steff: ["Stellar Teff", "K"],
  koi_slogg: ["Stellar log g", "cgs"],
  pl_orbper: ["Orbital period", "days"],
  pl_trandur: ["Transit duration", "hours"],
  pl_trandurh: ["Transit duration", "hours"],
  pl_trandep: ["Transit depth", "%"],
  pl_rade: ["Planet radius", "R⊕"],
  pl_ratror: ["Planet/star radius ratio", ""],
  pl_ratdor: ["Semi-major axis / R★", ""],
  pl_imppar: ["Impact parameter", ""],
  pl_insol: ["Insolation", "S⊕"],
  pl_eqt: ["Equilibrium temp.", "K"],
  st_teff: ["Stellar Teff", "K"],
  st_logg: ["Stellar log g", "cgs"],
  st_rad: ["Stellar radius", "R☉"],
  st_mass: ["Stellar mass", "M☉"],
  st_met: ["Stellar metallicity", "dex"],
  st_tmag: ["TESS magnitude", "mag"],
  st_dist: ["Distance", "pc"],
  sy_kepmag: ["Kepler magnitude", "mag"],
  sy_dist: ["Distance", "pc"],
};
const UNIT_OVERRIDE = { tess: { pl_trandep: "ppm" } };

const LOOKUP_HINTS = {
  kepler: "Search Kepler Objects of Interest by KOI name (e.g. K00752.01) or Kepler name (e.g. Kepler-227 b).",
  k2: "Search K2 planets and candidates by name (e.g. K2-18 b) or host star.",
  tess: "Search TESS Objects of Interest by TOI number (e.g. TOI-700.01) or TIC ID.",
};

// ---------------------------------------------------------------------------
// State + loading
// ---------------------------------------------------------------------------
const state = {
  manifest: null,
  mission: "kepler",
  modelCache: {},
  objectCache: {},
  batch: null,
  lc: null,
  lcResult: null,
};

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clsKey = (c) => "cls-" + c.replace(/\s+/g, "-");
const pct = (v) => (v * 100).toFixed(1) + "%";

function showStatus(msg) {
  const el = $("#status");
  el.hidden = !msg;
  el.textContent = msg || "";
}

async function fetchJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

const cfg = () => state.manifest[state.mission];
const unitOf = (f) => UNIT_OVERRIDE[state.mission]?.[f] ?? FEATURE_INFO[f]?.[1] ?? "";
const labelOf = (f) => FEATURE_INFO[f]?.[0] ?? f;

async function getModel(mission, name) {
  const key = `${mission}/${name}`;
  if (!state.modelCache[key]) state.modelCache[key] = fetchJSON(state.manifest[mission].models[name].file);
  return state.modelCache[key];
}

async function getModels(mission, choice) {
  const names = choice === "ensemble" ? Object.keys(state.manifest[mission].models) : [choice];
  return Promise.all(names.map((n) => getModel(mission, n)));
}

async function getObjects(mission) {
  if (!state.objectCache[mission]) state.objectCache[mission] = fetchJSON(state.manifest[mission].objects);
  return state.objectCache[mission];
}

function predictWith(models, x) {
  const ps = models.map((m) => predictProba(m, x));
  return ps[0].map((_, k) => ps.reduce((a, p) => a + p[k], 0) / ps.length);
}

// ---------------------------------------------------------------------------
// Predict tab
// ---------------------------------------------------------------------------
function buildForm() {
  const c = cfg();
  const form = $("#feature-form");
  form.innerHTML = c.features.map((f) => {
    const flag = FEATURE_INFO[f]?.[2] === "flag";
    const unit = unitOf(f);
    const s = c.stats[f];
    const input = flag
      ? `<select name="${f}" id="f-${f}"><option value="0">0 (not flagged)</option><option value="1">1 (flagged)</option><option value="">unknown</option></select>`
      : `<input type="number" step="any" name="${f}" id="f-${f}" placeholder="unknown">`;
    return `<div class="field ${flag ? "flag" : ""}" data-f="${f}">
      <label for="f-${f}">${esc(labelOf(f))} ${unit ? `<span class="unit">(${esc(unit)})</span>` : ""}</label>
      ${input}
      <div class="hint">${flag ? "" : `typical ${fmtNum(s.p01)} – ${fmtNum(s.p99)}`}</div>
    </div>`;
  }).join("");
  form.oninput = () => runPredict();
  fillValues(Object.fromEntries(c.features.map((f) => [f, c.stats[f].median])));
}

function fmtNum(v) {
  if (v === null || v === undefined) return "–";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.01 || a >= 1e5)) return v.toExponential(2);
  return +v.toPrecision(4) + "";
}

function fillValues(values) {
  for (const f of cfg().features) {
    const el = $(`#f-${f}`);
    if (!el) continue;
    const v = values[f];
    el.value = v === null || v === undefined || Number.isNaN(v) ? "" : String(v);
  }
  runPredict();
}

function readForm() {
  return cfg().features.map((f) => {
    const raw = $(`#f-${f}`).value;
    if (raw === "" || raw === null) return null;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? v : null;
  });
}

let predictToken = 0;
async function runPredict() {
  const token = ++predictToken;
  const c = cfg();
  const x = readForm();

  // range validation
  c.features.forEach((f, i) => {
    const field = $(`.field[data-f="${f}"]`);
    const s = c.stats[f];
    if (!field || FEATURE_INFO[f]?.[2] === "flag") return;
    const v = x[i];
    const out = v !== null && (v < s.p01 || v > s.p99);
    field.classList.toggle("out", out);
    field.querySelector(".hint").textContent = v === null
      ? `unknown · typical ${fmtNum(s.p01)} – ${fmtNum(s.p99)}`
      : out ? `outside typical range ${fmtNum(s.p01)} – ${fmtNum(s.p99)}` : `typical ${fmtNum(s.p01)} – ${fmtNum(s.p99)}`;
  });

  const choice = $("#model-select").value;
  let models;
  try {
    models = await getModels(state.mission, choice);
  } catch (e) {
    $("#predict-result").innerHTML = `<p class="mismatch">Could not load model: ${esc(e.message)}</p>`;
    return;
  }
  if (token !== predictToken) return;

  const p = predictWith(models, x);
  const top = p.indexOf(Math.max(...p));
  const known = x.filter((v) => v !== null).length;
  $("#predict-result").innerHTML = `
    <div class="verdict ${clsKey(c.classes[top])}">${esc(c.classes[top])}</div>
    <div class="conf">${pct(p[top])} confidence · ${known}/${x.length} features provided</div>
    <div class="bars">${c.classes.map((cl, k) => bar(cl, p[k], pct(p[k]), clsColor(cl))).join("")}</div>`;

  const baseline = c.features.map((f) => c.stats[f].median);
  const sens = models.map((m) => sensitivity(m, x, baseline));
  const avg = x.map((_, i) => sens.reduce((a, s) => a + s[i], 0) / sens.length);
  const order = avg.map((v, i) => [v, i]).filter(([v]) => Math.abs(v) > 0.001).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 8);
  const maxAbs = Math.max(0.01, ...order.map(([v]) => Math.abs(v)));
  $("#predict-drivers").innerHTML = order.length
    ? order.map(([v, i]) => bar(labelOf(c.features[i]), Math.abs(v) / maxAbs, (v >= 0 ? "+" : "−") + Math.abs(v * 100).toFixed(1) + " pt", v >= 0 ? null : "neg")).join("")
    : `<p class="muted small">No value differs enough from the archive median to move the result. Edit a field or load an object to see what drives it.</p>`;
}

function clsColor(c) {
  if (c === "CONFIRMED" || c === "PLANET") return "var(--planet)";
  if (c === "CANDIDATE") return "var(--cand)";
  return "var(--fp)";
}

function bar(name, frac, val, color) {
  const neg = color === "neg";
  const style = !neg && color ? `background:${color}` : "";
  return `<div class="bar"><span class="name" title="${esc(name)}">${esc(name)}</span>
    <span class="track"><span class="fill ${neg ? "neg" : ""}" style="width:${Math.max(0, Math.min(1, frac)) * 100}%;${style}"></span></span>
    <span class="val">${esc(val)}</span></div>`;
}

function setSource(row) {
  $("#predict-source").innerHTML = row
    ? `Loaded <b>${esc(row[0])}</b>${row[1] ? " · " + esc(row[1]) : ""} · archive disposition <b>${esc(row[2])}</b>`
    : "";
}

async function fillRandom() {
  const data = await getObjects(state.mission);
  const row = data.rows[Math.floor(Math.random() * data.rows.length)];
  const values = {};
  data.columns.forEach((col, i) => { values[col] = row[i]; });
  fillValues(values);
  showStatus("");
  setSource(row);
}

// ---------------------------------------------------------------------------
// Lookup tab
// ---------------------------------------------------------------------------
let lookupFilter = "ALL";
async function renderLookup() {
  $("#lookup-hint").textContent = LOOKUP_HINTS[state.mission];
  const data = await getObjects(state.mission);
  const disps = [...new Set(data.rows.map((r) => r[2]))].sort();
  $("#lookup-filters").innerHTML = ["ALL", ...disps].map((d) =>
    `<button data-d="${esc(d)}" class="${d === lookupFilter ? "active" : ""}">${esc(d)}</button>`).join("");
  $$("#lookup-filters button").forEach((b) => b.onclick = () => { lookupFilter = b.dataset.d; renderLookup(); });

  const q = $("#lookup-input").value.trim().toLowerCase().replace(/^toi[- ]?/, "");
  let rows = data.rows.filter((r) => lookupFilter === "ALL" || r[2] === lookupFilter);
  if (q) {
    const key = (r) => String(r[0]).toLowerCase().replace(/^toi-/, "");
    const rank = (r) => (key(r) === q ? 0 : key(r).startsWith(q) ? 1 : String(r[1]).toLowerCase().startsWith(q) ? 2 : 3);
    rows = rows.filter((r) => key(r).includes(q) || String(r[1]).toLowerCase().includes(q))
      .map((r) => [rank(r), r]).sort((a, b) => a[0] - b[0]).map(([, r]) => r);
  }
  const shown = rows.slice(0, 60);

  const models = await getModels(state.mission, "ensemble");
  const c = cfg();
  const nf = c.features.length;
  const body = shown.map((r, idx) => {
    const x = r.slice(3, 3 + nf);
    const p = predictWith(models, x);
    const top = p.indexOf(Math.max(...p));
    const agrees = agreement(r[2], c.classes[top]);
    return `<tr class="clickable" data-idx="${idx}">
      <td><b>${esc(r[0])}</b></td><td>${esc(r[1])}</td>
      <td><span class="pill ${clsKey(normDisp(r[2]))}">${esc(r[2])}</span></td>
      <td><span class="pill ${clsKey(c.classes[top])}">${esc(c.classes[top])}</span> ${pct(p[top])}</td>
      <td class="${agrees === true ? "match" : agrees === false ? "mismatch" : "muted"}">${agrees === true ? "✓" : agrees === false ? "✗" : "–"}</td>
    </tr>`;
  }).join("");
  $("#lookup-results").innerHTML = `
    <p class="muted small">${rows.length.toLocaleString()} match${rows.length === 1 ? "" : "es"}${rows.length > shown.length ? ` · showing first ${shown.length}` : ""}. Click a row to open it in Predict.</p>
    <table><thead><tr><th>Object</th><th>Name / host</th><th>Archive disposition</th><th>Model (ensemble)</th><th>Agree</th></tr></thead><tbody>${body}</tbody></table>`;
  $$("#lookup-results tr.clickable").forEach((tr) => tr.onclick = () => {
    const r = shown[Number(tr.dataset.idx)];
    const values = {};
    data.columns.forEach((col, i) => { values[col] = r[i]; });
    switchTab("predict");
    fillValues(values);
    setSource(r);
  });
}

// TESS archive dispositions are fine-grained; map them onto the model's coarse classes.
function normDisp(d) {
  return { FP: "NOT PLANET", FA: "NOT PLANET", PC: "CANDIDATE", APC: "CANDIDATE", CP: "PLANET", KP: "PLANET" }[d] ?? d;
}
function agreement(disp, pred) {
  const n = normDisp(disp);
  if (disp === "APC") return null;
  return n === pred;
}

// ---------------------------------------------------------------------------
// Batch tab
// ---------------------------------------------------------------------------
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", inQ = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQ) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') inQ = false;
      else field += ch;
    } else if (ch === '"') inQ = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.some((v) => v.trim() !== "")) rows.push(row);
      row = [];
    } else field += ch;
  }
  row.push(field);
  if (row.some((v) => v.trim() !== "")) rows.push(row);
  return rows.filter((r) => !String(r[0]).startsWith("#"));
}

const csvCell = (v) => /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v);

function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function runBatch(header, rows, sourceName) {
  const c = cfg();
  const h = header.map((x) => x.trim().toLowerCase());
  const colIdx = c.features.map((f) => h.indexOf(f.toLowerCase()));
  const found = colIdx.filter((i) => i >= 0).length;
  if (found === 0) {
    $("#batch-summary").innerHTML = `<p class="mismatch">None of the ${c.label} feature columns were found. Expected column names like <code>${esc(c.features.slice(0, 4).join(", "))}</code>. Use "Download template".</p>`;
    $("#batch-results").innerHTML = "";
    return;
  }
  const models = await getModels(state.mission, $("#model-select").value);
  const prog = $("#batch-progress");
  prog.hidden = false;
  const out = [];
  for (let r = 0; r < rows.length; r++) {
    const x = colIdx.map((i) => {
      if (i < 0) return null;
      const v = parseFloat(rows[r][i]);
      return Number.isFinite(v) ? v : null;
    });
    const p = predictWith(models, x);
    const top = p.indexOf(Math.max(...p));
    out.push({ row: rows[r], p, top, missing: x.filter((v) => v === null).length });
    if (r % 250 === 0) { prog.firstElementChild.style.width = `${(100 * r) / rows.length}%`; await new Promise((res) => setTimeout(res)); }
  }
  prog.firstElementChild.style.width = "100%";
  setTimeout(() => { prog.hidden = true; }, 400);

  state.batch = { header, out, classes: c.classes, mission: state.mission, sourceName };
  const counts = c.classes.map((_, k) => out.filter((o) => o.top === k).length);
  $("#batch-summary").innerHTML = `
    <div class="stats">
      <div class="stat"><div class="k">Rows</div><div class="v">${out.length.toLocaleString()}</div></div>
      ${c.classes.map((cl, k) => `<div class="stat"><div class="k">${esc(cl)}</div><div class="v ${clsKey(cl)}">${counts[k].toLocaleString()}</div></div>`).join("")}
      <div class="stat"><div class="k">Feature columns matched</div><div class="v">${found}/${c.features.length}</div></div>
    </div>`;
  const preview = out.slice(0, 100);
  const showCols = header.slice(0, 4);
  $("#batch-results").innerHTML = `<p class="muted small">Preview of first ${preview.length} rows. Download to get every row with class probabilities.</p>
    <table><thead><tr><th>#</th>${showCols.map((x) => `<th>${esc(x)}</th>`).join("")}<th>Prediction</th><th>Confidence</th><th>Missing</th></tr></thead>
    <tbody>${preview.map((o, i) => `<tr><td>${i + 1}</td>${showCols.map((_, j) => `<td>${esc(o.row[j])}</td>`).join("")}
      <td><span class="pill ${clsKey(c.classes[o.top])}">${esc(c.classes[o.top])}</span></td><td>${pct(o.p[o.top])}</td><td>${o.missing}</td></tr>`).join("")}</tbody></table>`;
  $("#batch-download").disabled = false;
}

function downloadBatch() {
  const b = state.batch;
  if (!b) return;
  const head = [...b.header, "prediction", "confidence", ...b.classes.map((c) => `p_${c.toLowerCase().replace(/\s+/g, "_")}`)];
  const lines = [head.map(csvCell).join(",")];
  for (const o of b.out) {
    lines.push([...o.row, b.classes[o.top], o.p[o.top].toFixed(4), ...o.p.map((v) => v.toFixed(4))].map(csvCell).join(","));
  }
  download(`exodetect_${b.mission}_predictions.csv`, lines.join("\n"));
}

// ---------------------------------------------------------------------------
// Light curve tab
// ---------------------------------------------------------------------------
function loadLC(lc, label) {
  state.lc = lc;
  state.lcResult = null;
  const T = lc.t[lc.t.length - 1] - lc.t[0];
  $("#lc-info").textContent = `${label}: ${lc.t.length.toLocaleString()} points over ${T.toFixed(1)} days (columns: ${lc.columns.join(", ")}).`;
  $("#lc-pmax").value = Math.min(Number($("#lc-pmax").value) || 20, +(T / 2).toFixed(1));
  $("#lc-run").disabled = false;
  const th = thin(lc.t, lc.f);
  plot($("#lc-raw"), [{ x: th.x, y: th.y, color: "#98a2bd" }], { xlabel: "time (d)", ylabel: "flux", robustY: true });
  ["#lc-power", "#lc-fold"].forEach((s) => { const cv = $(s); cv.getContext("2d").clearRect(0, 0, cv.width, cv.height); });
  $("#lc-result").innerHTML = "";
}

async function runLC() {
  if (!state.lc) return;
  const btn = $("#lc-run");
  btn.disabled = true;
  const { t, f } = state.lc;
  try {
    const d = detrend(t, f);
    const th = thin(t, d.norm);
    const tr = thin(t, d.trend);
    plot($("#lc-raw"), [{ x: th.x, y: th.y, color: "#98a2bd" }, { x: tr.x, y: tr.y, type: "line", color: "#a77bff", width: 1.5 }],
      { xlabel: "time (d)", ylabel: "normalised flux (trend in purple)", robustY: true });
    const pmin = Number($("#lc-pmin").value) || 0.5;
    const pmax = Number($("#lc-pmax").value) || 20;
    $("#lc-result").innerHTML = `<div class="progress"><div></div></div>`;
    const res = await bls(d.t, d.f, { pmin, pmax, onProgress: (q) => { const bar = $("#lc-result .progress div"); if (bar) bar.style.width = `${q * 100}%`; } });
    const b = res.best;
    const flat = refine(t, f, b);
    state.lcResult = b;

    const pw = thin(res.periods, res.power, 4000);
    plot($("#lc-power"), [{ x: pw.x, y: pw.y, type: "line", color: "#7c8cff" }], { xlabel: "period (d)", ylabel: "BLS power", vline: b.period, ymin: 0 });

    const ph = [], fy = [];
    const win = Math.min(0.5, (3 * b.duration) / b.period);
    for (let i = 0; i < flat.t.length; i++) {
      const p = foldPhase(flat.t[i], b.t0, b.period);
      if (Math.abs(p) < win) { ph.push(p * b.period * 24); fy.push((flat.f[i] - 1) * 1e6); }
    }
    // binned fold for readability
    const nb = 80, bx = [], byy = [];
    const lim = win * b.period * 24;
    for (let k = 0; k < nb; k++) {
      const lo = -lim + (2 * lim * k) / nb, hi = lo + (2 * lim) / nb;
      const sel = fy.filter((_, i) => ph[i] >= lo && ph[i] < hi);
      if (sel.length) { bx.push((lo + hi) / 2); byy.push(sel.reduce((a, v) => a + v, 0) / sel.length); }
    }
    const tf = thin(ph, fy, 8000);
    plot($("#lc-fold"), [{ x: tf.x, y: tf.y, color: "#98a2bd", alpha: 0.35 }, { x: bx, y: byy, type: "line", color: "#f0b450", width: 2 }],
      { xlabel: "hours from mid-transit", ylabel: "Δflux (ppm)", robustY: true });

    const depthPpm = b.depth * 1e6;
    const durH = b.duration * 24;
    $("#lc-result").innerHTML = `
      <div class="stats">
        <div class="stat"><div class="k">Period</div><div class="v">${b.period.toFixed(5)} d</div></div>
        <div class="stat"><div class="k">Epoch (mid-transit)</div><div class="v">${b.t0.toFixed(4)}</div></div>
        <div class="stat"><div class="k">Duration</div><div class="v">${durH.toFixed(2)} h</div></div>
        <div class="stat"><div class="k">Depth</div><div class="v">${depthPpm.toFixed(0)} ppm</div></div>
        <div class="stat"><div class="k">SNR</div><div class="v">${b.snr.toFixed(1)}</div></div>
        <div class="stat"><div class="k">Transits in data</div><div class="v">${b.ntransits}</div></div>
      </div>
      ${b.snr < 7.1 ? `<p class="mismatch small">SNR is below 7.1, the usual detection threshold. This may be noise.</p>` : ""}
      ${b.capped ? `<p class="muted small">Long baseline: the period grid was capped at 30,000 trial periods. Narrow the period range for finer resolution.</p>` : ""}
      <p class="muted small">Planet radius estimate: R<sub>p</sub> ≈ ${(Math.sqrt(Math.max(b.depth, 0)) * 109.1).toFixed(2)} R⊕ × (R★ / R☉).</p>
      <button id="lc-send" class="primary">Send period, duration and depth to the ${esc(cfg().label)} predictor</button>`;
    $("#lc-send").onclick = sendLCToPredict;
  } catch (e) {
    $("#lc-result").innerHTML = `<p class="mismatch">${esc(e.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
}

function sendLCToPredict() {
  const b = state.lcResult;
  if (!b) return;
  const cur = Object.fromEntries(cfg().features.map((f, i) => [f, readForm()[i]]));
  const ppm = b.depth * 1e6, hrs = b.duration * 24;
  const set = {
    kepler: { koi_period: b.period, koi_duration: hrs, koi_depth: ppm, koi_model_snr: b.snr },
    k2: { pl_orbper: b.period, pl_trandur: hrs, pl_trandep: ppm / 1e4 },
    tess: { pl_orbper: b.period, pl_trandurh: hrs, pl_trandep: ppm },
  }[state.mission];
  for (const k in set) set[k] = +set[k].toPrecision(6);
  switchTab("predict");
  setSource(null);
  $("#predict-source").textContent = "Period, duration and depth filled in from the light curve search.";
  fillValues({ ...cur, ...set });
}

// ---------------------------------------------------------------------------
// Models tab
// ---------------------------------------------------------------------------
function renderModels() {
  const c = cfg();
  const names = { xgboost: "XGBoost", lightgbm: "LightGBM" };
  $("#models-view").innerHTML = `<div class="models-grid">${Object.entries(c.models).map(([n, m]) => {
    const imp = m.importance.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 10);
    const cm = m.metrics.confusion;
    const k = c.classes.length;
    const rowSums = cm.map((r) => r.reduce((a, b) => a + b, 0));
    return `<div class="card">
      <h2>${c.label} · ${names[n]}</h2>
      <div class="stats">
        <div class="stat"><div class="k">Accuracy</div><div class="v">${pct(m.metrics.accuracy)}</div></div>
        <div class="stat"><div class="k">Macro F1</div><div class="v">${m.metrics.macro_f1.toFixed(3)}</div></div>
        <div class="stat"><div class="k">Macro ROC-AUC</div><div class="v">${m.metrics.macro_auc.toFixed(3)}</div></div>
      </div>
      <p class="muted small">Held-out test set of ${m.metrics.test_size.toLocaleString()} objects.</p>
      <h3>Confusion matrix (rows = archive, columns = predicted)</h3>
      <div class="cm" style="grid-template-columns: 8rem repeat(${k}, 1fr)">
        <div class="h"></div>${c.classes.map((cl) => `<div class="h">${esc(cl)}</div>`).join("")}
        ${cm.map((row, i) => `<div class="h" style="text-align:right">${esc(c.classes[i])}</div>${row.map((v, j) => {
          const a = rowSums[i] ? v / rowSums[i] : 0;
          return `<div style="background:rgba(124,140,255,${(0.08 + a * 0.8).toFixed(2)})" title="${pct(a)} of row">${v}</div>`;
        }).join("")}`).join("")}
      </div>
      <h3>Feature importance (gain)</h3>
      <div class="bars">${imp.map(([v, i]) => bar(labelOf(c.features[i]), v / imp[0][0], pct(v))).join("")}</div>
    </div>`;
  }).join("")}</div>`;
}

// ---------------------------------------------------------------------------
// Tabs / mission switching
// ---------------------------------------------------------------------------
function switchTab(tab) {
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${tab}`));
  history.replaceState(null, "", `#${state.mission}/${tab}`);
  if (tab === "lookup") renderLookup().catch((e) => showStatus(e.message));
  if (tab === "models") renderModels();
  if (tab === "lightcurve" && state.lc) setTimeout(() => loadLCPlotsOnly(), 0);
}

function loadLCPlotsOnly() {
  const th = thin(state.lc.t, state.lc.f);
  if (!state.lcResult) plot($("#lc-raw"), [{ x: th.x, y: th.y, color: "#98a2bd" }], { xlabel: "time (d)", ylabel: "flux", robustY: true });
}

function currentTab() {
  return $(".tabs button.active").dataset.tab;
}

function switchMission(m) {
  state.mission = m;
  $$(".mission-switch button").forEach((b) => {
    b.classList.toggle("active", b.dataset.mission === m);
    b.setAttribute("aria-checked", String(b.dataset.mission === m));
  });
  lookupFilter = "ALL";
  state.batch = null;
  $("#batch-download").disabled = true;
  $("#batch-summary").innerHTML = "";
  $("#batch-results").innerHTML = "";
  setSource(null);
  buildForm();
  switchTab(currentTab());
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
async function init() {
  try {
    state.manifest = await fetchJSON("models/manifest.json");
  } catch (e) {
    showStatus(`Could not load model manifest (${e.message}). If you opened index.html directly from disk, serve the folder instead: python -m http.server -d web`);
    return;
  }

  $$(".mission-switch button").forEach((b) => b.onclick = () => switchMission(b.dataset.mission));
  $$(".tabs button").forEach((b) => b.onclick = () => switchTab(b.dataset.tab));
  $("#model-select").onchange = () => runPredict();
  $("#fill-median").onclick = () => setSource(null) || fillValues(Object.fromEntries(cfg().features.map((f) => [f, cfg().stats[f].median])));
  $("#fill-random").onclick = () => fillRandom().catch((e) => showStatus(e.message));

  let searchTimer;
  $("#lookup-input").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => renderLookup(), 150); };

  $("#batch-file").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const rows = parseCSV(await file.text());
    if (rows.length < 2) { $("#batch-summary").innerHTML = `<p class="mismatch">The file needs a header row and at least one data row.</p>`; return; }
    await runBatch(rows[0], rows.slice(1), file.name);
    e.target.value = "";
  };
  $("#batch-template").onclick = () => {
    const c = cfg();
    download(`exodetect_${state.mission}_template.csv`,
      ["object_id", ...c.features].join(",") + "\n" + ["example", ...c.features.map((f) => c.stats[f].median ?? "")].join(",") + "\n");
  };
  $("#batch-sample").onclick = async () => {
    const data = await getObjects(state.mission);
    const sample = [...data.rows].sort(() => Math.random() - 0.5).slice(0, 200);
    await runBatch(data.columns, sample.map((r) => r.map((v) => (v === null ? "" : String(v)))), "archive sample");
  };
  $("#batch-download").onclick = downloadBatch;

  $("#lc-file").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try { loadLC(parseLightCurve(await file.text()), file.name); }
    catch (err) { $("#lc-info").innerHTML = `<span class="mismatch">${esc(err.message)}</span>`; }
    e.target.value = "";
  };
  $("#lc-demo").onclick = () => { $("#lc-pmax").value = 13; loadLC(demoLightCurve(), "Demo (synthetic planet, P = 3.853 d, depth 1600 ppm, 2.6 h)"); };
  $("#lc-run").onclick = runLC;

  const [m, tab] = location.hash.replace("#", "").split("/");
  if (state.manifest[m]) state.mission = m;
  switchMission(state.mission);
  if (tab && $(`#tab-${tab}`)) switchTab(tab);
}

init();

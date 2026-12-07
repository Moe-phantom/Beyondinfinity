// Tree-ensemble inference in plain JS for models exported by scripts/build_web_models.py.
// Works in the browser (ES module) and in Node (used by tests/test_web_models.mjs).

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

const isMissing = (v) => v === null || v === undefined || Number.isNaN(v);

// XGBoost: go left when float32(x) < threshold; missing values follow default_left.
function xgbLeaf(tree, x) {
  let i = 0;
  while (tree.l[i] !== -1) {
    const v = x[tree.f[i]];
    if (isMissing(v)) i = tree.d[i] ? tree.l[i] : tree.r[i];
    else i = Math.fround(v) < tree.t[i] ? tree.l[i] : tree.r[i];
  }
  return tree.t[i];
}

// LightGBM numerical split: x <= threshold goes left.
// missing type m: 0 = None (NaN treated as 0), 1 = Zero (0/NaN -> default), 2 = NaN (NaN -> default).
function lgbLeaf(tree, x) {
  let i = 0;
  while (tree.f[i] !== -1) {
    let v = x[tree.f[i]];
    const m = tree.m[i];
    const missing = isMissing(v);
    let goLeft;
    if (m === 2 && missing) goLeft = tree.d[i] === 1;
    else if (m === 1 && (missing || Math.abs(v) <= 1e-35)) goLeft = tree.d[i] === 1;
    else {
      if (missing) v = 0;
      goLeft = v <= tree.t[i];
    }
    i = goLeft ? tree.l[i] : tree.r[i];
  }
  return tree.v[i];
}

/** Return class probabilities for one feature vector (array, null/NaN = missing). */
export function predictProba(model, x) {
  const k = model.num_class;
  const z = new Array(k).fill(0);
  if (model.type === "xgboost") {
    if (!model._f32) {
      // Thresholds are stored as their shortest decimal; XGBoost compares in float32 and
      // splits sit exactly on data values, so restore the exact float32 numbers.
      model.trees.forEach((t) => { t.t = Float32Array.from(t.t); });
      model._f32 = true;
    }
    for (let c = 0; c < k; c++) z[c] = model.base_score;
    model.trees.forEach((t, j) => { z[model.tree_class[j]] += xgbLeaf(t, x); });
  } else {
    model.trees.forEach((t, j) => { z[j % k] += lgbLeaf(t, x); });
  }
  return softmax(z);
}

/**
 * Local sensitivity: change in the top-class probability when each provided value is
 * replaced by a typical value (the archive median). Positive = this value supports the
 * predicted class; negative = it argues against it.
 */
export function sensitivity(model, x, baseline) {
  const base = predictProba(model, x);
  const top = base.indexOf(Math.max(...base));
  return x.map((v, i) => {
    if (isMissing(v) || baseline[i] === null || v === baseline[i]) return 0;
    const x2 = x.slice();
    x2[i] = baseline[i];
    return base[top] - predictProba(model, x2)[top];
  });
}

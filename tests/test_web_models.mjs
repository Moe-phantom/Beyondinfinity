// Checks that the browser inference (web/js/models.js) matches Python predict_proba.
// Run: node tests/test_web_models.mjs   (after python scripts/build_web_models.py)
import { readFileSync } from "node:fs";
import { predictProba } from "../web/js/models.js";

const root = new URL("..", import.meta.url);
const checks = JSON.parse(readFileSync(new URL("tests/web_model_checks.json", root)));
let failures = 0;

for (const [mission, c] of Object.entries(checks)) {
  for (const name of ["xgboost", "lightgbm"]) {
    const model = JSON.parse(readFileSync(new URL(`web/models/${mission}_${name}.json`, root)));
    let maxErr = 0, argmaxMismatch = 0;
    c.X.forEach((x, i) => {
      const p = predictProba(model, x);
      const ref = c[name][i];
      p.forEach((v, k) => { maxErr = Math.max(maxErr, Math.abs(v - ref[k])); });
      if (p.indexOf(Math.max(...p)) !== ref.indexOf(Math.max(...ref))) argmaxMismatch++;
    });
    const ok = maxErr < 1e-4 && argmaxMismatch === 0;
    if (!ok) failures++;
    console.log(`${ok ? "PASS" : "FAIL"} ${mission}/${name}: ${c.X.length} rows, max |dp| = ${maxErr.toExponential(2)}, class mismatches = ${argmaxMismatch}`);
  }
}
process.exit(failures ? 1 : 0);

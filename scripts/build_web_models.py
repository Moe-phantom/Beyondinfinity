"""Build everything the static website (web/) needs.

- Kepler: retrains XGBoost + LightGBM with the notebook's 13 KOI features,
  downsampling and hyperparameters on the current archive data.
- K2 and TESS: the notebook models were trained on StandardScaler output, but the
  scalers were never saved, so they can't be used on real inputs. This script
  retrains XGBoost + LightGBM on a small set of physical features. Tree models
  need no scaling and handle missing values (NaN) natively.
- Each model is exported as compact JSON trees that web/js/models.js evaluates
  in the browser, along with metrics, feature importances and a lookup table of
  archive objects.

Run from the repo root:
    python scripts/build_web_models.py
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_MODELS = ROOT / "web" / "models"
OUT_DATA = ROOT / "web" / "data"
RS = 42

MISSIONS = {
    "kepler": {
        "label": "Kepler",
        "features": [
            "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
            "koi_period", "koi_depth", "koi_duration", "koi_model_snr",
            "koi_prad", "koi_srad", "koi_impact", "koi_steff", "koi_slogg",
        ],
        # label encoding used by the notebook: 0=FP, 1=CANDIDATE, 2=CONFIRMED
        "classes": ["FALSE POSITIVE", "CANDIDATE", "CONFIRMED"],
    },
    "k2": {
        "label": "K2",
        "features": [
            "pl_orbper", "pl_trandur", "pl_trandep", "pl_rade", "pl_ratror",
            "pl_ratdor", "pl_imppar", "st_teff", "st_logg", "st_rad", "st_mass",
            "st_met", "sy_kepmag", "sy_dist",
        ],
        "classes": ["FALSE POSITIVE", "CANDIDATE", "CONFIRMED"],
    },
    "tess": {
        "label": "TESS",
        "features": [
            "pl_orbper", "pl_trandurh", "pl_trandep", "pl_rade", "pl_insol",
            "pl_eqt", "st_tmag", "st_teff", "st_logg", "st_rad", "st_dist",
        ],
        # coarse classes as in the TESS notebook: FP+FA / PC / CP+KP
        "classes": ["NOT PLANET", "CANDIDATE", "PLANET"],
    },
}


# ---------------------------------------------------------------------------
# Tree export
# ---------------------------------------------------------------------------
def r(x: float) -> float:
    """Round thresholds/leaf values for smaller JSON without changing decisions."""
    return float(np.format_float_positional(np.float32(x), unique=True, trim="-"))


def export_xgb(model) -> dict:
    """XGBoost trees as flat arrays. Decision: fround(x) < thr -> left; NaN -> default."""
    booster = model.get_booster()
    raw = json.loads(booster.save_raw("json"))
    learner = raw["learner"]
    gb = learner["gradient_booster"]["model"]
    trees = []
    for t in gb["trees"]:
        left, right = t["left_children"], t["right_children"]
        cond, feat, dleft = t["split_conditions"], t["split_indices"], t["default_left"]
        trees.append({
            "l": left, "r": right, "f": feat,
            "t": [r(c) for c in cond],  # threshold for splits, value for leaves
            "d": [int(x) for x in dleft],
        })
    return {
        "type": "xgboost",
        "num_class": int(learner["learner_model_param"]["num_class"]),
        "base_score": float(learner["learner_model_param"]["base_score"]),
        "tree_class": gb["tree_info"],
        "trees": trees,
    }


def export_lgb(model) -> dict:
    """LightGBM trees flattened. Decision: x <= thr -> left, with LightGBM missing rules."""
    dump = model.booster_.dump_model()
    num_class = dump["num_class"]
    trees = []
    for info in dump["tree_info"]:
        nodes = {"f": [], "t": [], "l": [], "r": [], "d": [], "m": [], "v": []}

        def walk(node):
            i = len(nodes["f"])
            for k in nodes:
                nodes[k].append(0)
            if "leaf_value" in node or "split_feature" not in node:
                nodes["f"][i] = -1
                nodes["v"][i] = r(node.get("leaf_value", 0.0))
                return i
            assert node["decision_type"] == "<=", node["decision_type"]
            nodes["f"][i] = node["split_feature"]
            nodes["t"][i] = float(node["threshold"])
            nodes["d"][i] = int(node["default_left"])
            nodes["m"][i] = {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
            nodes["l"][i] = walk(node["left_child"])
            nodes["r"][i] = walk(node["right_child"])
            return i

        walk(info["tree_structure"])
        trees.append(nodes)
    return {"type": "lightgbm", "num_class": num_class, "trees": trees}


def importances(model, features) -> list:
    if isinstance(model, XGBClassifier):
        score = model.get_booster().get_score(importance_type="gain")
        names = model.get_booster().feature_names
        vals = [score.get(n if names else f"f{i}", 0.0) for i, n in enumerate(names or features)]
    else:
        vals = model.booster_.feature_importance(importance_type="gain").tolist()
    total = sum(vals) or 1.0
    return [round(v / total, 4) for v in vals]


def metrics(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)
    pred = proba.argmax(1)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "macro_auc": round(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"), 4),
        "confusion": confusion_matrix(y_test, pred).tolist(),
        "test_size": int(len(y_test)),
    }


# ---------------------------------------------------------------------------
# Missions
# ---------------------------------------------------------------------------
def kepler():
    cfg = MISSIONS["kepler"]
    df = pd.read_csv(DATA / "cumulative.csv", low_memory=False)
    full = df.copy()
    # replicate notebooks/kepler_training.ipynb exactly
    fp = df[df.koi_disposition == "FALSE POSITIVE"].sample(n=3800, random_state=RS)
    df = pd.concat([fp, df[df.koi_disposition == "CONFIRMED"], df[df.koi_disposition == "CANDIDATE"]])
    y = df.koi_disposition.map({"CONFIRMED": 2, "CANDIDATE": 1, "FALSE POSITIVE": 0})
    X = df[cfg["features"]]
    X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.3, random_state=RS, stratify=y)

    # Same hyperparameters as the notebook, retrained on the current archive data so the
    # test split is genuinely unseen (the archive has updated dispositions since 2025).
    # Missing values are left as NaN for the trees to route, instead of median-filling.
    models = {
        "xgboost": XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                                 random_state=RS).fit(X_tr, y_tr),
        "lightgbm": lgb.LGBMClassifier(n_estimators=500, boosting_type="dart", learning_rate=0.05,
                                       num_leaves=31, objective="multiclass", num_class=3,
                                       random_state=RS, verbose=-1).fit(X_tr, y_tr),
    }
    lookup = full.assign(
        id=full.kepoi_name,
        name=full.kepler_name.fillna(""),
        disposition=full.koi_disposition,
    )
    return cfg, models, X_test, y_test, lookup


def k2():
    cfg = MISSIONS["k2"]
    df = pd.read_csv(DATA / "k2_epic.csv", low_memory=False)
    df = df[(df.default_flag == 1) & df.disposition.isin(cfg["classes"])]
    y = df.disposition.map({c: i for i, c in enumerate(cfg["classes"])})
    X = df[cfg["features"]]
    X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.25, random_state=RS, stratify=y)
    w = y_tr.map(len(y_tr) / (3 * y_tr.value_counts()))  # balance the small FP class
    models = {
        "xgboost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                                 random_state=RS).fit(X_tr, y_tr, sample_weight=w),
        "lightgbm": lgb.LGBMClassifier(n_estimators=300, max_depth=6, num_leaves=31,
                                       learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=RS,
                                       verbose=-1).fit(X_tr, y_tr, sample_weight=w),
    }
    lookup = df.assign(id=df.pl_name, name=df.hostname, disposition=df.disposition)
    return cfg, models, X_test, y_test, lookup


def tess():
    cfg = MISSIONS["tess"]
    df = pd.read_csv(DATA / "tess_toi.csv", low_memory=False)
    coarse = {"FP": 0, "FA": 0, "PC": 1, "CP": 2, "KP": 2}
    df = df[df.tfopwg_disp.isin(coarse)]
    y = df.tfopwg_disp.map(coarse)
    X = df[cfg["features"]]
    X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
    w = y_tr.map(len(y_tr) / (3 * y_tr.value_counts()))
    models = {
        "xgboost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                                 random_state=RS).fit(X_tr, y_tr, sample_weight=w),
        "lightgbm": lgb.LGBMClassifier(n_estimators=400, max_depth=7, num_leaves=48,
                                       learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=RS,
                                       verbose=-1).fit(X_tr, y_tr, sample_weight=w),
    }
    lookup = df.assign(
        id="TOI-" + df.toi.astype(str),
        name="TIC " + df.tid.astype(str),
        disposition=df.tfopwg_disp,
    )
    return cfg, models, X_test, y_test, lookup


def clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.floating, float)):
        return float(f"{v:.6g}")
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def main():
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    checks = {}
    for key, fn in [("kepler", kepler), ("k2", k2), ("tess", tess)]:
        cfg, models, X_test, y_test, lookup = fn()
        entry = {"label": cfg["label"], "features": cfg["features"],
                 "classes": cfg["classes"], "models": {}}
        for name, model in models.items():
            exported = export_xgb(model) if name == "xgboost" else export_lgb(model)
            path = OUT_MODELS / f"{key}_{name}.json"
            path.write_text(json.dumps(exported, separators=(",", ":")))
            entry["models"][name] = {
                "file": f"models/{key}_{name}.json",
                "metrics": metrics(model, X_test, y_test),
                "importance": importances(model, cfg["features"]),
            }
            print(f"{key:7s} {name:9s} {entry['models'][name]['metrics']['accuracy']:.3f} acc  "
                  f"{path.stat().st_size / 1e6:.2f} MB")

        # rows used by tests/test_web_models.mjs to check JS == Python
        # (predict on the same rounded values the site sees in data/*_objects.json)
        sample = pd.concat([lookup.head(150), lookup.sample(150, random_state=RS)])
        X_chk = [[clean(v) for v in row] for row in sample[cfg["features"]].astype(float).values.tolist()]
        X_chk_df = pd.DataFrame(X_chk, columns=cfg["features"], dtype=float)
        checks[key] = {
            "X": X_chk,
            **{name: m.predict_proba(X_chk_df).round(7).tolist() for name, m in models.items()},
        }

        rows = [[clean(v) for v in row] for row in
                lookup[["id", "name", "disposition"] + cfg["features"]].values.tolist()]
        (OUT_DATA / f"{key}_objects.json").write_text(json.dumps(
            {"columns": ["id", "name", "disposition"] + cfg["features"], "rows": rows},
            separators=(",", ":")))
        entry["objects"] = f"data/{key}_objects.json"
        entry["object_count"] = len(rows)
        feats = lookup[cfg["features"]].astype(float)
        entry["stats"] = {
            f: {"median": clean(feats[f].median()), "p01": clean(feats[f].quantile(0.01)),
                "p99": clean(feats[f].quantile(0.99))}
            for f in cfg["features"]
        }
        manifest[key] = entry

    (OUT_MODELS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (ROOT / "tests" / "web_model_checks.json").write_text(json.dumps(checks))
    print("Wrote web/models/manifest.json")


if __name__ == "__main__":
    main()

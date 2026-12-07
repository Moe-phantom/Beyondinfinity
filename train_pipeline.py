"""Train a Kepler KOI classifier (CONFIRMED / CANDIDATE / FALSE POSITIVE).

This is the training procedure from notebooks/kepler_training.ipynb as a script:
downsample the FALSE POSITIVE majority class, median-impute the 13 KOI
features, do a stratified 70/30 split, fit the chosen model, print metrics and
save it with joblib.

Example:
    python train_pipeline.py --data data/cumulative.csv --model xgboost \
        --downsample 1000 --output my_model
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    "koi_period", "koi_depth", "koi_duration", "koi_model_snr",
    "koi_prad", "koi_srad", "koi_impact", "koi_steff", "koi_slogg",
]
LABEL_MAP = {"FALSE POSITIVE": 0, "CANDIDATE": 1, "CONFIRMED": 2}
RANDOM_STATE = 42


def load_data(path: Path, downsample: int | None) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, comment="#", on_bad_lines="skip", low_memory=False)
    df = df[df["koi_disposition"].isin(LABEL_MAP)]

    if downsample:
        fp = df[df["koi_disposition"] == "FALSE POSITIVE"]
        if downsample < len(fp):
            fp = fp.sample(n=downsample, random_state=RANDOM_STATE)
        df = pd.concat([fp, df[df["koi_disposition"] != "FALSE POSITIVE"]])

    print("Class distribution:\n", df["koi_disposition"].value_counts(), "\n", sep="")
    X = df[FEATURES]
    X = X.fillna(X.median())
    y = df["koi_disposition"].map(LABEL_MAP)
    return X, y


def build_model(name: str):
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
            random_state=RANDOM_STATE,
        )
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=500, boosting_type="dart", learning_rate=0.05,
            num_leaves=31, objective="multiclass", num_class=3,
            random_state=RANDOM_STATE, verbose=-1,
        )
    if name == "mlp":
        # The scaler is saved together with the MLP so predictions get the same scaling.
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                          solver="adam", max_iter=300, random_state=RANDOM_STATE),
        )
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/cumulative.csv"),
                        help="Kepler cumulative KOI CSV (default: data/cumulative.csv)")
    parser.add_argument("--model", choices=["xgboost", "lightgbm", "mlp"], default="xgboost")
    parser.add_argument("--downsample", type=int, default=3800,
                        help="Number of FALSE POSITIVE rows to keep (0 = keep all; default: 3800)")
    parser.add_argument("--output", default=None,
                        help="Output name; saved as models/<output>.pkl (default: <model>_model)")
    args = parser.parse_args()

    X, y = load_data(args.data, args.downsample)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )

    model = build_model(args.model)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    print(classification_report(y_test, y_pred, target_names=list(LABEL_MAP)))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Macro AUC (OvR):", round(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"), 4))

    out = Path("models") / f"{args.output or args.model + '_model'}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

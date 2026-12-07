"""Smoke tests: the files the README documents exist and the models load."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# (path, expected number of input features)
MODEL_FILES = [
    ("xgboost_model.pkl", 13),               # Kepler
    ("lightgbm_model.pkl", 13),              # Kepler
    ("kmodel/xgboost_model.pkl", 57),        # K2
    ("kmodel/lightgbm_model.pkl", 57),       # K2
    ("kmodel/random_forest_model.pkl", 57),  # K2
    ("tess/xgb_coarse_model.pkl", 23),       # TESS
    ("tess/lgb_coarse_model.pkl", 23),       # TESS
]


@pytest.mark.parametrize("rel_path,n_features", MODEL_FILES)
def test_model_loads(rel_path, n_features):
    model = joblib.load(MODELS / rel_path)
    assert model.n_features_in_ == n_features


@pytest.mark.parametrize("name,label_col", [
    ("cumulative.csv", "koi_disposition"),
    ("k2_epic.csv", "disposition"),
    ("tess_toi.csv", "tfopwg_disp"),
])
def test_dataset_present(name, label_col):
    df = pd.read_csv(ROOT / "data" / name, nrows=5, low_memory=False)
    assert label_col in df.columns


@pytest.mark.parametrize("rel_path", [
    "README.md", "LICENSE", "requirements.txt", "train_pipeline.py", "web/index.html",
    "notebooks/kepler_training.ipynb", "notebooks/k2_training.ipynb",
    "notebooks/tess_training.ipynb",
])
def test_documented_file_exists(rel_path):
    assert (ROOT / rel_path).exists()

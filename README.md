# 🪐 ExoDetect AI

**Team BeyondInfinity · NASA Space Apps Challenge 2025** ([Exoplanet Detection](https://www.spaceappschallenge.org/nasa-space-apps-2025/challenges/exoplanet-detection/) challenge)

ExoDetect AI uses machine learning trained on NASA Exoplanet Archive data to classify transit signals from the Kepler, K2 and TESS missions as confirmed planets, candidates or false positives.

### 🌐 Live website: **https://moe-phantom.github.io/Beyondinfinity/**

The models run entirely in your browser, so there's no server and nothing you enter or upload is sent anywhere.

---

## Features

| Tab | What it does |
|-----|--------------|
| **Predict** | Enter signal parameters and get class probabilities from XGBoost, LightGBM or their average. Out-of-range values are flagged, and a "drivers" panel shows which values pushed the result. |
| **Look up an object** | Search the archive catalogs (e.g. `K00752.01`, `K2-18 b`, `TOI-700.01`) and compare the model with the official disposition. |
| **Batch CSV** | Upload a CSV (columns matched by name) and download predictions with class probabilities. |
| **Light curve** | Upload a time/flux CSV (e.g. `lc.normalize().to_csv()` from lightkurve). It detrends the data, runs a Box Least Squares search and phase-folds the light curve, then sends period, duration and depth to Predict. |
| **Models** | Accuracy, F1, ROC-AUC, confusion matrices and feature importance for each model. |

## Models

| Mission | Features | Classes | XGBoost | LightGBM |
|---------|----------|---------|---------|----------|
| Kepler | 13 KOI parameters, incl. pipeline false-positive flags | Confirmed / Candidate / False positive | 91.5% | 91.6% |
| K2 | 14 transit, planet and stellar parameters | Confirmed / Candidate / False positive | 90.2% | 89.3% |
| TESS | 11 TOI parameters | Planet / Candidate / Not planet | 70.0% | 71.0% |

Accuracy is measured on held-out test sets. `scripts/build_web_models.py` trains the models and exports them as JSON trees, which `web/js/models.js` evaluates in the browser. `tests/test_web_models.mjs` checks that the browser predictions match Python's.

## Project structure

```
Beyondinfinity/
├── web/                        # Website (deployed to GitHub Pages)
│   ├── index.html, css/, js/   # UI, in-browser model inference, BLS search, charts
│   ├── models/                 # Exported JSON models + manifest (metrics, feature stats)
│   └── data/                   # Archive objects for the lookup tab
├── scripts/build_web_models.py # Train + export the website models
├── train_pipeline.py           # Kepler training CLI
├── notebooks/                  # Hackathon training notebooks (Kepler, K2, TESS)
├── models/                     # Hackathon models (Kepler in root, K2 in kmodel/, TESS in tess/)
├── data/                       # Kepler, K2 and TESS catalogs (NASA Exoplanet Archive)
├── experiments/leo_vetter_app.py  # LEO-vetter TIC analysis (Streamlit)
├── tests/
├── LEO-vetter/, transit-diffImage/  # Submodules
└── .github/workflows/deploy-web.yml # Auto-deploys web/ on push to main
```

## Getting started

```bash
git clone --recursive https://github.com/Moe-phantom/Beyondinfinity.git
cd Beyondinfinity

# Website: serve the folder and open http://localhost:8000
python -m http.server -d web 8000

# Python environment (training, tests, LEO-vetter); needs Python 3.10+
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Rebuild the website models** after changing data or training code:

```bash
python scripts/build_web_models.py
node tests/test_web_models.mjs
pytest tests/
```

Pushing changes under `web/` to `main` deploys the site automatically.

**Train a Kepler model from the command line:**

```bash
python train_pipeline.py --data data/cumulative.csv --model xgboost --downsample 1000 --output my_model
# --model: xgboost | lightgbm | mlp   → saved to models/my_model.pkl
```

**LEO-vetter TIC analysis** (odd/even, secondary eclipse, centroid diagnostics):

```bash
streamlit run experiments/leo_vetter_app.py
```

**Refresh the datasets:**

```bash
wget -O data/cumulative.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv"
wget -O data/k2_epic.csv    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+k2pandc&format=csv"
wget -O data/tess_toi.csv   "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+toi&format=csv"
```

## Limitations

- This is a research aid from a 24-hour hackathon. A model score doesn't replace follow-up vetting.
- The Kepler models lean heavily on the Kepler pipeline's false-positive flags.
- TESS is the hardest mission (~70% accuracy), because many TOIs are still unresolved candidates.
- The website's light curve tool runs a BLS search only. Full vetting diagnostics need LEO-vetter (`experiments/`).

Contributions are welcome: open an issue or a pull request.

## Team

- **Mohamed Alwathiq**: [github.com/Moe-phantom](https://github.com/Moe-phantom) · maaabkiron@gmail.com
- **Rafaa Ali Abdalla**

## Acknowledgments

NASA Exoplanet Science Institute and the Kepler, K2 and TESS science teams for the data · Michelle Kunimoto for [LEO-vetter](https://github.com/mkunimoto/LEO-vetter) (Kunimoto et al. 2022) · the [Lightkurve](https://docs.lightkurve.org/) collaboration · NASA Space Apps Challenge organizers.

## License

MIT, see [LICENSE](LICENSE). The datasets are NASA public domain.

---

*"The cosmos is within us. We are made of star-stuff." – Carl Sagan*

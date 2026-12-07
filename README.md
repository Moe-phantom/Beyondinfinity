# 🪐 ExoDetect AI

**Team BeyondInfinity**  
*NASA Space Apps Challenge 2025*

---

## 🌟 Project Overview

ExoDetect AI is a comprehensive machine learning pipeline for automated exoplanet detection and validation across NASA's Kepler, K2, and TESS missions. Our system combines state-of-the-art ML models with professional astronomical vetting tools to classify transit signals as confirmed planets, candidates, or false positives.

**Note**: This is a hackathon project with known bugs and limitations. Contributions are welcome from anyone interested in improving exoplanet detection tools!

### Challenge
[Exoplanet Detection](https://www.spaceappschallenge.org/nasa-space-apps-2025/challenges/exoplanet-detection/) - Create an AI/ML model trained on NASA's open-source exoplanet datasets with a web interface for user interaction.

### 🌐 Live website
**https://moe-phantom.github.io/Beyondinfinity/**

The site runs entirely in your browser (no server, nothing uploaded), so it loads fast and doesn't go to sleep the way the old Streamlit app did.

---

## 🎯 Key Features

- **Multi-Mission Support**: Models trained on Kepler, K2, and TESS datasets
- **Ensemble ML Approach**: XGBoost, LightGBM, MLP, Random Forest
- **Professional Validation**: Integration with LEO-vetter for automated signal vetting
- **Interactive Website**: Static site on GitHub Pages; the models run in the browser
- **Archive Lookup**: Search any Kepler KOI, K2 candidate or TESS TOI and compare the model with its archive disposition
- **Batch CSV**: Classify thousands of rows in the browser and download the results with class probabilities
- **Light Curve Analysis**: Upload a light curve for detrending, a Box Least Squares periodogram and phase folding, then send the transit to the classifier
- **Complete Pipeline**: From TIC number input to classification with confidence scores (Python / LEO-vetter, see `experiments/`)

---

## 📊 Model Performance

These are the results from the hackathon notebooks (October 2025 archive data). The models behind the live website were retrained on the current archive data; their held-out scores are in [Website models](#website-models).

### Kepler Mission (9,564 samples)
- **XGBoost**: 91% accuracy, 0.981 macro AUC
- **LightGBM**: 93% accuracy, 90% precision
- **MLP Neural Network**: 90% accuracy, 0.972 macro AUC
- **Random Forest**: 90% OOB score
- **3-class problem**: CONFIRMED, CANDIDATE, FALSE POSITIVE

### K2 Mission (4,585 samples)
- **XGBoost**: 92.5% accuracy, 0.923 F1-score
- **LightGBM**: 92.8% accuracy, 0.927 F1-score
- **3-class problem**: CONFIRMED, CANDIDATE, FALSE POSITIVE

### TESS Mission (4,960 samples)
- **XGBoost**: 76% accuracy (challenging 3-class problem)
- **LightGBM**: 75% accuracy
- **TabPFN**: Experimental approach for small datasets

---

## 🚀 Our Journey


**Research & Planning**
- Explored NASA Exoplanet Archive datasets (Kepler, K2, TESS)
- Studied the transit method and common false positive types
- Discovered LEO-vetter tool for professional signal validation
- Identified class imbalance as primary challenge (1:50+ ratios)

**Data Processing & EDA**
- Downloaded cumulative Kepler catalog (9,564 KOIs)
- Downloaded K2 EPIC catalog (4,585 candidates)
- Accessed TESS TOI catalog via astroquery (4,960 objects)
- Analyzed feature distributions and missing value patterns
- Implemented robust preprocessing pipeline

**Model Development**
- Trained initial models with severe class imbalance
- Experimented with undersampling, oversampling (SMOTE)
- Optimized hyperparameters for each mission/model combination
- Discovered TabPFN effectiveness on TESS data
- Achieved breakthrough with coarse-grained models

**LEO-Vetter Integration**
- Resolved `rho` (stellar density) calculation bug
- Integrated lightkurve for TESS light curve fetching
- Connected astroquery for TIC catalog queries
- Implemented complete TIC → classification pipeline
- Generated diagnostic plots (periodograms, phase-folded curves)

**Web Application Development**
- Built Streamlit interface with 5 main pages
- Implemented 13-feature prediction system
- Added batch processing capabilities
- Created model comparison dashboard
- Debugged file path issues for deployment

**Final Polish & Documentation**
- Wrote comprehensive README
- Created demo script for judges
- Tested end-to-end workflows
- Prepared presentation materials

---

## 🛠️ Technical Architecture

### Machine Learning Pipeline

```
Raw Data (CSV)
    ↓
Preprocessing
  - Missing value imputation (median strategy)
  - Feature scaling (StandardScaler/RobustScaler)
  - Class balancing (undersampling/SMOTE)
    ↓
Model Training
  - XGBoost (gradient boosting)
  - LightGBM (fast gradient boosting)
  - MLP (neural network)
  - Random Forest (ensemble)
  - TabPFN (transformer-based, TESS)
    ↓
Validation
  - Stratified K-fold cross-validation
  - Balanced accuracy, precision, recall, F1
  - ROC-AUC for multi-class
    ↓
Deployment (joblib serialization)
```

### LEO-Vetter Integration

```
TIC Number Input
    ↓
Light Curve Fetching (lightkurve + MAST)
    ↓
Preprocessing
  - Remove NaNs and bad quality flags
  - Detrend with transit masking
    ↓
Stellar Parameter Retrieval (TIC catalog)
  - Radius, mass, temperature, surface gravity
  - Calculate stellar density (ρ = M/R³)
  - Limb darkening coefficients
    ↓
LEO-Vetter Analysis
  - Odd-even transit comparison
  - Secondary eclipse search
  - Centroid motion analysis
  - V-shaped transit detection
  - Ghost diagnostic
    ↓
Classification: PC (Planet Candidate), FP (False Positive), FA (False Alarm)
```

---

## 📁 Project Structure

```
Beyondinfinity/
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-dev.txt
├── st_app.py                        # Legacy Streamlit application
├── train_pipeline.py                # Kepler training script (CLI)
│
├── web/                             # Static website (deployed to GitHub Pages)
│   ├── index.html
│   ├── css/style.css
│   ├── js/                          # app, in-browser model inference, BLS, charts
│   ├── models/                      # exported JSON tree models + manifest
│   └── data/                        # archive objects for the lookup tab
│
├── scripts/
│   └── build_web_models.py          # Train + export the website models
│
├── models/
│   ├── xgboost_model.pkl            # Kepler XGBoost
│   ├── lightgbm_model.pkl           # Kepler LightGBM
│   ├── mlp_model.pkl                # Kepler MLP
│   ├── kmodel/
│   │   ├── xgboost_model.pkl        # K2 XGBoost
│   │   ├── lightgbm_model.pkl       # K2 LightGBM
│   │   └── random_forest_model.pkl  # K2 Random Forest
│   └── tess/
│       ├── xgb_coarse_model.pkl     # TESS coarse-grained XGBoost
│       ├── lgb_coarse_model.pkl     # TESS coarse-grained LightGBM
│       ├── tess_xgboost_only.pkl    # TESS binary XGBoost (used by experiments/tess_app.py)
│       └── tess_binary_ensemble.pkl # TESS ensemble (needs tabpfn)
│
├── data/
│   ├── cumulative.csv               # Kepler dataset
│   ├── k2_epic.csv                  # K2 dataset
│   └── tess_toi.csv                 # TESS dataset
│
├── notebooks/
│   ├── kepler_training.ipynb
│   ├── k2_training.ipynb
│   └── tess_training.ipynb
│
├── experiments/
│   ├── tess_app.py                  # Earlier TESS-only Streamlit app
│   └── leo_vetter_app.py            # Standalone LEO-vetter Streamlit app
│
├── .github/workflows/
│   └── deploy-web.yml               # Auto-deploy web/ to GitHub Pages
│
├── tests/
│   ├── test_project_layout.py
│   └── test_web_models.mjs          # JS inference == Python predict_proba
│
├── LEO-vetter/                      # Submodule for validation
└── transit-diffImage/               # Submodule (LEO-vetter dependency)
```

---

## 🔧 Installation & Setup

### Prerequisites
- Python 3.10+
- pip package manager
- Node.js 18+ (optional, only for `tests/test_web_models.mjs`)


### Install Dependencies

```bash
# Clone repository (--recursive also fetches the LEO-vetter and transit-diffImage submodules)
git clone --recursive https://github.com/Moe-phantom/Beyondinfinity.git
cd Beyondinfinity
# already cloned without --recursive?  git submodule update --init

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt

# Install LEO-vetter (for TIC analysis)
pip install git+https://github.com/mkunimoto/LEO-vetter.git
pip install git+https://github.com/stevepur/transit-diffImage.git
```

### Datasets

The three catalogs are already in `data/`. To refresh them from the NASA Exoplanet Archive:

```bash
# Kepler cumulative KOI table
wget -O data/cumulative.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv"

# K2 planets and candidates
wget -O data/k2_epic.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+k2pandc&format=csv"

# TESS objects of interest (TOI)
wget -O data/tess_toi.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+toi&format=csv"
```

---

## 🚀 Usage

### Website

Open **https://moe-phantom.github.io/Beyondinfinity/** and pick a mission (Kepler, K2 or TESS):

| Tab | What it does |
|-----|--------------|
| **Predict** | Enter signal parameters and get class probabilities from XGBoost, LightGBM or their average. Out-of-range values are flagged, and a "drivers" panel shows which values pushed the result. |
| **Look up an object** | Search the archive catalog (e.g. `K00752.01`, `K2-18 b`, `TOI-700.01`) and compare the model with the official disposition. |
| **Batch CSV** | Upload a CSV, with columns matched by name, and download predictions with probabilities. A template is provided. |
| **Light curve** | Upload a time/flux CSV (e.g. `lc.normalize().to_csv()` from lightkurve) or generate a demo. Runs detrending, a BLS search and phase folding, then sends period, duration and depth to Predict. |
| **Models** | Test-set accuracy, macro F1 and ROC-AUC, confusion matrices and feature importance for each model. |

Run it locally:

```bash
python -m http.server -d web 8000   # then open http://localhost:8000
```

### Website models

`scripts/build_web_models.py` trains the website models from `data/` and exports them as JSON trees that `web/js/models.js` evaluates in the browser. `tests/test_web_models.mjs` checks that the browser predictions match Python's `predict_proba`.

| Mission | Features | Classes | XGBoost acc. | LightGBM acc. |
|---------|----------|---------|--------------|---------------|
| Kepler | 13 KOI parameters incl. pipeline FP flags | CONFIRMED / CANDIDATE / FALSE POSITIVE | 91.5% | 91.6% |
| K2 | 14 transit, planet and stellar parameters | CONFIRMED / CANDIDATE / FALSE POSITIVE | 90.2% | 89.3% |
| TESS | 11 TOI parameters | PLANET / CANDIDATE / NOT PLANET | 70.0% | 71.0% |

All numbers are on held-out test splits. The notebook K2 and TESS models were trained on `StandardScaler` output, but the scalers were never saved, so the website retrains them on unscaled physical features (tree models don't need scaling).

To rebuild and redeploy after changing data or models:

```bash
python scripts/build_web_models.py
node tests/test_web_models.mjs
```

Pushing changes under `web/` to `main` runs `.github/workflows/deploy-web.yml`, which re-checks the browser models and publishes `web/` to the `gh-pages` branch that GitHub Pages serves.

### Legacy Streamlit app

```bash
streamlit run st_app.py            # original 5-page app (Kepler/K2)
streamlit run experiments/leo_vetter_app.py   # LEO-vetter TIC analysis
```

The Streamlit Quick Prediction page sends 13 generic `tce_*` inputs, but the Kepler models expect `koi_*` features and the K2 models expect 57 features, so its predictions aren't reliable. Use the website instead.

### TIC Analysis Example (LEO-vetter, Python)

```python
# streamlit run experiments/leo_vetter_app.py
TIC: 231663901
Period: 1.430363 days
Epoch: 1338.885 BJD
Duration: 0.069 days

# Results:
LEO-Vetter: Planet Candidate (PC)
Depth: 1500 ppm
Duration: 1.66 hours
SNR: 12.5
```

### Training Custom Models

```bash
python train_pipeline.py \
    --data data/cumulative.csv \
    --model xgboost \
    --downsample 1000 \
    --output my_model
```

`--model` is one of `xgboost`, `lightgbm` or `mlp`. `--downsample` is how many FALSE POSITIVE rows to keep. The model is saved to `models/my_model.pkl`.

---

## 📚 Key Technologies & Libraries

### Machine Learning
- **scikit-learn** - Model training, preprocessing, metrics
- **XGBoost** - Gradient boosting (optimized for Kepler)
- **LightGBM** - Fast gradient boosting (best for K2)
- **TensorFlow/Keras** - Multi-layer perceptron
- **TabPFN** - Transformer for small TESS dataset
- **imbalanced-learn** - SMOTE, undersampling

### Astronomy & Data
- **lightkurve** - TESS/Kepler light curve analysis
- **astroquery** - MAST/TIC catalog queries
- **astropy** - FITS file handling, time series
- **LEO-vetter** - Professional signal validation

### Web Application
- **Vanilla HTML/CSS/JavaScript** - Static website on GitHub Pages, no frameworks
- **In-browser tree inference** - XGBoost/LightGBM exported to JSON
- **Streamlit** - Legacy Python interface (`st_app.py`, `experiments/`)
- **pandas** - Data manipulation
- **matplotlib/seaborn** - Visualizations
- **joblib** - Model persistence

---

## 🎓 Scientific Background

### The Transit Method

Exoplanets are detected when they pass in front of their host star, causing a periodic dip in brightness. Key parameters:

- **Period**: Time between transits (orbital period)
- **Depth**: Fractional brightness decrease (∝ (R_p/R_*)²)
- **Duration**: Length of transit event
- **Shape**: Ingress/egress profile indicates impact parameter

### Common False Positives

1. **Eclipsing Binaries**: Two stars orbiting each other
2. **Blended Systems**: Background eclipsing binary
3. **Stellar Variability**: Spots, flares, pulsations
4. **Instrumental Artifacts**: Cosmic rays, detector noise
5. **Centroid Shifts**: Light from nearby source

### LEO-Vetter Diagnostics

- **Odd-Even Test**: Compare odd/even numbered transits
- **Secondary Eclipse**: Search for occultation signal
- **Centroid Motion**: Star position during transit
- **Ghost Diagnostic**: Nearby contaminating sources
- **Shape Analysis**: V-shaped vs U-shaped transits

---

## 📈 Results & Achievements

### Quantitative Metrics

Hackathon notebook results (see [Website models](#website-models) for the deployed models):

| Mission | Samples | Models | Best Accuracy | Best F1 | ROC-AUC |
|---------|---------|--------|---------------|---------|---------|
| Kepler  | 9,564   | 3      | 93%           | 0.90    | 0.981   |
| K2      | 4,585   | 3      | 92.8%         | 0.93    | N/A     |
| TESS    | 4,960   | 3      | 76%           | 0.74    | N/A     |

### Qualitative Achievements

- Successfully handled 1:50+ class imbalance
- Integrated professional validation tools used by NASA
- Created end-to-end pipeline from raw TIC to classification
- Built intuitive interface accessible to researchers and public
- Achieved production-ready performance on Kepler data

### Challenges Overcome

1. **Class Imbalance**: Solved with strategic undersampling + coarse models
2. **Missing Values**: Robust imputation strategy (median + 10% fallback)
3. **LEO-Vetter Integration**: Fixed stellar density calculation bug
4. **TESS Difficulty**: Leveraged TabPFN for small, noisy dataset
5. **Deployment**: Resolved model path issues, created flexible architecture

---

## 🔮 Future Work

### Short-term (Next Sprint)
- ~~Add TESS models to production app~~ (done: website)
- ~~Implement batch CSV processing with progress bars~~ (done: website)
- Export LEO-vetter reports as PDF
- ~~Add feature importance visualizations~~ (done: website Models tab)
- Fetch TESS light curves directly from MAST in the website
- Create API endpoints for external tools

### Medium-term
- Train on TOI+ (community-vetted TESS candidates)
- Implement active learning for labeling efficiency
- Add time series visualization (interactive light curves)
- ~~Support for custom/uploaded light curves~~ (done: website Light curve tab, BLS search)
- Multi-mission ensemble voting

### Long-term
- Real-time TESS alert processing
- Integration with JWST follow-up planning
- Atmosphere characterization predictions
- Habitability zone calculations
- Citizen science interface for labeling

---

## 👥 Team BeyondInfinity

**Team Members:**
- **Mohamed Alwathiq** - Co-developer and collaborator.
- **Rafaa Ali Abdalla** - Co-developer and collaborator.

**Roles & Contributions:**

During this intense 24-hour hackathon, we learned an immense amount about exoplanet detection, machine learning pipelines, and astronomical data processing. This project represents our first deep dive into:
- Handling severely imbalanced astronomical datasets
- Integrating professional scientific validation tools
- Building production ML pipelines from scratch
- Working with NASA's mission data archives

---

## ⚠️ Known Issues & Limitations

**Current Bugs:**
- LEO-vetter integration occasionally fails with certain TIC numbers (Python app)
- Legacy Streamlit Quick Prediction uses feature names that don't match the models (use the website)
- `models/mlp_model.pkl` was pickled with numpy 2.x and was saved without its scaler. Retrain it with `python train_pipeline.py --model mlp`, which saves the scaler with the model.

**Limitations:**
- The website's light curve tool is a BLS search only. Full LEO-vetter diagnostics (odd/even, secondary eclipse, centroid) need the Python pipeline.
- The Kepler models lean heavily on the Kepler pipeline's false-positive flags.
- TESS remains the hardest mission (~70% accuracy), because many TOIs are still unresolved candidates.
- No model retraining interface (use `scripts/build_web_models.py`)

**We welcome contributions!** If you're interested in improving this tool, please see the Contributing section below.

---

## 🤝 Contributing

This is an open hackathon project and we encourage contributions from the community! Whether you're an astronomer, data scientist, or developer, there are many ways to help:

### How to Contribute

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Make your changes**
4. **Test thoroughly**
5. **Commit** (`git commit -m 'Add amazing feature'`)
6. **Push** (`git push origin feature/amazing-feature`)
7. **Open a Pull Request**

### Areas That Need Help

- **Bug Fixes**: See issues labeled `bug` and `help-wanted`
- **Documentation**: Improve installation guides, add tutorials
- **Testing**: Write unit tests, integration tests
- **Features**: Implement items from Future Work section
- **UI/UX**: Improve the website (`web/`)
- **Performance**: Optimize model loading and inference
- **Data**: Add support for more missions (JWST, etc.)

### Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/Beyondinfinity.git
cd Beyondinfinity

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/
node tests/test_web_models.mjs

# Run the website locally
python -m http.server -d web 8000
```

### Code Style

- Follow PEP 8 for Python code
- Add docstrings to all functions
- Include type hints where applicable
- Write descriptive commit messages
- Add tests for new features

---

## 🎓 What We Learned

This hackathon was an incredible learning experience. Key takeaways:

1. **Class Imbalance is Hard**: Real astronomical data is heavily imbalanced (1:50+ ratios). We learned multiple strategies (undersampling, SMOTE, class weights) and when to apply each.

2. **Domain Knowledge Matters**: Understanding the physics of transits, types of false positives, and detection methods was crucial for feature engineering and model interpretation.

3. **Integration is Challenging**: Connecting our models with LEO-vetter required debugging stellar density calculations and handling missing TIC catalog data gracefully.

4. **Performance ≠ Simplicity**: Our best models often came from careful preprocessing rather than complex architectures.

5. **Time Constraints Force Prioritization**: With 24 hours, we learned to focus on MVP features and defer nice-to-haves.

6. **Open Source is Powerful**: Standing on the shoulders of giants (lightkurve, LEO-vetter, scikit-learn) let us accomplish far more than starting from scratch.

---

## 📖 References & Resources

### Datasets
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [Kepler Cumulative KOI Table](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative)
- [K2 EPIC Candidates](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2candidates)
- [TESS TOI Catalog](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI)

### Tools & Libraries
- [LEO-Vetter GitHub](https://github.com/mkunimoto/LEO-vetter) - Kunimoto et al. (2022)
- [Lightkurve Documentation](https://docs.lightkurve.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

### Scientific Papers
- Borucki et al. (2010) - *Kepler Planet-Detection Mission*
- Ricker et al. (2015) - *TESS Mission Overview*
- Kunimoto et al. (2022) - *Automated Vetting of Planet Candidates*
- Thompson et al. (2018) - *Kepler Data Characteristics Handbook*

---

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

Datasets are provided by NASA and are in the public domain.

---

## 🙏 Acknowledgments

- **NASA Exoplanet Science Institute** for maintaining public archives
- **Kepler/K2/TESS Science Teams** for mission data
- **Michelle Kunimoto** for LEO-vetter tool
- **Lightkurve Collaboration** for light curve analysis tools
- **NASA Space Apps Challenge** organizers
- Open-source ML community (scikit-learn, XGBoost, etc.)

---

## 📧 Contact

**Team BeyondInfinity**

- GitHub: [github.com/Moe-phantom](https://github.com/Moe-phantom)
- Email: maaabkiron@gmail.com
- LinkedIn: MOHAMED ALWTHIQ, RAFAA ALI ABDALLA

---

## 🌌 "The cosmos is within us. We are made of star-stuff." - Carl Sagan

*Dedicated to the discovery of new worlds and the advancement of human knowledge.*

---

**Made with ❤️ for NASA Space Apps Challenge 2025**

# AdCTR — Machine Learning Ad Click-Through Rate (CTR) Prediction

[![Streamlit Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ad-ctr-prediction-3umkkpdytbusktjjpzvsbv.streamlit.app/)

**Live Interactive Demo:** [https://ad-ctr-prediction-3umkkpdytbusktjjpzvsbv.streamlit.app/](https://ad-ctr-prediction-3umkkpdytbusktjjpzvsbv.streamlit.app/)

An end-to-end, leakage-free Machine Learning system for predicting digital advertisement Click-Through Rates (**pCTR**), built with **Scikit-learn**, **XGBoost**, **Pandas**, **Matplotlib/Seaborn**, **Jupyter**, and **Streamlit**.

> **Offline Demo Notice:** This project is an **offline ML modeling and prediction demonstration** trained on a 100,000-row public sample of the Criteo Display Advertising Challenge. It is **not** a real-time production ad-serving or RTB bidding platform.

---

## 1. Problem Statement & Ad-Tech Relevance

In programmatic digital advertising, Supply-Side Platforms (SSPs) and Demand-Side Platforms (DSPs) evaluate ad impressions in milliseconds during Real-Time Bidding (RTB) auctions. A core task is estimating the probability $p(\text{click}=1 \mid x) \in [0, 1]$ that a user will click a given ad impression based on contextual, publisher, user-history, and creative features.

Why CTR prediction matters directly to revenue and bidding efficiency:
- **Bid Pricing (Expected eCPM):** $\text{eCPM} \approx \text{pCTR} \times \text{Click Value (CPC)} \times 1000$. Well-calibrated probabilities prevent overbidding on low-intent impressions and underbidding on high-intent impressions.
- **Ranking & Yield Optimization:** Helps publishers and SSPs/DSPs rank candidate creatives to maximize user engagement and advertiser ROI.

---

## 2. Dataset Description

- **Source:** [Criteo Display Advertising Challenge](https://ailab.criteo.com/display-advertising-challenge-criteo/) (100,000-row public sample hosted at `https://maxhalford.github.io/files/datasets/criteo_sample.csv.gz`).
- **Records:** `100,000` raw ad impressions → `2` exact duplicates removed → **`99,998` impressions**.
- **Features (`39` total):**
  - **13 Numerical Features (`I1`–`I13`):** Anonymized count/engagement features with heavy right skew (e.g., `I5` spans `0` to `1,741,128`, median `2,213`) and negative values down to `-2.0` in `I2`.
  - **26 Categorical Features (`C1`–`C26`):** Anonymized 8-character hex hashes with cardinalities ranging from `3` (`C9`, `C20`) up to `43,869` (`C3`).
- **Target Variable (`click`) & Class Imbalance:**
  - `0` (No-Click): `77,336` rows (**`77.34%`**)
  - `1` (Click): `22,662` rows (**`22.66%`**)
  - **Imbalance Ratio:** `3.41 : 1` (non-clicks to clicks). *Note: Live ad traffic often has ~0.1%–2% CTR; Criteo subsampled negative impressions in the public challenge dataset.*
- **Missing Values:** Heavy, structured missingness (e.g., `C22`: `81.57%`, `I12`: `77.18%`, `I1`/`I10`: `44.41%`, `C19`/`C20`/`C25`/`C26`: `41.47%`).

---

## 3. Architecture & Workflow

```mermaid
flowchart LR
    A["Raw Criteo CSV.GZ<br/>(100,000 rows, 40 cols)"] --> B["Deduplication<br/>(99,998 rows)"]
    B --> C["Stratified 80/20 Split<br/>Train: 79,998 | Test: 20,000"]
    C --> D["Leak-Free ColumnTransformer<br/>(Fit ONLY on Train)"]
    D --> D1["Numerical (I1-I13)<br/>SignedLog1p -> Median Impute + Missing Flags -> StandardScaler"]
    D --> D2["Categorical (C1-C26)<br/>'MISSING' Token -> OneHotEncoder (min_freq=50, max_cat=30)"]
    D1 --> E["641 Sparse Features"]
    D2 --> E
    E --> F["3-Fold CV & Full Train Fit<br/>Logistic Regression | Random Forest | XGBoost"]
    F --> G["Held-Out Test Evaluation<br/>ROC-AUC, PR-AUC, Log Loss, Calibration, Threshold Tuning"]
    G --> H["Saved Best Pipeline<br/>models/best_model.joblib (XGBoost, 1.56 MB)"]
    H --> I["Offline Streamlit Dashboard<br/>app.py & src/predict.py"]
```

---

## 4. Methodology & Data Leakage Prevention

1. **Zero Data Leakage:** Exact duplicates are removed first, followed immediately by an 80/20 stratified train-test split (`random_state=42`). All imputers, scalers, and one-hot encoders live inside a scikit-learn `Pipeline` (`src/preprocessing.py`) fitted **strictly on `X_train`**.
2. **Numerical Handling (`SignedLogTransformer`):** Applies `sign(x) * log1p(|x|)` to tame extreme right skew while safely supporting negative `I2` values and preserving `NaN`s for median imputation + binary missingness indicator columns (`add_indicator=True`).
3. **Categorical Handling (`OneHotEncoder`):** Imputes missing hashes as `'MISSING'` and encodes with `handle_unknown="infrequent_if_exist"`, `min_frequency=50`, and `max_categories=30`, producing `641` sparse features without blowing up RAM or failing on unseen test/UI categories.
4. **Probability Calibration Priority:** Models are trained on natural class priors (`22.66%` CTR) rather than oversampling/reweighting so predicted probabilities remain calibrated (`mean_pCTR ≈ 0.225` vs `0.2266` observed), and decision thresholds are tuned post-hoc.

---

## 5. Model Comparison & Executed Results

Evaluated on the held-out **20,000-impression stratified test set** (`observed CTR = 22.66%`).  
*Naive Prior Baseline (predicting constant `0.2266`):* `ROC-AUC = 0.5000`, `PR-AUC = 0.2266`, `Log Loss = 0.5351`, `Accuracy = 0.7734`.

| Model | CV ROC-AUC (3-fold) | Test ROC-AUC (95% CI) | PR-AUC | Test Log Loss (95% CI) | F1 @ 0.50 | Optimal Thr | Precision @ Opt | Recall @ Opt | F1 @ Opt | Latency (ms/1k) | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.7606 ± 0.0030 | 0.7634 [0.7549, 0.7712] | 0.5090 | 0.4525 [0.4449, 0.4615] | 0.3545 | 0.300 | 0.4691 | 0.5558 | 0.5088 | 22.41 | 1.27 MB |
| **Random Forest** | 0.7494 ± 0.0029 | 0.7492 [0.7397, 0.7571] | 0.4898 | 0.4672 [0.4606, 0.4750] | 0.1747 | 0.250 | 0.4077 | 0.6328 | 0.4959 | 30.27 | 6.34 MB |
| **XGBoost (Best)** | **0.7690 ± 0.0035** | **0.7713 [0.7619, 0.7795]** | **0.5268** | **0.4459 [0.4380, 0.4550]** | **0.3736** | **0.250** | 0.4307 | **0.6472** | **0.5172** | 32.00 | 1.56 MB |

### Key Takeaways
- **Why XGBoost wins:** Gradient boosted trees directly optimize binary Log Loss with L2 regularization (`reg_lambda=1.0`) and column subsampling (`colsample_bytree=0.8`), capturing non-linear interactions across numerical counts and categorical hashes (`+0.0892` Log Loss improvement over the prior baseline).
- **Why Logistic Regression beats Random Forest here:** With `641` mostly sparse binary columns, Random Forest's `max_features="sqrt"` (`~25` features per split) under-samples informative sparse indicators, whereas Logistic Regression jointly weights all `641` features and offers the lowest inference latency (`22.41 ms / 1k`).
- **Why Threshold = `0.25` Beats `0.50`:** With a `22.66%` baseline CTR, `0.50` misses `73.8%` of clicks (`Recall = 0.2617` for XGBoost). Lowering the decision threshold to `0.25` raises click recall to `64.72%` and improves F1 from `0.3736` to `0.5172`.
- **Top Predictive Raw Features (Grouped Permutation Importance, ROC-AUC Drop):** `I6` (`0.0315`), `C14` (`0.0244`), `I11` (`0.0152`), `C23` (`0.0120`), and `I3` (`0.0094`). *(Predictive importance reflects correlation within the model, not causal proof.)*

---

## 6. Project Structure

```text
AdCTR/
├── .streamlit/
│   └── config.toml                 # Clean dashboard theme configuration
├── data/
│   └── criteo_sample.csv.gz        # Downloaded via src/inspect_data.py
├── models/
│   ├── best_model.joblib           # Best fitted Pipeline (XGBoost, 1.56 MB)
│   ├── metrics_summary.json        # Verified CV & test metrics + 95% CIs
│   ├── schema_metadata.json        # Training medians, top categories, presets
│   ├── feature_importance.csv      # Grouped permutation importance (39 raw cols)
│   ├── encoded_feature_importance.csv
│   └── threshold_analysis.csv      # Precision/Recall/F1 sweep (0.10 - 0.75)
├── notebooks/
│   └── eda_and_model_training.ipynb # Executed storytelling notebook
├── reports/
│   ├── eda_summary.json
│   └── figures/                    # 9 saved EDA & evaluation charts
├── src/
│   ├── inspect_data.py             # Download & audit raw dataset
│   ├── preprocessing.py            # Leakage-free ColumnTransformer & split
│   ├── eda.py                      # Generate EDA plots & summary stats
│   ├── train.py                    # 3-fold CV & train LR, RF, XGBoost
│   ├── evaluate.py                 # Metrics, CIs, curves, permutation importance
│   └── predict.py                  # Validated inference API
├── app.py                          # Interactive Streamlit dashboard
├── requirements.txt                # Cross-platform Python dependencies
└── .gitignore
```

---

## 7. Installation & Execution

### Local Setup
```bash
# 1. Create and activate virtual environment (Python 3.11–3.13 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline
```bash
python -m src.inspect_data     # Download Criteo 100k sample & print data audit
python -m src.eda              # Generate EDA figures & summary stats
python -m src.train            # Run 3-fold CV & fit LR, RF, XGBoost pipelines
python -m src.evaluate         # Evaluate on 20k test set & save best_model.joblib
python -m src.predict          # Verify inference on test impression presets
```

### Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## 8. Live Deployment (Streamlit Community Cloud)

- **Live App:** [https://ad-ctr-prediction-3umkkpdytbusktjjpzvsbv.streamlit.app/](https://ad-ctr-prediction-3umkkpdytbusktjjpzvsbv.streamlit.app/)

This repository is configured for instant deployment on Streamlit Community Cloud:
1. `models/best_model.joblib`, `models/*.json`, `models/*.csv`, and `reports/figures/*.png` are tracked in Git so the app boots immediately without needing the raw dataset on the server.
2. `requirements.txt` contains only cross-platform Python dependencies.
3. Connected via [share.streamlit.io](https://share.streamlit.io/) with **Main file path** set to `app.py`.

---

## 9. Limitations & Future Improvements

- **Random vs. Chronological Split:** The public Criteo sample lacks timestamps; production CTR systems require time-based splits to capture temporal concept drift.
- **Prior Recalibration:** Live display traffic (~`0.1%–2%` CTR) differs from Criteo's downsampled `22.66%` CTR; production serving requires log-odds prior correction.
- **Higher-Order Feature Interactions:** Future iterations can explore feature hashing (`FeatureHasher`), target encoding inside CV folds, or DeepFM / DCN architectures for sparse cross-features.


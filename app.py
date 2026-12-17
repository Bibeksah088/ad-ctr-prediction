"""AdCTR Interactive Streamlit Dashboard.

Offline ML demonstration app for Ad Click-Through Rate (CTR) prediction
trained on a 100,000-row sample of the Criteo Display Advertising Challenge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.predict import load_model_and_metadata, predict_ctr
from src.preprocessing import CAT_COLS, FEATURE_COLS, INT_COLS

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="AdCTR | Ad Click-Through Rate Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_artifacts() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Cache the trained pipeline, schema metadata, and metrics summary."""
    return load_model_and_metadata()


@st.cache_data
def load_csv_if_exists(path: Path) -> pd.DataFrame:
    """Load a CSV artifact safely."""
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_json_if_exists(path: Path) -> dict[str, Any]:
    """Load a JSON artifact safely."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def show_figure(filename: str, caption: str) -> None:
    """Render a saved PNG figure with graceful fallback if missing."""
    img_path = FIGURES_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure `{filename}` not found. Run `python -m src.eda` and `python -m src.evaluate`.")


def main() -> None:
    st.title("📈 AdCTR: Machine Learning Ad Click Prediction System")
    st.info(
        "**Offline Prediction Demo**: This dashboard demonstrates offline CTR modeling, evaluation, and "
        "probability scoring on the Criteo Display Advertising Challenge sample. It is **not** a real-time "
        "production ad-serving or RTB bidding engine."
    )

    try:
        pipeline, metadata, metrics = get_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    eda_summary = load_json_if_exists(REPORTS_DIR / "eda_summary.json")
    perm_df = load_csv_if_exists(MODELS_DIR / "feature_importance.csv")
    enc_df = load_csv_if_exists(MODELS_DIR / "encoded_feature_importance.csv")
    thr_df = load_csv_if_exists(MODELS_DIR / "threshold_analysis.csv")

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Section",
            [
                "1. Project Overview",
                "2. Dataset & EDA",
                "3. Model Comparison & Evaluation",
                "4. Feature Importance",
                "5. Interactive CTR Predictor",
            ],
        )
        st.divider()
        best_name = metrics.get("best_model_display_name", "N/A")
        opt_thr = metrics.get("best_optimal_threshold", 0.275)
        st.markdown("**Best Deployed Model**")
        st.success(f"{best_name}")
        st.metric("Optimal Decision Threshold", f"{opt_thr:.3f}")
        best_key = metrics.get("best_model", "")
        if best_key and best_key in metrics.get("models", {}):
            bm = metrics["models"][best_key]
            st.metric("Test ROC-AUC", f"{bm['roc_auc']:.4f}")
            st.metric("Test Log Loss", f"{bm['log_loss']:.4f}")

    # ------------------------------------------------------------------
    # 1. PROJECT OVERVIEW
    # ------------------------------------------------------------------
    if page == "1. Project Overview":
        st.subheader("Business Context & Problem Statement")
        st.markdown(
            """
            In programmatic digital advertising (at ad-tech companies like **PubMatic**), Supply-Side Platforms (SSPs)
            and Demand-Side Platforms (DSPs) evaluate billions of ad impressions per day in Real-Time Bidding (RTB)
            auctions. To decide **whether to bid** and **how much to bid**, bidding engines estimate the expected
            value of an impression:

            > **Expected eCPM ≈ Predicted Click Probability (pCTR) × Click Value (CPC) × 1,000**

            Because revenue and bid pricing depend directly on **well-calibrated probabilities** (not just binary
            accuracy), optimizing **Log Loss** alongside **ROC-AUC** and **Precision-Recall** is critical.
            """
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Raw Impressions", "100,000", "-2 duplicates removed")
        col2.metric("Input Features", "39", "13 Numerical + 26 Categorical")
        col3.metric("Baseline CTR", f"{eda_summary.get('target_stats', {}).get('ctr_pct', 22.66):.2f}%")
        col4.metric("Train / Test Split", "80% / 20%", "Stratified, leak-free")

        st.subheader("End-to-End ML Pipeline Architecture")
        st.code(
            "Raw Criteo CSV.GZ (100k rows)\n"
            "   └─▶ Deduplicate (99,998 rows) ─▶ Stratified 80/20 Split (79,998 train / 20,000 test)\n"
            "          ├─▶ Fit Preprocessing ONLY on Train:\n"
            "          │     ├─ Numerical (I1-I13): SignedLog1p -> Median Impute (+Missing Flags) -> StandardScaler\n"
            "          │     └─ Categorical (C1-C26): Constant 'MISSING' -> OneHotEncoder(min_freq=50, max_cat=30)\n"
            "          ├─▶ Train 3 Models (3-Fold CV + Full Train Fit):\n"
            "          │     ├─ Logistic Regression (Linear Baseline)\n"
            "          │     ├─ Random Forest Classifier (Bagging Ensemble)\n"
            "          │     └─ XGBoost Classifier (Gradient Boosted Trees)\n"
            "          └─▶ Evaluate on Held-out Test Set (ROC-AUC, PR-AUC, Log Loss, Calibration, Threshold Tuning)\n"
            "                └─▶ Persist Best Pipeline (models/best_model.joblib) ─▶ Offline Streamlit Prediction Demo",
            language="text",
        )

    # ------------------------------------------------------------------
    # 2. DATASET & EDA
    # ------------------------------------------------------------------
    elif page == "2. Dataset & EDA":
        st.subheader("Dataset Statistics & Exploratory Data Analysis")
        target_stats = eda_summary.get("target_stats", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Deduplicated Rows", f"{target_stats.get('n_rows', 99998):,}")
        c2.metric("Clicks (1)", f"{target_stats.get('clicks', 22663):,}")
        c3.metric("No-Clicks (0)", f"{target_stats.get('no_clicks', 77335):,}")
        c4.metric("Imbalance Ratio", f"{target_stats.get('imbalance_ratio', 3.41)} : 1")

        st.markdown("### 1. Target Distribution & Class Imbalance")
        show_figure(
            "01_target_distribution.png",
            "Click (22.66%) vs No-Click (77.34%) distribution across 99,998 deduplicated impressions.",
        )
        st.markdown(
            "- **Takeaway**: Because 77.34% of impressions are non-clicks, a trivial model predicting `0` everywhere "
            "achieves 77.34% accuracy while catching **zero** clicks. Therefore, we evaluate using **ROC-AUC, PR-AUC, "
            "Log Loss, Precision, Recall, and F1-score**."
        )

        st.markdown("### 2. Missing Value Distribution")
        show_figure(
            "02_missing_values.png",
            "Missing percentage across numerical and categorical features.",
        )
        st.markdown(
            "- **Takeaway**: Missingness is non-random and grouped (e.g., `C22` is missing 81.57%, `I12` 77.18%, `I1`/`I10` "
            "44.41%, `C19`/`C20`/`C25`/`C26` 41.47%). Dropping rows with NaNs would destroy the dataset; instead we "
            "preserve missingness via explicit binary missing indicators and `'MISSING'` category tokens."
        )

        st.markdown("### 3. Numerical Feature Distributions (Signed Log1p)")
        show_figure(
            "03_numerical_distributions.png",
            "Signed log1p-transformed numerical distributions separated by click outcome.",
        )
        st.markdown(
            "- **Takeaway**: Raw counts (`I5` up to 1.74M, `I3` up to 65.5k) span multiple orders of magnitude. "
            "Applying `sign(x) * log1p(|x|)` tames outliers and reveals subtle density shifts between clicks and non-clicks."
        )

        st.markdown("### 4. Numerical Feature Correlations")
        show_figure(
            "04_numerical_correlation.png",
            "Spearman rank correlation matrix for I1-I13 and click target.",
        )
        st.markdown(
            "- **Takeaway**: Several count features share moderate-to-strong positive rank correlations with each other, "
            "while individual numerical correlations with `click` are modest—confirming that **non-linear interactions** "
            "with categorical features are crucial for CTR prediction."
        )

        st.markdown("### 5. CTR Across Selected Categorical Features")
        show_figure(
            "05_categorical_ctr.png",
            "Observed CTR across top categories of C9, C20, C6, C17, C23, and C14.",
        )
        st.markdown(
            "- **Takeaway**: Different category hashes show substantial CTR separation relative to the 22.66% dataset "
            "average (for example, `C6` and `C14` categories vary markedly above and below average CTR)."
        )

    # ------------------------------------------------------------------
    # 3. MODEL COMPARISON & EVALUATION
    # ------------------------------------------------------------------
    elif page == "3. Model Comparison & Evaluation":
        st.subheader("Model Comparison on Held-Out Test Set (20,000 Impressions)")
        threshold_mode = st.radio(
            "Select Classification Threshold View",
            ["Business-Optimized Threshold (Max F1)", "Default Threshold (0.500)"],
            horizontal=True,
        )

        models_dict = metrics.get("models", {})
        table_rows = []
        for key in ["logistic_regression", "random_forest", "xgboost"]:
            if key not in models_dict:
                continue
            m = models_dict[key]
            cls_m = (
                m["optimal_threshold_metrics"]
                if threshold_mode.startswith("Business")
                else m["default_threshold_metrics"]
            )
            cv_m = m.get("cv_metrics", {})
            table_rows.append({
                "Model": m["display_name"],
                "CV ROC-AUC": f"{cv_m.get('cv_roc_auc_mean', 0):.4f} ± {cv_m.get('cv_roc_auc_std', 0):.4f}",
                "Test ROC-AUC (95% CI)": f"{m['roc_auc']:.4f} [{m['roc_auc_95ci'][0]:.4f}, {m['roc_auc_95ci'][1]:.4f}]",
                "PR-AUC": m["pr_auc"],
                "Test Log Loss (95% CI)": f"{m['log_loss']:.4f} [{m['log_loss_95ci'][0]:.4f}, {m['log_loss_95ci'][1]:.4f}]",
                "Threshold": cls_m["threshold"],
                "Precision": cls_m["precision"],
                "Recall": cls_m["recall"],
                "F1-Score": cls_m["f1"],
                "Latency (ms / 1k)": m["inference_ms_per_1k"],
                "Model Size (MB)": cv_m.get("model_size_mb", "N/A"),
            })

        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        naive = metrics.get("naive_prior_baseline", {})
        st.caption(
            f"Naive Prior Baseline (predicting constant CTR = {metrics.get('observed_test_ctr', 0.2266):.2%}): "
            f"ROC-AUC = {naive.get('roc_auc', 0.5):.4f}, PR-AUC = {naive.get('pr_auc', 0.2266):.4f}, "
            f"Log Loss = {naive.get('log_loss', 0.535):.4f}, Accuracy = {naive.get('accuracy', 0.7734):.4f}."
        )

        st.markdown("### ROC & Precision-Recall Curves")
        show_figure("06_roc_and_pr_curves.png", "ROC and Precision-Recall curves across all three models.")

        st.markdown("### Confusion Matrices (at F1-Optimal Thresholds)")
        show_figure("07_confusion_matrices.png", "Confusion matrices evaluated on 20,000 test impressions.")

        st.markdown("### Probability Calibration & Business Threshold Selection")
        show_figure("08_calibration_and_threshold.png", "Calibration reliability and threshold trade-off curves.")

        if not thr_df.empty:
            with st.expander("View Full Threshold Sweep Table (Best Model)"):
                st.dataframe(thr_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 4. FEATURE IMPORTANCE
    # ------------------------------------------------------------------
    elif page == "4. Feature Importance":
        st.subheader("Feature Importance Analysis")
        st.warning(
            "**Important ML Caveat (Correlation vs. Causation)**: Feature importance measures *predictive contribution* "
            "to the model's ranking/loss on observational ad logs—it does **not** prove causal impact on user clicking behavior."
        )

        show_figure(
            "09_feature_importance.png",
            "Left: Grouped permutation importance across raw columns. Right: Model-specific encoded feature importance.",
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Top 15 Raw Features (Permutation ROC-AUC Drop)")
            if not perm_df.empty:
                st.dataframe(perm_df.head(15), width="stretch", hide_index=True)
        with col2:
            st.markdown("### Top 15 Encoded Feature Signals")
            if not enc_df.empty:
                st.dataframe(enc_df.head(15), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 5. INTERACTIVE CTR PREDICTOR
    # ------------------------------------------------------------------
    elif page == "5. Interactive CTR Predictor":
        st.subheader("Offline Ad Impression Click Predictor")
        st.markdown(
            "Test the saved model pipeline (`models/best_model.joblib`) using real held-out test impressions or "
            "custom feature values."
        )

        presets = metadata.get("sample_presets", {})
        preset_names = list(presets.keys()) + ["Custom Manual Entry (Median/Mode Defaults)"]
        selected_preset = st.selectbox("Load Sample Preset or Custom Input", preset_names)

        if selected_preset in presets:
            base_record = dict(presets[selected_preset])
            actual_label = base_record.pop("actual_click", None)
            if actual_label is not None:
                st.caption(f"Ground-truth label in held-out test set: **{'Click (1)' if actual_label == 1 else 'No-Click (0)'}**")
        else:
            base_record = {**metadata.get("num_defaults", {}), **metadata.get("cat_defaults", {})}

        # Highlight key features identified by EDA & Permutation Importance
        key_num_cols = ["I1", "I2", "I5", "I6", "I7", "I9", "I11", "I13"]
        key_cat_cols = ["C6", "C9", "C14", "C17", "C20", "C23"]

        user_inputs: dict[str, Any] = dict(base_record)

        with st.form("prediction_form"):
            st.markdown("#### Key Numerical Features (Leave blank for Missing / NaN)")
            num_cols_ui = st.columns(4)
            for idx, col in enumerate(key_num_cols):
                val = base_record.get(col, None)
                val_str = "" if val is None else str(int(val) if float(val).is_integer() else val)
                user_inputs[col] = num_cols_ui[idx % 4].text_input(f"{col}", value=val_str, key=f"key_{col}")

            st.markdown("#### Key Categorical Features (Anonymized Ad/User Hashes)")
            cat_cols_ui = st.columns(3)
            for idx, col in enumerate(key_cat_cols):
                options = list(metadata.get("cat_options", {}).get(col, ["MISSING"]))
                cur = str(base_record.get(col, "MISSING"))
                if cur not in options:
                    options = [cur] + options
                user_inputs[col] = cat_cols_ui[idx % 3].selectbox(f"{col}", options=options, index=options.index(cur), key=f"key_{col}")

            with st.expander("Advanced: Edit Remaining 25 Features"):
                rem_num = [c for c in INT_COLS if c not in key_num_cols]
                rem_cat = [c for c in CAT_COLS if c not in key_cat_cols]
                r_num_ui = st.columns(5)
                for idx, col in enumerate(rem_num):
                    val = base_record.get(col, None)
                    val_str = "" if val is None else str(int(val) if float(val).is_integer() else val)
                    user_inputs[col] = r_num_ui[idx % 5].text_input(f"{col}", value=val_str, key=f"adv_{col}")

                r_cat_ui = st.columns(4)
                for idx, col in enumerate(rem_cat):
                    options = list(metadata.get("cat_options", {}).get(col, ["MISSING"]))
                    cur = str(base_record.get(col, "MISSING"))
                    if cur not in options:
                        options = [cur] + options
                    user_inputs[col] = r_cat_ui[idx % 4].selectbox(
                        f"{col}", options=options, index=options.index(cur), key=f"adv_{col}"
                    )

            opt_thr = float(metrics.get("best_optimal_threshold", 0.275))
            threshold = st.slider(
                "Decision Threshold (Lower = Higher Recall, Higher = Higher Precision)",
                min_value=0.05,
                max_value=0.90,
                value=opt_thr,
                step=0.025,
            )

            submitted = st.form_submit_button("Predict Click Probability", type="primary")

        if submitted:
            try:
                result = predict_ctr(
                    user_inputs,
                    threshold=threshold,
                    pipeline=pipeline,
                    metadata=metadata,
                    metrics=metrics,
                )
                prob = result["click_probability"]
                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Click Probability", f"{prob * 100:.2f}%")
                r2.metric("Predicted Outcome", result["prediction_label"])
                r3.metric("Threshold Applied", f"{result['threshold_used']:.3f}")

                st.progress(min(max(prob, 0.0), 1.0))
                if result["predicted_click"] == 1:
                    st.success(f"**{result['propensity_tier']}** — Impression exceeds threshold `{threshold:.3f}`.")
                else:
                    st.warning(f"**{result['propensity_tier']}** — Below decision threshold `{threshold:.3f}`.")

                st.caption(
                    f"Simulated RTB illustration: At a hypothetical CPC of \\$0.50, expected eCPM = "
                    f"pCTR ({prob:.4f}) × \\$0.50 × 1,000 = **\\${prob * 0.50 * 1000:.2f}**."
                )
            except ValueError as err:
                st.error(f"Invalid input: {err}")


if __name__ == "__main__":
    main()

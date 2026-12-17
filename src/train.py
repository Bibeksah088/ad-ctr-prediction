"""Model training script for AdCTR prediction.

Trains three models using an identical leakage-free preprocessing pipeline:
1. Logistic Regression (interpretable linear baseline with calibrated probabilities)
2. Random Forest Classifier (non-linear bagging ensemble)
3. XGBoost Classifier (gradient boosted decision trees for tabular CTR)

Performs 3-fold Stratified Cross-Validation on the training split only, then fits
each pipeline on the full training split and saves compressed artifacts to models/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing import (
    MODELS_DIR,
    RANDOM_STATE,
    build_preprocessor,
    extract_schema_metadata,
    load_dataset,
    save_schema_metadata,
    split_train_test,
)


def get_model_definitions(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return un-fitted estimator definitions for fair model comparison."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=20,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=5,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def train_all_models() -> dict[str, Any]:
    """Load data, split strictly before fitting, run CV, fit final models, and save."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(drop_duplicates=True)
    X_train, X_test, y_train, y_test = split_train_test(df)

    # Save training-derived schema metadata for inference and Streamlit UI
    metadata = extract_schema_metadata(X_train, y_train, X_test, y_test)
    save_schema_metadata(metadata)

    models = get_model_definitions()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    training_summary: dict[str, Any] = {}

    for name, estimator in models.items():
        print(f"\n[TRAIN] Starting 3-fold CV & full fit for: {name}")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        # 3-fold stratified CV on training data only
        cv_start = time.perf_counter()
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "neg_log_loss": "neg_log_loss"},
            n_jobs=1,  # estimators already parallelize internally where supported
        )
        cv_seconds = time.perf_counter() - cv_start

        # Fit on full training split
        fit_start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start

        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path, compress=3)
        size_mb = model_path.stat().st_size / (1024 * 1024)

        cv_auc_mean = float(np.mean(cv_scores["test_roc_auc"]))
        cv_auc_std = float(np.std(cv_scores["test_roc_auc"]))
        cv_logloss_mean = float(-np.mean(cv_scores["test_neg_log_loss"]))
        cv_logloss_std = float(np.std(-cv_scores["test_neg_log_loss"]))

        training_summary[name] = {
            "cv_roc_auc_mean": round(cv_auc_mean, 4),
            "cv_roc_auc_std": round(cv_auc_std, 4),
            "cv_log_loss_mean": round(cv_logloss_mean, 4),
            "cv_log_loss_std": round(cv_logloss_std, 4),
            "cv_time_sec": round(cv_seconds, 2),
            "fit_time_sec": round(fit_seconds, 2),
            "model_size_mb": round(size_mb, 2),
            "model_path": f"models/{name}.joblib",
        }
        print(
            f"[DONE] {name}: CV ROC-AUC={cv_auc_mean:.4f} (+/- {cv_auc_std:.4f}), "
            f"CV LogLoss={cv_logloss_mean:.4f}, fit={fit_seconds:.2f}s, size={size_mb:.2f} MB"
        )

    cv_out_path = MODELS_DIR / "cv_summary.json"
    with open(cv_out_path, "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)
    print(f"\n[INFO] Saved CV & training summary to {cv_out_path}")
    return training_summary


if __name__ == "__main__":
    train_all_models()

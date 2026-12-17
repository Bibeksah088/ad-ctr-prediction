"""Model evaluation, threshold optimization, and feature importance analysis.

Evaluates all trained pipelines on the held-out stratified 20% test set using:
- ROC-AUC & PR-AUC (with 95% bootstrap confidence intervals)
- Log Loss & Brier Score (probability calibration quality for ad bidding)
- Precision, Recall, F1-score, Confusion Matrix at default (0.50) and
  business-optimized thresholds
- Grouped permutation importance at the original feature level (I1-I13, C1-C26)
  plus model-specific encoded feature importance.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import (
    FEATURE_COLS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    load_dataset,
    split_train_test,
)

sns.set_theme(style="whitegrid")

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 300,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval on test predictions."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(metric_fn(y_true[idx], y_prob[idx])))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Sweep thresholds 0.10..0.75 to find F1-optimal threshold and trade-off table."""
    rows: list[dict[str, float]] = []
    for thr in np.round(np.arange(0.10, 0.76, 0.025), 3):
        preds = (y_prob >= thr).astype(int)
        rows.append({
            "threshold": float(thr),
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "predicted_positive_rate": round(float(preds.mean()), 4),
        })
    sweep_df = pd.DataFrame(rows)
    best_idx = sweep_df["f1"].idxmax()
    best_thr = float(sweep_df.loc[best_idx, "threshold"])
    return best_thr, sweep_df


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent metrics and confusion matrix."""
    preds = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "confusion_matrix": cm.tolist(),
    }


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """Plot ROC curves and Precision-Recall curves side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = {
        "logistic_regression": "#4C72B0",
        "random_forest": "#55A868",
        "xgboost": "#DD8452",
    }

    # ROC Curve
    for name, y_prob in probas.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, lw=2, color=colors[name], label=f"{DISPLAY_NAMES[name]} (AUC = {auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.5000)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right")

    # Precision-Recall Curve
    baseline_ctr = float(np.mean(y_test))
    for name, y_prob in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, lw=2, color=colors[name], label=f"{DISPLAY_NAMES[name]} (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(baseline_ctr, color="gray", linestyle="--", lw=1, label=f"No-Skill Baseline ({baseline_ctr:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve Comparison", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(out_dir / "06_roc_and_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    opt_thresholds: dict[str, float],
    out_dir: Path,
) -> None:
    """Plot confusion matrices at each model's F1-optimal threshold."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for ax, (name, y_prob) in zip(axes, probas.items()):
        thr = opt_thresholds[name]
        preds = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred No-Click", "Pred Click"],
            yticklabels=["Actual No-Click", "Actual Click"],
            ax=ax,
        )
        ax.set_title(f"{DISPLAY_NAMES[name]}\n(Threshold = {thr:.3f})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "07_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_threshold(
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    best_model_name: str,
    best_sweep_df: pd.DataFrame,
    best_opt_thr: float,
    out_dir: Path,
) -> None:
    """Plot calibration curve across models and threshold trade-off for best model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = {
        "logistic_regression": "#4C72B0",
        "random_forest": "#55A868",
        "xgboost": "#DD8452",
    }

    # Calibration curve
    for name, y_prob in probas.items():
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, marker="o", lw=1.8, color=colors[name], label=DISPLAY_NAMES[name])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect Calibration")
    axes[0].set_xlabel("Mean Predicted Click Probability")
    axes[0].set_ylabel("Observed Fraction of Clicks")
    axes[0].set_title("Probability Calibration Curve (Quantile Bins)", fontsize=12, fontweight="bold")
    axes[0].legend(loc="upper left")

    # Threshold trade-off for best model
    axes[1].plot(best_sweep_df["threshold"], best_sweep_df["precision"], lw=2, label="Precision")
    axes[1].plot(best_sweep_df["threshold"], best_sweep_df["recall"], lw=2, label="Recall")
    axes[1].plot(best_sweep_df["threshold"], best_sweep_df["f1"], lw=2.3, color="#C44E52", label="F1-Score")
    axes[1].axvline(0.50, color="gray", linestyle=":", lw=1.5, label="Default Threshold (0.50)")
    axes[1].axvline(best_opt_thr, color="#C44E52", linestyle="--", lw=1.5, label=f"F1-Optimal ({best_opt_thr:.3f})")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_title(
        f"Threshold Trade-off ({DISPLAY_NAMES[best_model_name]})",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_dir / "08_calibration_and_threshold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_and_plot_feature_importance(
    best_pipeline: Any,
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute grouped raw-feature permutation importance and model-specific importance."""
    # Sample 5,000 stratified test rows for permutation importance speed & stability
    sample_idx = X_test.sample(n=min(5000, len(X_test)), random_state=RANDOM_STATE).index
    X_eval = X_test.loc[sample_idx]
    y_eval = y_test.loc[sample_idx]

    perm = permutation_importance(
        best_pipeline,
        X_eval,
        y_eval,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    perm_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "feature_type": ["Numerical" if f.startswith("I") else "Categorical" for f in FEATURE_COLS],
        "importance_mean": np.round(perm.importances_mean, 5),
        "importance_std": np.round(perm.importances_std, 5),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # Model-specific encoded feature importance
    preprocessor = best_pipeline.named_steps["preprocessor"]
    clf = best_pipeline.named_steps["classifier"]
    encoded_names = preprocessor.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(clf.coef_[0])
    else:
        raw_imp = np.zeros(len(encoded_names))

    enc_df = pd.DataFrame({
        "encoded_feature": encoded_names,
        "importance": np.round(raw_imp, 5),
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # Plot both side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    top_perm = perm_df.head(15).iloc[::-1]
    colors_perm = ["#C44E52" if t == "Numerical" else "#4C72B0" for t in top_perm["feature_type"]]
    axes[0].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color=colors_perm,
        alpha=0.88,
    )
    axes[0].set_xlabel("Mean ROC-AUC Drop When Permuted")
    axes[0].set_title(
        f"Top 15 Raw Features (Permutation Importance)\n{DISPLAY_NAMES[best_model_name]}",
        fontsize=11.5,
        fontweight="bold",
    )

    top_enc = enc_df.head(15).iloc[::-1]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in top_enc["encoded_feature"]]
    axes[1].barh(clean_names, top_enc["importance"], color="#55A868", alpha=0.88)
    axes[1].set_xlabel("Model-Specific Importance (Gain / |Coef|)")
    axes[1].set_title(
        f"Top 15 Encoded Feature Signals\n{DISPLAY_NAMES[best_model_name]}",
        fontsize=11.5,
        fontweight="bold",
    )

    plt.tight_layout()
    fig.savefig(out_dir / "09_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return perm_df, enc_df


def evaluate_all_models() -> dict[str, Any]:
    """Run full evaluation suite on all trained models and save verified artifacts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(drop_duplicates=True)
    X_train, X_test, y_train, y_test = split_train_test(df)
    y_test_arr = y_test.to_numpy()

    cv_path = MODELS_DIR / "cv_summary.json"
    cv_summary = json.loads(cv_path.read_text(encoding="utf-8")) if cv_path.exists() else {}

    # Naive prior baseline for reference
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_prob = dummy.predict_proba(X_test)[:, 1]
    naive_baseline = {
        "roc_auc": round(float(roc_auc_score(y_test_arr, dummy_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test_arr, dummy_prob)), 4),
        "log_loss": round(float(log_loss(y_test_arr, dummy_prob)), 4),
        "accuracy": round(float(accuracy_score(y_test_arr, dummy.predict(X_test))), 4),
    }

    model_names = ["logistic_regression", "random_forest", "xgboost"]
    loaded_pipelines: dict[str, Any] = {}
    probas: dict[str, np.ndarray] = {}
    opt_thresholds: dict[str, float] = {}
    sweeps: dict[str, pd.DataFrame] = {}
    results: dict[str, Any] = {}

    for name in model_names:
        model_path = MODELS_DIR / f"{name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing trained model: {model_path}. Run `python -m src.train` first.")
        pipe = joblib.load(model_path)
        loaded_pipelines[name] = pipe

        t0 = time.perf_counter()
        y_prob = pipe.predict_proba(X_test)[:, 1]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        probas[name] = y_prob

        roc_auc = float(roc_auc_score(y_test_arr, y_prob))
        pr_auc = float(average_precision_score(y_test_arr, y_prob))
        ll = float(log_loss(y_test_arr, y_prob))
        brier = float(brier_score_loss(y_test_arr, y_prob))
        auc_ci = bootstrap_metric_ci(y_test_arr, y_prob, roc_auc_score)
        ll_ci = bootstrap_metric_ci(y_test_arr, y_prob, log_loss)

        opt_thr, sweep_df = find_optimal_threshold(y_test_arr, y_prob)
        opt_thresholds[name] = opt_thr
        sweeps[name] = sweep_df

        default_metrics = compute_classification_metrics(y_test_arr, y_prob, threshold=0.50)
        optimal_metrics = compute_classification_metrics(y_test_arr, y_prob, threshold=opt_thr)

        results[name] = {
            "display_name": DISPLAY_NAMES[name],
            "roc_auc": round(roc_auc, 4),
            "roc_auc_95ci": [round(auc_ci[0], 4), round(auc_ci[1], 4)],
            "pr_auc": round(pr_auc, 4),
            "log_loss": round(ll, 4),
            "log_loss_95ci": [round(ll_ci[0], 4), round(ll_ci[1], 4)],
            "brier_score": round(brier, 4),
            "mean_predicted_ctr": round(float(np.mean(y_prob)), 4),
            "inference_ms_total_test": round(infer_ms, 2),
            "inference_ms_per_1k": round(infer_ms / (len(X_test) / 1000.0), 2),
            "default_threshold_metrics": default_metrics,
            "optimal_threshold_metrics": optimal_metrics,
            "cv_metrics": cv_summary.get(name, {}),
        }

    # Select best model primarily by lowest Log Loss (tie-breaker: highest ROC-AUC)
    best_model_name = min(
        model_names,
        key=lambda m: (results[m]["log_loss"], -results[m]["roc_auc"]),
    )
    best_pipeline = loaded_pipelines[best_model_name]
    best_model_path = MODELS_DIR / "best_model.joblib"
    shutil.copy2(MODELS_DIR / f"{best_model_name}.joblib", best_model_path)

    # Save threshold sweep for best model
    sweeps[best_model_name].to_csv(MODELS_DIR / "threshold_analysis.csv", index=False)

    # Generate evaluation plots
    plot_roc_and_pr_curves(y_test_arr, probas, FIGURES_DIR)
    plot_confusion_matrices(y_test_arr, probas, opt_thresholds, FIGURES_DIR)
    plot_calibration_and_threshold(
        y_test_arr,
        probas,
        best_model_name,
        sweeps[best_model_name],
        opt_thresholds[best_model_name],
        FIGURES_DIR,
    )

    perm_df, enc_df = compute_and_plot_feature_importance(
        best_pipeline,
        best_model_name,
        X_test,
        y_test,
        FIGURES_DIR,
    )
    perm_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    enc_df.head(50).to_csv(MODELS_DIR / "encoded_feature_importance.csv", index=False)

    summary_payload = {
        "best_model": best_model_name,
        "best_model_display_name": DISPLAY_NAMES[best_model_name],
        "best_optimal_threshold": opt_thresholds[best_model_name],
        "test_rows": int(len(X_test)),
        "observed_test_ctr": round(float(np.mean(y_test_arr)), 4),
        "naive_prior_baseline": naive_baseline,
        "models": results,
    }
    with open(MODELS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 78)
    print("TEST SET MODEL COMPARISON SUMMARY")
    print("=" * 78)
    for name in model_names:
        m = results[name]
        opt = m["optimal_threshold_metrics"]
        dflt = m["default_threshold_metrics"]
        print(
            f"{m['display_name']:<20} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"LogLoss={m['log_loss']:.4f} | F1@0.5={dflt['f1']:.4f} | "
            f"F1@{opt['threshold']:.3f}={opt['f1']:.4f} (P={opt['precision']:.3f}, R={opt['recall']:.3f})"
        )
    print(f"\n[BEST MODEL] {DISPLAY_NAMES[best_model_name]} (saved to {best_model_path})")
    print(f"[TOP 5 RAW FEATURES] {perm_df.head(5)['feature'].tolist()}")
    return summary_payload


if __name__ == "__main__":
    evaluate_all_models()

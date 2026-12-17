"""Exploratory Data Analysis (EDA) script generating visual figures and summary stats.

Produces all required EDA visualizations in reports/figures/ and saves structured
dataset statistics in reports/eda_summary.json so both the report and the
Streamlit dashboard display verified, non-fabricated numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import (
    CAT_COLS,
    FIGURES_DIR,
    INT_COLS,
    REPORTS_DIR,
    TARGET_COL,
    load_dataset,
)

sns.set_theme(style="whitegrid", palette="muted")


def plot_target_distribution(df: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    """Plot click vs non-click counts and overall CTR."""
    counts = df[TARGET_COL].value_counts().sort_index()
    pcts = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    labels = ["No-Click (0)", "Click (1)"]
    colors = ["#4C72B0", "#DD8452"]
    bars = axes[0].bar(labels, [counts[0], counts[1]], color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Click vs Non-Click Impression Counts", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Impressions")
    for bar, cnt, pct in zip(bars, [counts[0], counts[1]], [pcts[0], pcts[1]]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + len(df) * 0.015,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts) * 1.18)

    # Stacked percentage bar showing CTR clearly
    axes[1].barh(["Dataset CTR"], [pcts[1]], color="#DD8452", label=f"Click ({pcts[1]:.2f}%)")
    axes[1].barh(
        ["Dataset CTR"],
        [pcts[0]],
        left=[pcts[1]],
        color="#4C72B0",
        label=f"No-Click ({pcts[0]:.2f}%)",
    )
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Percentage of Impressions (%)")
    axes[1].set_title("Overall Click-Through Rate (CTR) Share", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].text(pcts[1] / 2, 0, f"{pcts[1]:.2f}%", va="center", ha="center", color="white", fontweight="bold")
    axes[1].text(pcts[1] + pcts[0] / 2, 0, f"{pcts[0]:.2f}%", va="center", ha="center", color="white", fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_dir / "01_target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_rows": int(len(df)),
        "no_clicks": int(counts[0]),
        "clicks": int(counts[1]),
        "ctr_pct": round(float(pcts[1]), 4),
        "imbalance_ratio": round(float(counts[0] / counts[1]), 2),
    }


def plot_missing_values(df: pd.DataFrame, out_dir: Path) -> dict[str, float]:
    """Plot missing value percentage across all features."""
    missing_pct = (df[INT_COLS + CAT_COLS].isna().mean() * 100).sort_values(ascending=True)
    missing_nonzero = missing_pct[missing_pct > 0]

    fig, ax = plt.subplots(figsize=(10, max(5, len(missing_nonzero) * 0.32)))
    bar_colors = ["#C44E52" if c in INT_COLS else "#4C72B0" for c in missing_nonzero.index]
    bars = ax.barh(missing_nonzero.index, missing_nonzero.values, color=bar_colors, alpha=0.88)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Value Distribution (Features with >0% Missing)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 95)

    for bar, val in zip(bars, missing_nonzero.values):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#C44E52", label="Numerical (I1-I13)"),
        Patch(facecolor="#4C72B0", label="Categorical (C1-C26)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_dir / "02_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {k: round(float(v), 2) for k, v in missing_pct.to_dict().items()}


def plot_numerical_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot signed-log1p distributions of key numerical features split by click."""
    selected_cols = ["I1", "I2", "I5", "I6", "I7", "I9"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    for ax, col in zip(axes, selected_cols):
        sub = df[[col, TARGET_COL]].dropna().copy()
        sub["log_val"] = np.sign(sub[col]) * np.log1p(np.abs(sub[col]))

        sns.kdeplot(
            data=sub,
            x="log_val",
            hue=TARGET_COL,
            common_norm=False,
            fill=True,
            alpha=0.35,
            palette={0: "#4C72B0", 1: "#DD8452"},
            ax=ax,
        )
        ax.set_title(f"{col} (Signed log1p)", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"sign({col}) * log1p(|{col}|)")
        ax.set_ylabel("Density")
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("Click")

    fig.suptitle("Log-Transformed Numerical Feature Distributions by Click Outcome", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "03_numerical_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_numerical_correlation(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Spearman correlation heatmap across numerical features and click target."""
    corr_df = df[INT_COLS + [TARGET_COL]].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.5,
        vmax=0.8,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Spearman Rank Correlation: Numerical Features & Click Target", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "04_numerical_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_categorical_ctr(df: pd.DataFrame, out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Plot CTR across top categories of selected informative low/medium-cardinality features."""
    selected_cats = ["C9", "C20", "C6", "C17", "C23", "C14"]
    overall_ctr = df[TARGET_COL].mean() * 100
    cat_insights: dict[str, list[dict[str, Any]]] = {}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()

    for ax, col in zip(axes, selected_cats):
        tmp = pd.DataFrame({
            col: df[col].fillna("MISSING").astype(str),
            TARGET_COL: df[TARGET_COL],
        })
        top_cats = tmp[col].value_counts().head(8).index
        summary = (
            tmp[tmp[col].isin(top_cats)]
            .groupby(col)[TARGET_COL]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=True)
        )
        summary["ctr_pct"] = summary["mean"] * 100

        cat_insights[col] = [
            {"category": str(idx), "count": int(row["count"]), "ctr_pct": round(float(row["ctr_pct"]), 2)}
            for idx, row in summary.iterrows()
        ]

        bars = ax.barh(summary.index, summary["ctr_pct"], color="#55A868", alpha=0.85)
        ax.axvline(overall_ctr, color="#C44E52", linestyle="--", linewidth=1.3, label=f"Avg CTR ({overall_ctr:.1f}%)")
        ax.set_title(f"CTR by Top Categories in {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Click-Through Rate (%)")
        ax.set_xlim(0, max(summary["ctr_pct"].max() * 1.28, overall_ctr * 1.35))
        for bar, (_, row) in zip(bars, summary.iterrows()):
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{row['ctr_pct']:.1f}% (n={int(row['count']):,})",
                va="center",
                fontsize=8,
            )
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Click-Through Rate (CTR) Across Selected Categorical Features", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "05_categorical_ctr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return cat_insights


def run_eda() -> dict[str, Any]:
    """Run all EDA plots and write verified summary JSON."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(drop_duplicates=True)
    target_stats = plot_target_distribution(df, FIGURES_DIR)
    missing_stats = plot_missing_values(df, FIGURES_DIR)
    plot_numerical_distributions(df, FIGURES_DIR)
    plot_numerical_correlation(df, FIGURES_DIR)
    cat_insights = plot_categorical_ctr(df, FIGURES_DIR)

    # Top Spearman correlations with click
    num_corr_with_click = (
        df[INT_COLS].corrwith(df[TARGET_COL], method="spearman").dropna().round(4).to_dict()
    )

    summary = {
        "target_stats": target_stats,
        "missing_pct": missing_stats,
        "num_spearman_corr_with_click": num_corr_with_click,
        "categorical_ctr_samples": cat_insights,
    }
    summary_path = REPORTS_DIR / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[INFO] Saved 5 EDA figures to {FIGURES_DIR}")
    print(f"[INFO] Saved EDA summary JSON to {summary_path}")
    return summary


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary["target_stats"], indent=2))
    print("Top numerical Spearman correlations with click:", summary["num_spearman_corr_with_click"])

"""Data loading, leakage-free splitting, and scikit-learn preprocessing pipeline.

Key ML Engineering decisions:
1. Exact duplicates are removed before splitting to avoid train/test overlap.
2. Stratified 80/20 split is performed BEFORE fitting any imputer, scaler, or
   categorical encoder to strictly prevent data leakage.
3. Numerical features (I1-I13) are heavily right-skewed count variables (with I2
   allowing small negative values down to -2). A SignedLogTransformer handles
   skew safely while preserving NaNs for median imputation + missingness flags.
4. Categorical features (C1-C26) are anonymized hex hashes with cardinalities up
   to ~43k. OneHotEncoder with min_frequency and max_categories keeps frequent
   informative categories and groups rare/unseen hashes into an infrequent bucket.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "criteo_sample.csv.gz"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

INT_COLS: list[str] = [f"I{i}" for i in range(1, 14)]
CAT_COLS: list[str] = [f"C{i}" for i in range(1, 27)]
FEATURE_COLS: list[str] = INT_COLS + CAT_COLS
TARGET_COL = "click"


class SignedLogTransformer(BaseEstimator, TransformerMixin):
    """Apply sign(x) * log1p(|x|) while preserving NaNs for downstream imputation."""

    def fit(self, X: Any, y: Any = None) -> "SignedLogTransformer":
        """Stateless transformer; records feature names if available."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Transform numeric array with signed log1p, leaving NaNs intact."""
        arr = np.asarray(X, dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        valid_mask = ~np.isnan(arr)
        out[valid_mask] = np.sign(arr[valid_mask]) * np.log1p(np.abs(arr[valid_mask]))
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Preserve input feature names for downstream ColumnTransformer inspection."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(INT_COLS, dtype=object)


def load_dataset(path: Path = DATA_PATH, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load Criteo dataset with consistent dtypes and optional duplicate removal."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/inspect_data.py` first."
        )

    dtype_map: dict[str, Any] = {col: "string" for col in CAT_COLS}
    df = pd.read_csv(path, compression="gzip", dtype=dtype_map)

    # Ensure numerical and target dtypes are explicit
    for col in INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        if removed > 0:
            print(f"[INFO] Removed {removed} exact duplicate row(s). Remaining: {len(df):,}")

    # Convert pandas StringDtype to object with np.nan so sklearn handles missingness uniformly
    for col in CAT_COLS:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    return df


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train-test split preserving the target click rate."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    min_frequency: int = 50,
    max_categories: int = 30,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numerical & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("signed_log", SignedLogTransformer()),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    max_categories=max_categories,
                    sparse_output=True,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, INT_COLS),
            ("cat", categorical_pipeline, CAT_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.8,
    )
    return preprocessor


def extract_schema_metadata(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute training-only defaults and reference samples for UI inference."""
    num_defaults: dict[str, float] = {}
    num_bounds: dict[str, dict[str, float]] = {}
    for col in INT_COLS:
        series = X_train[col].dropna()
        num_defaults[col] = float(series.median()) if not series.empty else 0.0
        num_bounds[col] = {
            "min": float(series.min()) if not series.empty else 0.0,
            "p99": float(series.quantile(0.99)) if not series.empty else 100.0,
            "max": float(series.max()) if not series.empty else 1000.0,
        }

    cat_options: dict[str, list[str]] = {}
    cat_defaults: dict[str, str] = {}
    for col in CAT_COLS:
        filled = X_train[col].fillna("MISSING").astype(str)
        top_vals = filled.value_counts().head(20).index.tolist()
        if "MISSING" not in top_vals:
            top_vals.append("MISSING")
        cat_options[col] = top_vals
        cat_defaults[col] = top_vals[0]

    # Store 3 real test samples (high-engagement click, typical click, typical non-click) for UI presets
    test_with_y = X_test.copy()
    test_with_y[TARGET_COL] = y_test.values

    def _row_to_dict(row: pd.Series) -> dict[str, Any]:
        record: dict[str, Any] = {}
        for c in INT_COLS:
            val = row[c]
            record[c] = None if pd.isna(val) else float(val)
        for c in CAT_COLS:
            val = row[c]
            record[c] = "MISSING" if pd.isna(val) else str(val)
        record["actual_click"] = int(row[TARGET_COL])
        return record

    click_rows = test_with_y[test_with_y[TARGET_COL] == 1]
    noclick_rows = test_with_y[test_with_y[TARGET_COL] == 0]

    sample_presets = {
        "Sample Ad Impression (Clicked in Test Set)": _row_to_dict(click_rows.iloc[0]),
        "Sample Ad Impression (Not Clicked in Test Set)": _row_to_dict(noclick_rows.iloc[0]),
        "Another Clicked Impression (Test Set)": _row_to_dict(click_rows.iloc[5]),
    }

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_ctr": float(y_train.mean()),
        "test_ctr": float(y_test.mean()),
        "int_cols": INT_COLS,
        "cat_cols": CAT_COLS,
        "num_defaults": num_defaults,
        "num_bounds": num_bounds,
        "cat_options": cat_options,
        "cat_defaults": cat_defaults,
        "sample_presets": sample_presets,
    }


def save_schema_metadata(metadata: dict[str, Any], path: Path | None = None) -> Path:
    """Persist training-derived metadata JSON for inference and dashboard UI."""
    out_path = path or (MODELS_DIR / "schema_metadata.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out_path


if __name__ == "__main__":
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_train_test(df)
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    print(f"X_train shape (raw)        : {X_train.shape}")
    print(f"X_test shape  (raw)        : {X_test.shape}")
    print(f"X_train shape (transformed): {X_train_t.shape}")
    print(f"X_test shape  (transformed): {X_test_t.shape}")
    print(f"Train CTR                  : {y_train.mean() * 100:.2f}%")
    print(f"Test CTR                   : {y_test.mean() * 100:.2f}%")
    print(f"Encoded feature count      : {len(feature_names)}")

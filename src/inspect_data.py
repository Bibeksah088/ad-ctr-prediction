"""Download and inspect the Criteo Display Advertising Challenge sample dataset.

Stage 1 script: verifies the dataset structure, schema, missing values,
duplicates, feature cardinalities, and target class imbalance without
modifying the raw data.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import pandas as pd

DATA_URL = "https://maxhalford.github.io/files/datasets/criteo_sample.csv.gz"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "criteo_sample.csv.gz"

INT_COLS = [f"I{i}" for i in range(1, 14)]
CAT_COLS = [f"C{i}" for i in range(1, 27)]
TARGET_COL = "click"


def download_criteo_sample(url: str = DATA_URL, dest: Path = DATA_PATH) -> Path:
    """Download the Criteo 100k sample CSV.GZ if it does not already exist."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[INFO] Dataset already present at: {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
        return dest

    print(f"[INFO] Downloading Criteo sample from {url} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"[INFO] Saved to {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    return dest


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw Criteo sample dataset with explicit column types."""
    dtype_map: dict[str, str] = {col: "string" for col in CAT_COLS}
    df = pd.read_csv(path, compression="gzip", dtype=dtype_map)
    return df


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print detailed, verified statistics about the raw Criteo dataset."""
    n_rows, n_cols = df.shape
    print("\n" + "=" * 70)
    print("1. DATASET OVERVIEW")
    print("=" * 70)
    print(f"Rows (impressions) : {n_rows:,}")
    print(f"Total columns      : {n_cols} (1 target + {len(INT_COLS)} numerical + {len(CAT_COLS)} categorical)")
    print(f"Exact duplicates   : {df.duplicated().sum():,} rows ({df.duplicated().mean() * 100:.2f}%)")
    print(f"Memory usage       : {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")

    print("\n" + "=" * 70)
    print("2. TARGET VARIABLE (click) & CLASS IMBALANCE")
    print("=" * 70)
    counts = df[TARGET_COL].value_counts().sort_index()
    pcts = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
    for val in counts.index:
        label = "Click (1)" if val == 1 else "No-Click (0)"
        print(f"  {label:<14}: {counts[val]:>7,} rows ({pcts[val]:.2f}%)")
    imbalance_ratio = counts.get(0, 0) / max(counts.get(1, 1), 1)
    print(f"  Baseline CTR  : {pcts.get(1, 0):.2f}%")
    print(f"  Imbalance     : {imbalance_ratio:.2f} : 1 (non-clicks to clicks)")

    print("\n" + "=" * 70)
    print("3. NUMERICAL FEATURES (I1 - I13)")
    print("=" * 70)
    num_summary = pd.DataFrame({
        "dtype": df[INT_COLS].dtypes.astype(str),
        "missing_cnt": df[INT_COLS].isna().sum(),
        "missing_pct": (df[INT_COLS].isna().mean() * 100).round(2),
        "min": df[INT_COLS].min(),
        "median": df[INT_COLS].median(),
        "mean": df[INT_COLS].mean().round(2),
        "max": df[INT_COLS].max(),
    })
    print(num_summary.to_string())

    print("\n" + "=" * 70)
    print("4. CATEGORICAL FEATURES (C1 - C26)")
    print("=" * 70)
    cat_summary = pd.DataFrame({
        "missing_cnt": df[CAT_COLS].isna().sum(),
        "missing_pct": (df[CAT_COLS].isna().mean() * 100).round(2),
        "n_unique": df[CAT_COLS].nunique(dropna=True),
        "top_value": [df[c].mode(dropna=True).iloc[0] if df[c].notna().any() else None for c in CAT_COLS],
        "top_freq_pct": [
            round((df[c].value_counts(dropna=True).iloc[0] / max(df[c].notna().sum(), 1)) * 100, 2)
            if df[c].notna().any() else 0.0
            for c in CAT_COLS
        ],
    })
    print(cat_summary.to_string())

    print("\n" + "=" * 70)
    print("5. SAMPLE ROWS (FIRST 3)")
    print("=" * 70)
    print(df.head(3).to_string())


if __name__ == "__main__":
    dataset_path = download_criteo_sample()
    raw_df = load_raw_data(dataset_path)
    inspect_dataset(raw_df)

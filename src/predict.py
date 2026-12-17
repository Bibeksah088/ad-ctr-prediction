"""Inference module for AdCTR prediction.

Provides safe input validation, missing-value coercion, and click probability
prediction using the persisted best scikit-learn Pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import CAT_COLS, FEATURE_COLS, INT_COLS, MODELS_DIR

DEFAULT_THRESHOLD = 0.275


def load_model_and_metadata(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    metrics_path: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load persisted best model pipeline, schema metadata, and metrics summary."""
    m_path = model_path or (MODELS_DIR / "best_model.joblib")
    s_path = metadata_path or (MODELS_DIR / "schema_metadata.json")
    met_path = metrics_path or (MODELS_DIR / "metrics_summary.json")

    if not m_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {m_path}. Run `python -m src.train` and `python -m src.evaluate`."
        )

    pipeline = joblib.load(m_path)
    metadata = json.loads(s_path.read_text(encoding="utf-8")) if s_path.exists() else {}
    metrics = json.loads(met_path.read_text(encoding="utf-8")) if met_path.exists() else {}
    return pipeline, metadata, metrics


def sanitize_single_input(
    raw_features: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate and coerce a single impression dictionary into a 1-row DataFrame."""
    row: dict[str, Any] = {}
    num_defaults = (metadata or {}).get("num_defaults", {})

    for col in INT_COLS:
        val = raw_features.get(col, None)
        if val is None or (isinstance(val, str) and val.strip() in {"", "nan", "NaN", "None", "MISSING"}):
            row[col] = np.nan
        else:
            try:
                num_val = float(val)
                if np.isnan(num_val) or np.isinf(num_val):
                    row[col] = np.nan
                else:
                    row[col] = num_val
            except (TypeError, ValueError) as exc:
                default_v = num_defaults.get(col, "N/A")
                raise ValueError(
                    f"Invalid numeric value '{val}' for feature {col} (expected number or blank; train median={default_v})."
                ) from exc

    for col in CAT_COLS:
        val = raw_features.get(col, None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[col] = np.nan
        else:
            text = str(val).strip()
            row[col] = np.nan if text in {"", "nan", "NaN", "None", "MISSING"} else text

    return pd.DataFrame([row], columns=FEATURE_COLS)


def predict_ctr(
    raw_features: dict[str, Any],
    threshold: float | None = None,
    pipeline: Any | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict click probability (0-1) and binary click decision for one impression."""
    if pipeline is None:
        pipeline, metadata, metrics = load_model_and_metadata()

    if threshold is None:
        threshold = float((metrics or {}).get("best_optimal_threshold", DEFAULT_THRESHOLD))

    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}.")

    input_df = sanitize_single_input(raw_features, metadata=metadata)
    click_prob = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_click = int(click_prob >= threshold)

    if click_prob >= 0.45:
        tier = "High Click Propensity"
    elif click_prob >= threshold:
        tier = "Moderate Click Propensity (Above Threshold)"
    else:
        tier = "Low Click Propensity"

    return {
        "click_probability": round(click_prob, 4),
        "predicted_click": predicted_click,
        "prediction_label": "Click (1)" if predicted_click == 1 else "No-Click (0)",
        "threshold_used": round(float(threshold), 3),
        "propensity_tier": tier,
    }


if __name__ == "__main__":
    pipe, meta, met = load_model_and_metadata()
    presets = meta.get("sample_presets", {})
    for label, sample in presets.items():
        clean_sample = {k: v for k, v in sample.items() if k in FEATURE_COLS}
        res = predict_ctr(clean_sample, pipeline=pipe, metadata=meta, metrics=met)
        print(f"{label} -> actual={sample.get('actual_click')} | {res}")

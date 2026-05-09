#!/usr/bin/env python3
"""
Load model, scaler, label encoder, feature columns, and metadata from artifacts.
Provides fail‑safe fallbacks and clear error messages.

If this script fails:
- Ensure that train.py has been run successfully to create artifacts in /artifacts
- Check that all required files exist: model.joblib, scaler.pkl, label_encoder.joblib, metadata.json
- If feature_columns.joblib is missing, the script falls back to config.FEATURE_COLUMNS
- Verify that the artifacts are compatible (same feature columns as used in the API)
"""

from __future__ import annotations

import json
import logging
import sys
import os
from pathlib import Path

import joblib
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import (
    ARTIFACTS,
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_LABEL_ENCODER_PATH,
    DEFAULT_FEATURE_COLUMNS_PATH,
    FEATURE_COLUMNS,
)


def load_model(model_path: Path | None = None):
    """Load trained model (RandomForestClassifier) from disk."""
    path = model_path or DEFAULT_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found at {path}\n"
            "Please run scripts/train.py to generate the model artifacts."
        )
    try:
        model = joblib.load(path)
        # Basic validation: check if model has predict_proba method
        if not hasattr(model, "predict_proba"):
            raise ValueError(f"Loaded object from {path} has no predict_proba method.")
        logger.info(f"Model loaded from {path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {path}: {e}")


def load_scaler(scaler_path: Path | None = None) -> object:
    """Load StandardScaler fitted during training."""
    path = scaler_path or ARTIFACTS / "scaler.pkl"
    if not path.is_file():
        raise FileNotFoundError(
            f"Scaler not found at {path}\n"
            "Please run scripts/train.py to generate the scaler."
        )
    try:
        scaler = joblib.load(path)
        # Check that scaler is fitted (has mean_ attribute)
        if not hasattr(scaler, "mean_"):
            raise ValueError("Scaler does not appear to be fitted (missing mean_ attribute).")
        logger.info(f"Scaler loaded from {path}")
        return scaler
    except Exception as e:
        raise RuntimeError(f"Failed to load scaler from {path}: {e}")


def load_label_encoder(encoder_path: Path | None = None):
    """Load LabelEncoder that maps classes to integers."""
    path = encoder_path or DEFAULT_LABEL_ENCODER_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"LabelEncoder not found at {path}\n"
            "Please run scripts/train.py to generate the label encoder."
        )
    try:
        encoder = joblib.load(path)
        if not hasattr(encoder, "classes_"):
            raise ValueError("LabelEncoder does not have classes_ attribute.")
        logger.info(f"LabelEncoder loaded from {path}, classes: {encoder.classes_}")
        return encoder
    except Exception as e:
        raise RuntimeError(f"Failed to load label encoder from {path}: {e}")


def load_feature_columns(path: Path | None = None) -> list[str]:
    """Load list of feature column names used during training.
    Fallback to config.FEATURE_COLUMNS if file missing.
    """
    path = path or DEFAULT_FEATURE_COLUMNS_PATH
    if not path.is_file():
        logger.warning(
            f"Feature columns file not found at {path}. "
            f"Using config.FEATURE_COLUMNS as fallback."
        )
        return FEATURE_COLUMNS
    try:
        cols = joblib.load(path)
        if not isinstance(cols, list):
            raise ValueError(f"Loaded object is not a list: {type(cols)}")
        logger.info(f"Feature columns loaded from {path} ({len(cols)} columns)")
        return cols
    except Exception as e:
        logger.error(f"Failed to load feature columns from {path}: {e}")
        logger.warning("Falling back to config.FEATURE_COLUMNS")
        return FEATURE_COLUMNS


def load_metadata(metadata_path: Path | None = None) -> dict:
    """Load training metadata (metrics, feature columns, etc.)."""
    path = metadata_path or DEFAULT_METADATA_PATH
    if not path.is_file():
        logger.warning(
            f"Metadata file not found at {path}. Returning minimal metadata."
        )
        return {
            "feature_columns": load_feature_columns(),
            "model": "unknown",
            "note": "metadata.json missing; using defaults"
        }
    try:
        with open(path, encoding="utf-8") as f:
            metadata = json.load(f)
        logger.info(f"Metadata loaded from {path}")
        return metadata
    except Exception as e:
        logger.error(f"Failed to load metadata from {path}: {e}")
        return {
            "feature_columns": load_feature_columns(),
            "model": "unknown",
            "error": str(e)
        }


# Optional: convenience function to load all artifacts at once
def load_all_artifacts():
    """Load model, scaler, encoder, feature columns, and metadata in one call."""
    model = load_model()
    scaler = load_scaler()
    label_encoder = load_label_encoder()
    feature_columns = load_feature_columns()
    metadata = load_metadata()
    return model, scaler, label_encoder, feature_columns, metadata


# For testing / debugging
if __name__ == "__main__":
    try:
        print("Testing artifact loading...")
        model, scaler, encoder, cols, meta = load_all_artifacts()
        print(f"✓ Model type: {type(model).__name__}")
        print(f"✓ Scaler fitted: {hasattr(scaler, 'mean_')}")
        print(f"✓ LabelEncoder classes: {encoder.classes_}")
        print(f"✓ Feature columns count: {len(cols)}")
        print(f"✓ Metadata keys: {list(meta.keys())}")
    except Exception as e:
        print(f"✗ Failed: {e}")
        sys.exit(1)

#!/usr/bin/env python3
"""
Train NBA player trade value classifier.
Merges aggregated features from Spark (cold storage) and DuckDB online features,
then trains a RandomForest classifier to predict underpaid/fairly_paid/overpaid.

If this script fails:
- Check that Spark features exist at SPARK_FEATURES_DIR (run aggregate_to_spark.py)
- Check that DuckDB online features exist (run load_duckdb.py)
- Verify that both parquet files contain 'target_label' and all FEATURE_COLUMNS
- Look at the log file for detailed error messages

Usage: python scripts/train.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Configure logging
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "train.log"),
    ],
)
logger = logging.getLogger(__name__)

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    ARTIFACTS,
    DUCKDB_FEATURES_DIR,
    SPARK_FEATURES_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_LABEL_ENCODER_PATH,
    DEFAULT_FEATURE_COLUMNS_PATH,
    DEFAULT_METADATA_PATH,
    FEATURE_COLUMNS,
)


def load_and_merge_features() -> pd.DataFrame:
    """Load Spark and DuckDB parquets, merge on player_id and season."""
    # Validate Spark features
    if not SPARK_FEATURES_DIR.exists():
        raise FileNotFoundError(
            f"Spark features directory not found: {SPARK_FEATURES_DIR}\n"
            "Please run aggregate_to_spark.py first."
        )
    spark_files = list(SPARK_FEATURES_DIR.glob("*.parquet"))
    if not spark_files:
        raise FileNotFoundError(f"No parquet files in {SPARK_FEATURES_DIR}")
    spark_df = pd.read_parquet(spark_files[0])
    logger.info(f"Loaded Spark features: {spark_df.shape[0]} rows, {spark_df.shape[1]} cols")

    # Validate DuckDB online features
    duckdb_parquet = DUCKDB_FEATURES_DIR / "player_online_features.parquet"
    if not duckdb_parquet.is_file():
        raise FileNotFoundError(
            f"DuckDB features not found: {duckdb_parquet}\n"
            "Please run load_duckdb.py first."
        )
    duckdb_df = pd.read_parquet(duckdb_parquet)
    logger.info(f"Loaded DuckDB features: {duckdb_df.shape[0]} rows, {duckdb_df.shape[1]} cols")

    # Convert keys to string for safe merge
    spark_df["player_id"] = spark_df["player_id"].astype(str)
    spark_df["season"] = spark_df["season"].astype(str)
    duckdb_df["player_id"] = duckdb_df["player_id"].astype(str)
    duckdb_df["season"] = duckdb_df["season"].astype(str)

    merged = pd.merge(
        spark_df,
        duckdb_df,
        on=["player_id", "player_name", "season"],
        how="inner"
    )
    if merged.empty:
        raise ValueError("Merged DataFrame is empty. No common players/seasons between Spark and DuckDB features.")
    logger.info(f"Merged dataset: {merged.shape[0]} rows, {merged.shape[1]} columns")
    return merged


def prepare_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Extract feature matrix X and target y, fill missing values.""" # noqa: E501
    if "target_label" not in df.columns:
        raise KeyError(
            "Column 'target_label' not found in merged data. "
            "Run aggregate_to_spark.py to generate target labels."
        )

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise KeyError(f"Missing feature columns in merged data: {missing_features}")

    X = df[FEATURE_COLUMNS].copy()
    y = df["target_label"].copy()

    # Fill missing values with median (if any)
    for col in X.columns:
        if X[col].isnull().any():
            median_val = X[col].median()
            X[col].fillna(median_val, inplace=True)
            logger.info(f"Filled missing values in {col} with median = {median_val:.3f}")

    return X, y, FEATURE_COLUMNS


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int,
) -> tuple[object, StandardScaler, LabelEncoder]:
    """Train RandomForest classifier, return model, scaler, label encoder."""
    label_enc = LabelEncoder()
    y_train_enc = label_enc.fit_transform(y_train)
    y_test_enc = label_enc.transform(y_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=random_state,
        class_weight="balanced",
    )
    model.fit(X_train_scaled, y_train_enc)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test_enc, y_pred)
    f1 = f1_score(y_test_enc, y_pred, average="macro")

    logger.info("\nClassification Report (test):")
    logger.info("\n" + classification_report(y_test_enc, y_pred, target_names=label_enc.classes_))
    logger.info(f"Test accuracy: {acc:.4f}, Macro F1: {f1:.4f}")

    model.metrics_ = {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "class_labels": label_enc.classes_.tolist(),
    }
    return model, scaler, label_enc


def save_artifacts(
    model: object,
    scaler: StandardScaler,
    label_enc: LabelEncoder,
    feature_cols: list[str],
    metadata: dict,
) -> None:
    """Save model, scaler, encoder, feature columns, and metadata."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, DEFAULT_MODEL_PATH)
    joblib.dump(scaler, ARTIFACTS / "scaler.pkl")
    joblib.dump(label_enc, DEFAULT_LABEL_ENCODER_PATH)
    joblib.dump(feature_cols, DEFAULT_FEATURE_COLUMNS_PATH)

    with open(DEFAULT_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"Artifacts saved to {ARTIFACTS}:")
    logger.info(f"  - Model: {DEFAULT_MODEL_PATH}")
    logger.info(f"  - Scaler: {ARTIFACTS / 'scaler.pkl'}")
    logger.info(f"  - LabelEncoder: {DEFAULT_LABEL_ENCODER_PATH}")
    logger.info(f"  - Feature columns: {DEFAULT_FEATURE_COLUMNS_PATH}")
    logger.info(f"  - Metadata: {DEFAULT_METADATA_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NBA trade value classifier")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    try:
        logger.info("=== Loading and merging features ===")
        df = load_and_merge_features()

        X, y, feature_cols = prepare_features_target(df)

        # Split with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=args.seed,
            stratify=y,
        )
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

        logger.info("=== Training model ===")
        model, scaler, label_enc = train_model(
            X_train, y_train, X_test, y_test, args.seed
        )

        metadata = {
            "model_type": "RandomForestClassifier",
            "n_estimators": 100,
            "max_depth": 10,
            "feature_columns": feature_cols,
            "train_shape": X_train.shape,
            "test_shape": X_test.shape,
            "metrics": model.metrics_,
            "random_seed": args.seed,
            "spark_features_path": str(SPARK_FEATURES_DIR),
            "duckdb_features_path": str(DUCKDB_FEATURES_DIR),
        }

        save_artifacts(model, scaler, label_enc, feature_cols, metadata)
        logger.info("Training completed successfully.")

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

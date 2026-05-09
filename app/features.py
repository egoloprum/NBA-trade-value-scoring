#!/usr/bin/env python3
"""
Feature loading and merging for NBA trade value prediction.
Loads Spark aggregated features (cold storage) and DuckDB online features (operational)
into memory for fast API access. Provides functions to get feature vectors,
batch scoring, and historical snapshot loading.

If this script fails:
- Check that Spark features directory exists (run aggregate_to_spark.py)
- Check that DuckDB parquet exists (run load_duckdb.py)
- Verify that both parquet files contain player_id and required columns
- Ensure Feature columns (FEATURE_COLUMNS) match those used during training
- Look at the log file (../logs/features.log) for details
"""

from __future__ import annotations

import logging
import sys
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd

# Configure logging
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "features.log"),
    ],
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import (
    DUCKDB_FEATURES_DIR,
    SPARK_FEATURES_DIR,
    FEATURE_COLUMNS,
)

_spark_df: pd.DataFrame | None = None
_duckdb_df: pd.DataFrame | None = None


def init_feature_sources(
    spark_parquet: Optional[Path] = None,
    duckdb_parquet: Optional[Path] = None,
) -> None:
    """
    Load Spark and DuckDB parquets into memory, set player_id as string index.
    Logs warnings if fallbacks are used.
    """
    global _spark_df, _duckdb_df
    sp = spark_parquet or SPARK_FEATURES_DIR
    duck_path = duckdb_parquet or (DUCKDB_FEATURES_DIR / "player_online_features.parquet")

    # --- Load Spark data ---
    logger.info(f"Loading Spark features from {sp}")
    if sp.is_dir():
        spark_paths = list(sp.glob("*.parquet"))
        if not spark_paths:
            raise FileNotFoundError(f"No parquet files in Spark features dir: {sp}")
        _spark_df = pd.read_parquet(spark_paths[0])
        logger.info(f"Loaded Spark parquet: {spark_paths[0]}")
    else:
        _spark_df = pd.read_parquet(sp)
        logger.info(f"Loaded Spark single file: {sp}")

    # Convert player_id to string and set index
    _spark_df["player_id"] = _spark_df["player_id"].astype(str)
    _spark_df.set_index("player_id", inplace=True)
    logger.info(f"Spark features shape: {_spark_df.shape}, index type: {_spark_df.index.dtype}")

    # --- Load DuckDB data ---
    logger.info(f"Loading DuckDB features from {duck_path}")
    if not duck_path.exists():
        raise FileNotFoundError(f"DuckDB features missing: {duck_path}")
    _duckdb_df = pd.read_parquet(duck_path)
    _duckdb_df["player_id"] = _duckdb_df["player_id"].astype(str)
    _duckdb_df.set_index("player_id", inplace=True)
    logger.info(f"DuckDB features shape: {_duckdb_df.shape}, index type: {_duckdb_df.index.dtype}")

    # Check for missing feature columns in either source
    spark_missing = [c for c in FEATURE_COLUMNS if c not in _spark_df.columns]
    duck_missing = [c for c in FEATURE_COLUMNS if c not in _duckdb_df.columns]
    if spark_missing:
        logger.warning(f"Spark missing feature columns: {spark_missing} (will fill with 0)")
    if duck_missing:
        logger.warning(f"DuckDB missing feature columns: {duck_missing} (will fill with 0)")


def get_player_features(
    player_id: str,
    override_features: Optional[dict[str, float]] = None,
) -> tuple[list[float], dict[str, str]]:
    """
    Retrieve feature vector for a single player.
    Returns (feature_vector, sources_info).
    """
    if _spark_df is None or _duckdb_df is None:
        raise RuntimeError(
            "Feature sources not initialized. Call init_feature_sources() first."
        )

    pid = str(player_id)
    source_info: dict[str, str] = {}

    # --- Get Spark aggregates ---
    if pid not in _spark_df.index:
        raise KeyError(
            f"Player {pid} not found in Spark aggregated features. "
            f"Available players: {list(_spark_df.index[:5])}..."
        )
    spark_row = _spark_df.loc[pid]
    if isinstance(spark_row, pd.DataFrame):
        spark_row = spark_row.iloc[0]
    source_info["Spark"] = str(SPARK_FEATURES_DIR)

    # --- Get DuckDB online features (fallback to zeros if missing) ---
    if pid in _duckdb_df.index:
        duck_row = _duckdb_df.loc[pid]
        if isinstance(duck_row, pd.DataFrame):
            duck_row = duck_row.iloc[0]
        source_info["DuckDB"] = str(DUCKDB_FEATURES_DIR)
    else:
        logger.warning(f"Player {pid} not found in DuckDB features, using zeros")
        duck_row = pd.Series(index=_duckdb_df.columns, dtype=float)
        duck_row[:] = 0.0
        source_info["DuckDB"] = "defaults (missing)"

    # --- Merge feature values ---
    combined = {}
    for col in FEATURE_COLUMNS:
        # Prefer Spark, fallback to DuckDB, then 0
        if col in spark_row.index:
            val = spark_row[col]
        elif col in duck_row.index:
            val = duck_row[col]
        else:
            logger.warning(f"Feature {col} missing from both sources, using 0")
            val = 0.0
        combined[col] = float(val)

    # --- Apply overrides ---
    if override_features:
        for k, v in override_features.items():
            if k in combined:
                combined[k] = float(v)
                source_info[f"override_{k}"] = "request"
            else:
                logger.warning(f"Override key {k} not a valid feature column, ignored")

    # Return vector in correct order
    vec = [combined[col] for col in FEATURE_COLUMNS]
    return vec, source_info


def batch_get_features(
    player_ids: list[str]
) -> tuple[list[list[float]], list[dict[str, str]]]:
    """Batch version of get_player_features (without per-player overrides)."""
    vectors: list[list[float]] = []
    sources_list: list[dict[str, str]] = []
    for pid in player_ids:
        vec, src = get_player_features(pid, override_features=None)
        vectors.append(vec)
        sources_list.append(src)
    return vectors, sources_list


def load_snapshot(as_of_date: str) -> pd.DataFrame:
    """Load historical snapshot from data/snapshots."""
    snap_path = Path("data/snapshots") / f"features_asof_{as_of_date}.parquet"
    if not snap_path.exists():
        # Try directory format (old Spark output)
        dir_path = Path("data/snapshots") / f"features_asof_{as_of_date}.parquet/"
        if dir_path.exists():
            # Merge all parts if directory
            return pd.read_parquet(dir_path)
        raise FileNotFoundError(
            f"No snapshot found for date {as_of_date}. "
            f"Please run scripts/build_snapshot.py --as-of {as_of_date}"
        )
    return pd.read_parquet(snap_path)


def vectors_from_snapshot(
    df: pd.DataFrame,
    player_ids: list[str]
) -> tuple[list[list[float]], list[str]]:
    """Extract feature vectors from a snapshot DataFrame."""
    if df.empty:
        raise ValueError("Snapshot DataFrame is empty")
    if "player_id" not in df.columns:
        raise KeyError("Snapshot missing 'player_id' column")

    df = df.set_index("player_id")
    df.index = df.index.astype(str)  # ensure string index
    vecs: list[list[float]] = []
    found: list[str] = []
    for pid in player_ids:
        pid_str = str(pid)
        if pid_str not in df.index:
            logger.warning(f"Player {pid_str} not in snapshot, skipping")
            continue
        row = df.loc[pid_str]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        # Ensure all feature columns exist, fill missing with 0
        vec = []
        for col in FEATURE_COLUMNS:
            try:
                val = row[col]
            except (KeyError, IndexError):
                logger.warning(f"Missing {col} in snapshot for player {pid_str}, using 0")
                val = 0.0
            vec.append(float(val))
        vecs.append(vec)
        found.append(pid_str)
    return vecs, found

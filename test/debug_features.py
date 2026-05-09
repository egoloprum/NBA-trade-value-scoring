#!/usr/bin/env python3
"""Debug feature loading to see what player IDs are in Spark and DuckDB."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import init_feature_sources, get_player_features
from config import SPARK_FEATURES_DIR, DUCKDB_FEATURES_DIR
import pandas as pd

def main():
    # Load data directly to see content
    print("=== Checking Spark Parquet ===")
    spark_files = list(SPARK_FEATURES_DIR.glob("*.parquet"))
    if spark_files:
        df = pd.read_parquet(spark_files[0])
        print(f"Columns: {df.columns.tolist()}")
        print(f"Shape: {df.shape}")
        print(f"First few player_id values:\n{df['player_id'].head(10)}")
        print(f"Player ID types: {df['player_id'].dtype}")
    else:
        print(f"No parquet in {SPARK_FEATURES_DIR}")

    print("\n=== Checking DuckDB Parquet ===")
    duck_path = DUCKDB_FEATURES_DIR / "player_online_features.parquet"
    if duck_path.exists():
        duck_df = pd.read_parquet(duck_path)
        print(f"Columns: {duck_df.columns.tolist()}")
        print(f"Shape: {duck_df.shape}")
        print(f"First few player_id values:\n{duck_df['player_id'].head(10)}")
        print(f"Player ID types: {duck_df['player_id'].dtype}")
    else:
        print(f"Missing {duck_path}")

    print("\n=== Initializing feature sources ===")
    try:
        init_feature_sources()
        from app.features import _spark_df, _duckdb_df
        print(f"Spark index: {type(_spark_df.index)}, first few index values: {list(_spark_df.index[:5])}")
        print(f"DuckDB index: {type(_duckdb_df.index)}, first few: {list(_duckdb_df.index[:5])}")
    except Exception as e:
        print(f"Init failed: {e}")
        return

    # Try to get a known player ID
    test_id = "1628966"  # from earlier output
    print(f"\n=== Testing get_player_features for {test_id} ===")
    try:
        vec, src = get_player_features(test_id)
        print(f"Success! Vector length {len(vec)}")
        print(f"Sources: {src}")
    except KeyError as e:
        print(f"KeyError: {e}")

if __name__ == "__main__":
    main()

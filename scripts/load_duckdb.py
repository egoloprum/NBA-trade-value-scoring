#!/usr/bin/env python3
"""
Load raw NBA data into DuckDB, compute online features (real‑time),
and save as Parquet for operational storage.

If this script fails:
- Check that the raw CSV exists at DATA_RAW / "nba_trade_value_dataset_full.csv"
- Verify that the CSV contains the required columns (usage_rate, true_shooting_pct, injury_risk, market_size)
- Ensure DuckDB is installed and the features directory is writable
- Look at the log file (../logs/duckdb_load.log) for details
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

# Configure logging
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "duckdb_load.log"),
    ],
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DUCKDB_FEATURES_DIR, DATA_RAW  # noqa: E402
from lib import _require_python  # noqa: E402


def connect_db():
    """Create or connect to DuckDB database in the features directory."""
    DUCKDB_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    db_path = DUCKDB_FEATURES_DIR / "features.duckdb"
    try:
        con = duckdb.connect(str(db_path))
        logger.info(f"Connected to DuckDB at {db_path}")
        return con
    except Exception as e:
        logger.error(f"Failed to connect to DuckDB: {e}")
        raise


def validate_csv(csv_path: Path) -> None:
    """Check that the CSV exists and is readable."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Raw data CSV not found: {csv_path}")
    # Quick check: read first few rows to ensure it's not empty
    try:
        sample = pd.read_csv(csv_path, nrows=5)
        if sample.empty:
            raise ValueError("CSV file is empty")
        logger.info(f"CSV validation OK: {csv_path} ({len(sample)} sample rows)")
    except Exception as e:
        raise RuntimeError(f"CSV validation failed: {e}")


def safe_cast_to_double(value):
    """Helper for SQL: try cast market_size to double, fallback to NULL."""
    # In DuckDB we use TRY_CAST, but we'll also handle in SQL
    return value


def main():
    _require_python()
    con = None
    try:
        # 1. Validate input CSV
        csv_path = DATA_RAW / "nba_trade_value_dataset_full.csv"
        validate_csv(csv_path)

        # 2. Connect to DuckDB
        con = connect_db()

        # 3. Create table from CSV with error handling
        logger.info(f"Loading CSV into table player_stats from {csv_path}")
        con.execute(f"""
            CREATE OR REPLACE TABLE player_stats AS
            SELECT *
            FROM read_csv_auto('{csv_path}')
        """)

        # Check if table has rows
        row_count = con.execute("SELECT COUNT(*) FROM player_stats").fetchone()[0]
        if row_count == 0:
            raise RuntimeError("player_stats table is empty after loading CSV")
        logger.info(f"Loaded {row_count} rows into player_stats")

        # 4. Create online features table with robust type conversions
        #    Use TRY_CAST for market_size (string to double) and handle NULLs
        logger.info("Creating player_online_features table")
        con.execute("""
            CREATE OR REPLACE TABLE player_online_features AS
            SELECT
                player_id,
                player_name,
                season,
                ROUND(COALESCE(usage_rate, 0), 3) AS current_usage_rate,
                ROUND(COALESCE(true_shooting_pct, 0), 3) AS current_true_shooting_pct,
                ROUND(COALESCE(injury_risk, 0), 3) AS current_injury_risk,
                -- market_size is string; convert to double, default 0 if fails
                ROUND(
                    COALESCE(TRY_CAST(market_size AS DOUBLE), 0) * COALESCE(usage_rate, 0),
                    3
                ) AS current_market_pressure
            FROM player_stats
        """)

        # Verify online features have data
        online_count = con.execute("SELECT COUNT(*) FROM player_online_features").fetchone()[0]
        if online_count == 0:
            raise RuntimeError("player_online_features table is empty")
        logger.info(f"Created {online_count} rows in player_online_features")

        # 5. Export to Parquet
        out_parquet = DUCKDB_FEATURES_DIR / "player_online_features.parquet"
        logger.info(f"Exporting to Parquet: {out_parquet}")
        con.execute(f"""
            COPY player_online_features
            TO '{out_parquet}'
            (FORMAT PARQUET)
        """)

        # Verify Parquet file was created
        if not out_parquet.exists():
            raise RuntimeError(f"Parquet file was not created at {out_parquet}")
        file_size = out_parquet.stat().st_size
        logger.info(f"Parquet file created, size: {file_size} bytes")

        logger.info("Feature aggregation completed successfully.")
        logger.info(f"Output: {DUCKDB_FEATURES_DIR}")

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)
    finally:
        if con:
            con.close()
            logger.info("DuckDB connection closed.")


if __name__ == "__main__":
    main()

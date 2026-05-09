#!/usr/bin/env python3
"""
Point-in-time snapshot of full feature vectors for NBA players as of a given date.
Saves to Parquet for historical scoring.

If this script fails:
- Check that the raw CSV exists at DATA_RAW / "nba_trade_value_dataset_full.csv"
- Verify that the CSV contains all required columns (see REQUIRED_COLUMNS)
- Ensure Spark is properly installed and JAVA_HOME is set
- Verify the --as-of date format is YYYY-MM-DD
- Look at the log file for detailed error messages

Usage: python scripts/build_snapshot.py --as-of 2023-01-15 [--raw-csv path/to/csv]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pyspark.sql import SparkSession, functions as F, Window
from pyspark.sql.types import DoubleType
from pyspark.sql.utils import AnalysisException

# Configure logging
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "build_snapshot.log"),
    ],
)
logger = logging.getLogger(__name__)

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_RAW, DATA_SNAPSHOTS, FEATURE_COLUMNS  # noqa: E402

# Required columns in input CSV
REQUIRED_COLUMNS = {
    "player_id", "player_name", "season", "PTS", "true_shooting_pct",
    "AST", "usage_rate", "off_rating", "def_rating", "games_played",
    "team_win_pct", "team_pace", "REB", "STL", "BLK", "salary_millions",
    "minutes", "market_size", "injury_risk"
}


def build_spark() -> SparkSession:
    """Create and return a Spark session with local warehouse."""
    warehouse = ROOT / "spark-warehouse"
    warehouse.mkdir(parents=True, exist_ok=True)
    logger.info(f"Spark warehouse at {warehouse}")
    return (
        SparkSession.builder
        .appName("NBA_Snapshot")
        .master("local[*]")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .getOrCreate()
    )


def validate_input_data(df, csv_path: Path) -> None:
    """Check that the DataFrame contains all required columns."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV {csv_path} is missing required columns: {missing}\n"
            f"Available columns: {sorted(df.columns)}"
        )


def main():
    parser = argparse.ArgumentParser(description="Build historical snapshot")
    parser.add_argument("--as-of", required=True, help="YYYY-MM-DD")
    parser.add_argument("--raw-csv", help="Path to raw CSV (default: data/raw/nba_trade_value_dataset_full.csv)")
    args = parser.parse_args()

    as_of_date = args.as_of
    csv_path = Path(args.raw_csv) if args.raw_csv else (DATA_RAW / "nba_trade_value_dataset_full.csv")

    # 1. Validate CSV exists
    if not csv_path.is_file():
        logger.error(f"Raw data not found: {csv_path}")
        logger.error("Please run generate_data.py or fetch_initial_data.py to create the CSV.")
        sys.exit(1)

    # 2. Parse cutoff year from as_of_date
    try:
        cutoff_year = int(as_of_date.split("-")[0])
    except (ValueError, IndexError):
        logger.error(f"Invalid as_of_date format: {as_of_date}. Expected YYYY-MM-DD")
        sys.exit(2)

    logger.info(f"Building snapshot as of {as_of_date}, cutoff year = {cutoff_year}")

    spark = None
    try:
        spark = build_spark()
        logger.info(f"Reading CSV: {csv_path}")

        # 3. Read CSV
        df = spark.read.csv(str(csv_path), header=True, inferSchema=True)
        logger.info(f"Loaded {df.count()} rows, columns: {df.columns}")

        # 4. Validate columns
        validate_input_data(df, csv_path)

        # 5. Derive season start year from "2023-2024" format and filter
        df = df.withColumn("season_start_year",
                           F.split(F.col("season"), "-")[0].cast("int"))
        before_count = df.count()
        df = df.filter(F.col("season_start_year") <= cutoff_year)
        after_count = df.count()
        logger.info(f"Filtered to seasons <= {cutoff_year}: {after_count} rows (from {before_count})")
        if after_count == 0:
            raise RuntimeError(f"No data for seasons <= {cutoff_year}. Check your --as-of date.")

        # 6. Compute aggregated features (same as aggregate_to_spark.py)
        # Use simple division (safe since denominator is constant 82 or non-zero salary)
        feature_df = df.withColumn(
            "scoring_efficiency",
            F.round(F.col("PTS") * F.col("true_shooting_pct"), 3)
        ).withColumn(
            "playmaking_impact",
            F.round(F.col("AST") * F.col("usage_rate"), 3)
        ).withColumn(
            "two_way_index",
            F.round(F.col("off_rating") - F.col("def_rating"), 3)
        ).withColumn(
            "availability_score",
            F.round(F.col("games_played") / 82, 3)
        ).withColumn(
            "team_context_score",
            F.round(F.col("team_win_pct") * F.col("team_pace"), 3)
        ).withColumn(
            "player_value_score",
            F.round(
                (F.col("PTS") * 1.0) +
                (F.col("REB") * 0.7) +
                (F.col("AST") * 1.2) +
                (F.col("STL") * 1.5) +
                (F.col("BLK") * 1.5) +
                (F.col("off_rating") * 0.3) -
                (F.col("def_rating") * 0.2),
                3
            )
        )

        aggregated = feature_df.groupBy("player_id", "player_name").agg(
            F.avg("scoring_efficiency").alias("avg_scoring_efficiency"),
            F.avg("playmaking_impact").alias("avg_playmaking_impact"),
            F.avg("two_way_index").alias("avg_two_way_index"),
            F.avg("availability_score").alias("avg_availability_score"),
            F.avg("team_context_score").alias("avg_team_context_score"),
            F.avg("player_value_score").alias("avg_player_value_score"),
            F.avg("salary_millions").alias("avg_salary"),
            F.sum("minutes").alias("total_minutes")
        )

        # Safe division: avoid division by zero in value_to_salary_ratio
        aggregated = aggregated.withColumn(
            "value_to_salary_ratio",
            F.round(F.when(F.col("avg_salary") == 0, 0.0)
                    .otherwise(F.col("avg_player_value_score") / F.col("avg_salary")), 5)
        )

        # 7. Get latest season online features per player
        window = Window.partitionBy("player_id").orderBy(F.col("season_start_year").desc())
        latest = df.withColumn("rn", F.row_number().over(window)) \
                   .filter(F.col("rn") == 1) \
                   .select(
                       "player_id",
                       "player_name",
                       F.col("usage_rate").alias("current_usage_rate"),
                       F.col("true_shooting_pct").alias("current_true_shooting_pct"),
                       F.col("injury_risk").alias("current_injury_risk"),
                       F.col("market_size").cast(DoubleType()).alias("market_size_num")
                   )
        latest = latest.withColumn(
            "current_market_pressure",
            F.round(F.col("market_size_num") * F.col("current_usage_rate"), 3)
        ).drop("market_size_num")

        # 8. Join and fill missing online features with 0
        snapshot = aggregated.join(latest, on=["player_id", "player_name"], how="left")
        for col in ["current_usage_rate", "current_true_shooting_pct", "current_injury_risk", "current_market_pressure"]:
            snapshot = snapshot.withColumn(col, F.coalesce(F.col(col), F.lit(0.0)))

        # 9. Ensure all FEATURE_COLUMNS exist (add missing as 0)
        for col in FEATURE_COLUMNS:
            if col not in snapshot.columns:
                snapshot = snapshot.withColumn(col, F.lit(0.0))
                logger.warning(f"Added missing feature column {col} with default 0")

        snapshot = snapshot.select(*FEATURE_COLUMNS, "player_id", "player_name")

        # 10. Save snapshot
        DATA_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        out_path = DATA_SNAPSHOTS / f"features_asof_{as_of_date}.parquet"
        snapshot.write.mode("overwrite").parquet(str(out_path))
        count = snapshot.count()
        logger.info(f"Snapshot as_of={as_of_date}: {count} players -> {out_path}")

    except AnalysisException as e:
        logger.error(f"Spark analysis error: {e}")
        logger.error("Possible causes: malformed CSV, missing columns, or Spark configuration issue.")
        sys.exit(3)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(4)
    finally:
        if spark:
            spark.stop()
            logger.info("Spark session stopped.")


if __name__ == "__main__":
    main()

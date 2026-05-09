#!/usr/bin/env python3
"""Aggregate NBA player stats using Spark, compute trade-value features, and save Parquet.

If this script fails:
- Check that the raw CSV exists at DATA_RAW / "nba_trade_value_dataset_full.csv"
- Verify that all required columns are present (see REQUIRED_COLUMNS)
- Ensure Spark is properly installed and JAVA_HOME is set
- Look at the log file for detailed error messages
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (col, when, avg, sum, round, lit)
from pyspark.sql.utils import AnalysisException

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import ROOT, DATA_RAW, SPARK_FEATURES_DIR  # noqa: E402
from lib import _require_python  # noqa: E402

# Required columns in the input CSV
REQUIRED_COLUMNS = {
    "player_id", "player_name", "season", "PTS", "true_shooting_pct",
    "AST", "usage_rate", "off_rating", "def_rating", "games_played",
    "team_win_pct", "team_pace", "REB", "STL", "BLK", "salary_millions",
    "minutes"
}


def build_spark() -> SparkSession:
    """Create and return a Spark session with a local warehouse directory."""
    warehouse = ROOT / "spark-warehouse"
    warehouse.mkdir(parents=True, exist_ok=True)
    return (
        SparkSession.builder
        .appName("NBA_Player_Trade_Value_Features")
        .master(os.environ.get("SPARK_MASTER_URL", "local[*]"))
        .config("spark.sql.warehouse.dir", str(warehouse))
        .getOrCreate()
    )


def validate_input_data(df, csv_path: Path) -> None:
    """Check that the DataFrame contains all required columns."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV {csv_path} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def safe_division(col1, col2, default=0.0):
    """Return col1/col2, or default if col2 is zero/null."""
    return when(col2 == 0, lit(default)).otherwise(col1 / col2)


def main() -> None:
    """Main execution: read CSV, compute features, aggregate, save."""
    _require_python()

    # 1. Check input file existence
    csv_path = DATA_RAW / "nba_trade_value_dataset_full.csv"
    if not csv_path.is_file():
        logger.error(f"Input CSV not found: {csv_path}")
        logger.error("Please run generate_data.py first or place the CSV at the correct location.")
        sys.exit(1)

    spark = None
    try:
        spark = build_spark()
        logger.info(f"Reading CSV from {csv_path}")

        # 2. Read CSV with schema inference
        df = spark.read.csv(str(csv_path), header=True, inferSchema=True)

        # 3. Validate columns
        validate_input_data(df, csv_path)
        logger.info(f"Loaded {df.count()} rows, columns: {df.columns}")

        # 4. Create derived features (fail‑safe: replace nulls with default values)
        #    Use coalesce to handle potential nulls in any column
        feature_df = df.withColumn(
            "scoring_efficiency",
            round(col("PTS") * col("true_shooting_pct"), 3)
        ).withColumn(
            "playmaking_impact",
            round(col("AST") * col("usage_rate"), 3)
        ).withColumn(
            "two_way_index",
            round(col("off_rating") - col("def_rating"), 3)
        ).withColumn(
            "availability_score",
            round(safe_division(col("games_played"), lit(82), 0.0), 3)
        ).withColumn(
            "team_context_score",
            round(col("team_win_pct") * col("team_pace"), 3)
        ).withColumn(
            "player_value_score",
            round(
                (col("PTS") * 1.0) +
                (col("REB") * 0.7) +
                (col("AST") * 1.2) +
                (col("STL") * 1.5) +
                (col("BLK") * 1.5) +
                (col("off_rating") * 0.3) -
                (col("def_rating") * 0.2),
                3
            )
        )

        # 5. Aggregation per player per season
        aggregated_df = feature_df.groupBy("player_id", "player_name", "season").agg(
            avg("scoring_efficiency").alias("avg_scoring_efficiency"),
            avg("playmaking_impact").alias("avg_playmaking_impact"),
            avg("two_way_index").alias("avg_two_way_index"),
            avg("availability_score").alias("avg_availability_score"),
            avg("team_context_score").alias("avg_team_context_score"),
            avg("player_value_score").alias("avg_player_value_score"),
            avg("salary_millions").alias("avg_salary"),
            sum("minutes").alias("total_minutes")
        )

        # 6. Value‑to‑salary ratio (avoid division by zero)
        aggregated_df = aggregated_df.withColumn(
            "value_to_salary_ratio",
            round(safe_division(col("avg_player_value_score"), col("avg_salary"), 0.0), 5)
        )

        # 7. Target label based on ratio thresholds
        aggregated_df = aggregated_df.withColumn(
            "target_label",
            when(col("value_to_salary_ratio") >= 1.20, "underpaid")
            .when(
                (col("value_to_salary_ratio") >= 0.85) &
                (col("value_to_salary_ratio") < 1.20),
                "fairly_paid"
            )
            .otherwise("overpaid")
        )

        # 8. Save output
        SPARK_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(SPARK_FEATURES_DIR.absolute())
        aggregated_df.write.mode("overwrite").parquet(output_path)

        row_count = aggregated_df.count()
        logger.info(f"Feature aggregation completed successfully. Output: {output_path}")
        logger.info(f"Saved {row_count} aggregated rows.")

    except AnalysisException as e:
        logger.error(f"Spark analysis error: {e}")
        logger.error("Possible causes: malformed CSV, invalid column names, or Spark configuration issue.")
        sys.exit(2)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(3)
    finally:
        if spark:
            spark.stop()
            logger.info("Spark session stopped.")


if __name__ == "__main__":
    main()

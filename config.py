from pathlib import Path
ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SNAPSHOTS = ROOT / "data" / "snapshots"

DUCKDB_FEATURES_DIR = DATA_PROCESSED / "features_duckdb"
SPARK_FEATURES_DIR = DATA_PROCESSED / "features_spark"

ARTIFACTS = ROOT / "artifacts"
LOGS_DIR = ROOT / "logs"

FEATURE_COLUMNS = [
    "avg_scoring_efficiency",
    "avg_playmaking_impact",
    "avg_two_way_index",
    "avg_availability_score",
    "avg_team_context_score",
    "avg_player_value_score",
    "avg_salary",
    "total_minutes",
    "value_to_salary_ratio",
    "current_usage_rate",
    "current_true_shooting_pct",
    "current_injury_risk",
    "current_market_pressure"
]

DEFAULT_MODEL_PATH = ARTIFACTS / "model.joblib"
DEFAULT_LABEL_ENCODER_PATH = ARTIFACTS / "label_encoder.joblib"
DEFAULT_FEATURE_COLUMNS_PATH = ARTIFACTS / "feature_columns.joblib"
DEFAULT_METADATA_PATH = ARTIFACTS / "metadata.json"

# Scripts Directory

This directory contains all data pipeline and model training scripts.

---

# Execution Order

```text
1. fetch_initial_data.py
2. aggregate_to_spark.py
3. load_duckdb.py
4. train.py
5. build_snapshot.py (optional)
```

---

# Scripts

## `fetch_initial_data.py`

Generates the initial raw dataset.

### Responsibilities

- Fetch NBA statistics
- Generate synthetic contract data
- Generate injury indicators
- Export CSV dataset

### Output

```text
data/raw/nba_trade_value_dataset_full.csv
```

---

## `aggregate_to_spark.py`

Builds offline analytical features using PySpark.

### Responsibilities

- Read raw CSV
- Compute derived metrics
- Aggregate player statistics
- Generate target labels
- Export Parquet features

### Output

```text
data/features/spark/
```

---

## `load_duckdb.py`

Builds operational online features using DuckDB.

### Responsibilities

- Load raw data into DuckDB
- Create online-serving features
- Export online Parquet file

### Output

```text
data/features/duckdb/player_online_features.parquet
```

---

## `train.py`

Trains the machine learning model.

### Responsibilities

- Load Spark features
- Load DuckDB features
- Merge datasets
- Split train/test sets
- Scale numerical features
- Encode labels
- Train classifier
- Save artifacts

### Model

```text
RandomForestClassifier
```

### Saved Artifacts

```text
artifacts/
├── model.pkl
├── scaler.pkl
├── label_encoder.pkl
├── feature_columns.pkl
└── metadata.json
```

---

## `build_snapshot.py`

Creates historical feature snapshots.

### Responsibilities

- Filter data by cutoff date
- Recompute features
- Export historical feature vectors

### Usage

```bash
python scripts/build_snapshot.py --as-of 2023-06-01
```

### Output

```text
data/snapshots/features_asof_2023-06-01.parquet
```

---

# Troubleshooting

## Spark Errors

Verify Java installation:

```bash
echo $JAVA_HOME
```

## Missing Features

Re-run:

```bash
python scripts/aggregate_to_spark.py
python scripts/load_duckdb.py
```

## Training Failures

Verify:

- Spark parquet exists
- DuckDB parquet exists
- Required columns exist
- Dataset is not empty

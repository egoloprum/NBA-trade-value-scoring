# NBA Trade Value Scoring System

Machine learning system for evaluating NBA player contract value based on player performance, salary, health, and contextual metrics.

The platform predicts whether a player is:

- Underpaid
- Fairly Paid
- Overpaid

---

# Project Structure

```text
.
├── app/
├── data/
├── scripts/
├── report/
├── artifacts/
├── logs/
├── tests/
└── README.md
```

---

# System Overview

The system consists of:

1. Data ingestion
2. Feature engineering with Spark
3. Online feature generation with DuckDB
4. Model training using scikit-learn
5. Real-time inference using FastAPI
6. Historical snapshot scoring

---

# Technologies

- Python
- FastAPI
- PySpark
- DuckDB
- Pandas
- NumPy
- scikit-learn
- Uvicorn

---

# Quick Start

## Install Dependencies

```bash
python -m venv venv

source venv/bin/activate
# Windows:
# venv\Scripts\activate

pip install -r requirements.txt
```

## Generate Initial Dataset

```bash
python scripts/fetch_initial_data.py
```

## Generate Spark Features

```bash
python scripts/aggregate_to_spark.py
```

## Generate DuckDB Features

```bash
python scripts/load_duckdb.py
```

## Train Model

```bash
python scripts/train.py --seed 42
```

## Build Historical Snapshot

```bash
python scripts/build_snapshot.py --as-of 2023-06-01
```

## Run API

```bash
uvicorn app.main:app --reload
```

---

# API Endpoints

| Endpoint                  | Description              |
| ------------------------- | ------------------------ |
| `/health`                 | Health check             |
| `/features/schema`        | Feature metadata         |
| `/score/online`           | Single-player prediction |
| `/score/batch`            | Batch prediction         |
| `/score/batch/historical` | Historical scoring       |

---

# Testing

```bash
python tests/test_extended.py
```

---

# License

Academic and educational use only.

# FastAPI Service

This directory contains the API service responsible for serving model predictions.

---

# Files

| File              | Description                   |
| ----------------- | ----------------------------- |
| `main.py`         | FastAPI application           |
| `features.py`     | Feature loading and merging   |
| `model_loader.py` | Loads trained model artifacts |

---

# API Endpoints

## `GET /health`

Returns API status and artifact loading status.

### Example Response

```json
{
  "status": "ok",
  "model_loaded": true,
  "features_loaded": true
}
```

---

## `GET /features/schema`

Returns feature names and descriptions.

### Example Response

```json
{
  "features": ["avg_scoring_efficiency", "avg_playmaking_impact", "current_injury_risk"]
}
```

---

## `POST /score/online`

Scores a single player.

### Request

```json
{
  "player_id": "203458",
  "override_features": {
    "avg_salary": 45.0,
    "current_injury_risk": 0.8
  }
}
```

### Response

```json
{
  "request_id": "uuid",
  "player_id": "203458",
  "prediction": "underpaid",
  "probabilities": {
    "underpaid": 0.85,
    "fairly_paid": 0.1,
    "overpaid": 0.05
  },
  "latency_ms": 23.5
}
```

---

## `POST /score/batch`

Scores multiple players.

### Request

```json
{
  "player_ids": ["203458", "201143", "1630578"]
}
```

---

## `POST /score/batch/historical`

Scores players using historical snapshots.

### Request

```json
{
  "player_ids": ["203458", "203952"],
  "as_of_date": "2023-06-01"
}
```

---

# Logging

All API requests are stored in:

```text
logs/api_requests.jsonl
```

---

# Run API

```bash
uvicorn app.main:app --reload
```

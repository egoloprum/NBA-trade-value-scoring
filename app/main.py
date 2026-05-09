#!/usr/bin/env python3
"""
FastAPI service for NBA player trade value scoring.
Provides online, batch, and historical endpoints.

If the API fails to start:
- Check that all artifacts exist in /artifacts (run scripts/train.py)
- Verify that Spark and DuckDB features are generated (run aggregate_to_spark.py and load_duckdb.py)
- Ensure the logs directory is writable
- Look at console output for specific error messages
"""

from __future__ import annotations

import json
import logging
import sys
import os
import time
import uuid
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.features import (
    init_feature_sources,
    get_player_features,
    batch_get_features,
    load_snapshot,
    vectors_from_snapshot,
)
from app.model_loader import (
    load_model,
    load_scaler,
    load_label_encoder,
    load_feature_columns,
    load_metadata,
)
from config import FEATURE_COLUMNS, LOGS_DIR

# Configure logging (fail‑safe: if logs dir not writable, fallback to console only)
try:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "api_requests.jsonl"
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    has_file_log = True
except Exception:
    has_file_log = False

_log = logging.getLogger("nba_trade_api")
_log.setLevel(logging.INFO)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
_log.addHandler(console)
if has_file_log:
    _log.addHandler(file_handler)
    _log.info("Logging to file enabled")
else:
    _log.warning("Could not create log file, logging to console only")


def _log_request(payload: Dict[str, Any]) -> None:
    """Write a JSON log line."""
    _log.info(json.dumps(payload, ensure_ascii=False))


app = FastAPI(title="NBA Player Trade Value Scoring", version="1.0.0")

# Request/Response models
class ScoreOnlineRequest(BaseModel):
    player_id: str = Field(..., description="Player identifier")
    override_features: Optional[Dict[str, float]] = Field(
        None,
        description="Override any feature values (e.g., {'avg_salary': 25.0})"
    )


class ScoreBatchRequest(BaseModel):
    player_ids: list[str] = Field(..., min_length=1)


class ScoreHistoricalRequest(BaseModel):
    player_ids: list[str] = Field(..., min_length=1)
    as_of_date: str = Field(..., description="YYYY-MM-DD snapshot date")


class ScoreResponse(BaseModel):
    request_id: str
    player_id: str
    prediction: str
    probabilities: Dict[str, float]
    feature_sources: Dict[str, str]
    latency_ms: float


class BatchScoreResponse(BaseModel):
    request_id: str
    results: list[dict]
    latency_ms: float


class FeatureSchemaResponse(BaseModel):
    feature_columns: list[str]
    descriptions: Dict[str, str]


@app.on_event("startup")
def startup():
    """Load all required artifacts and feature sources. Fail fast if critical."""
    _log.info("Starting NBA Trade Value API...")
    try:
        # 1. Initialize feature sources (Spark + DuckDB)
        init_feature_sources()
        _log.info("Feature sources initialized successfully")
    except Exception as e:
        _log.error(f"Failed to initialize feature sources: {e}")
        raise RuntimeError(f"Feature source error: {e}")

    try:
        # 2. Load ML artifacts
        app.state.model = load_model()
        app.state.scaler = load_scaler()
        app.state.label_encoder = load_label_encoder()
        app.state.feature_columns = load_feature_columns()
        app.state.metadata = load_metadata()
        _log.info("ML artifacts loaded successfully")
    except Exception as e:
        _log.error(f"Failed to load ML artifacts: {e}")
        raise RuntimeError(f"Model loading error: {e}")

    # 3. Validate consistency: feature columns from model vs config
    model_cols = app.state.feature_columns
    config_cols = FEATURE_COLUMNS
    if set(model_cols) != set(config_cols):
        _log.warning(
            f"Feature column mismatch: model has {len(model_cols)} columns, "
            f"config has {len(config_cols)}. Using model's columns."
        )
        app.state.feature_columns = model_cols  # ensure API uses model's order

    _log.info("NBA Trade Value API started successfully")


@app.get("/health")
def health():
    """Health check endpoint."""
    status = "ok"
    details = {}
    try:
        details["model_loaded"] = hasattr(app.state, "model")
        details["scaler_loaded"] = hasattr(app.state, "scaler")
        details["label_encoder_loaded"] = hasattr(app.state, "label_encoder")
        details["feature_columns_count"] = len(app.state.feature_columns) if hasattr(app.state, "feature_columns") else 0
        # Optional: check if feature sources are responsive (quick sample)
        if hasattr(app.state, "model"):
            details["model_type"] = type(app.state.model).__name__
    except Exception as e:
        status = "degraded"
        details["error"] = str(e)
    return {"status": status, **details}


@app.get("/features/schema", response_model=FeatureSchemaResponse)
def feature_schema():
    """Return list of features with short descriptions."""
    descriptions = {
        "avg_scoring_efficiency": "Points * true shooting % (aggregate)",
        "avg_playmaking_impact": "Assists * usage rate",
        "avg_two_way_index": "Offensive rating - Defensive rating",
        "avg_availability_score": "Games played / 82",
        "avg_team_context_score": "Team win % * team pace",
        "avg_player_value_score": "Weighted combination of pts/reb/ast/stl/blk",
        "avg_salary": "Average salary in millions",
        "total_minutes": "Total minutes played (aggregate)",
        "value_to_salary_ratio": "Player value score divided by salary",
        "current_usage_rate": "Real‑time usage rate from DuckDB",
        "current_true_shooting_pct": "Real‑time TS%",
        "current_injury_risk": "Injury probability (0-1)",
        "current_market_pressure": "Market size multiplied by usage",
    }
    cols = app.state.feature_columns
    filtered_desc = {k: descriptions.get(k, "No description") for k in cols if k in descriptions}
    return FeatureSchemaResponse(feature_columns=cols, descriptions=filtered_desc)


@app.post("/score/online", response_model=ScoreResponse)
def score_online(request: Request, body: ScoreOnlineRequest):
    rid = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        vec, sources = get_player_features(body.player_id, override_features=body.override_features or {})
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        _log.error(f"Unexpected error in online scoring: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

    # Scale and predict
    try:
        X = np.array(vec).reshape(1, -1)
        X_scaled = request.app.state.scaler.transform(X)
        model = request.app.state.model
        label_enc = request.app.state.label_encoder
        proba = model.predict_proba(X_scaled)[0]
        pred_idx = np.argmax(proba)
        pred_label = label_enc.inverse_transform([pred_idx])[0]
        probabilities = dict(zip(label_enc.classes_, proba.astype(float)))
    except Exception as e:
        _log.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction error")

    latency_ms = (time.perf_counter() - t0) * 1000

    _log_request({
        "request_id": rid,
        "endpoint": "/score/online",
        "player_id": body.player_id,
        "override_features": body.override_features,
        "latency_ms": round(latency_ms, 2),
        "prediction": pred_label,
        "probabilities": probabilities,
        "feature_sources": sources,
    })

    return ScoreResponse(
        request_id=rid,
        player_id=body.player_id,
        prediction=pred_label,
        probabilities=probabilities,
        feature_sources=sources,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(request: Request, body: ScoreBatchRequest):
    rid = str(uuid.uuid4())
    t0 = time.perf_counter()

    # 1. Fetch features for all players (using the batch helper)
    try:
        vectors, sources_list = batch_get_features(body.player_ids)
    except KeyError as e:
        # If any player is missing, we return a 404 with which one
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        _log.error(f"Unexpected error in batch_get_features: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error while fetching features")

    # 2. Predict
    try:
        X = np.array(vectors)
        X_scaled = request.app.state.scaler.transform(X)
        model = request.app.state.model
        label_enc = request.app.state.label_encoder
        proba_mat = model.predict_proba(X_scaled)
        pred_idx = np.argmax(proba_mat, axis=1)
        pred_labels = label_enc.inverse_transform(pred_idx)

        results = []
        for pid, pred, prob_row, src in zip(body.player_ids, pred_labels, proba_mat, sources_list):
            probs_dict = dict(zip(label_enc.classes_, prob_row.astype(float)))
            results.append({
                "player_id": pid,
                "prediction": pred,
                "probabilities": probs_dict,
                "feature_sources": src
            })
    except Exception as e:
        _log.error(f"Prediction error in batch endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed")

    latency_ms = (time.perf_counter() - t0) * 1000

    _log_request({
        "request_id": rid,
        "endpoint": "/score/batch",
        "batch_size": len(body.player_ids),
        "latency_ms": round(latency_ms, 2),
        "result_summary": {r["player_id"]: r["prediction"] for r in results}
    })

    return BatchScoreResponse(
        request_id=rid,
        results=results,
        latency_ms=round(latency_ms, 2)
    )

@app.post("/score/batch/historical")
def score_historical(request: Request, body: ScoreHistoricalRequest):
    rid = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        snapshot_df = load_snapshot(body.as_of_date)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    try:
        vecs, found_ids = vectors_from_snapshot(snapshot_df, body.player_ids)
        if not vecs:
            raise HTTPException(status_code=404, detail="No players found in snapshot")
    except Exception as e:
        _log.error(f"Snapshot processing error: {e}")
        raise HTTPException(status_code=500, detail="Snapshot error")

    try:
        X = np.array(vecs)
        X_scaled = request.app.state.scaler.transform(X)
        model = request.app.state.model
        label_enc = request.app.state.label_encoder
        proba_mat = model.predict_proba(X_scaled)
        pred_idx = np.argmax(proba_mat, axis=1)
        pred_labels = label_enc.inverse_transform(pred_idx)

        results = []
        for pid, pred, prob_row in zip(found_ids, pred_labels, proba_mat):
            probs_dict = dict(zip(label_enc.classes_, prob_row.astype(float)))
            results.append({
                "player_id": pid,
                "prediction": pred,
                "probabilities": probs_dict
            })
    except Exception as e:
        _log.error(f"Historical prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction error")

    latency_ms = (time.perf_counter() - t0) * 1000

    _log_request({
        "request_id": rid,
        "endpoint": "/score/batch/historical",
        "as_of_date": body.as_of_date,
        "matched_players": found_ids,
        "latency_ms": round(latency_ms, 2)
    })

    return {
        "request_id": rid,
        "as_of_date": body.as_of_date,
        "results": results,
        "latency_ms": round(latency_ms, 2)
    }

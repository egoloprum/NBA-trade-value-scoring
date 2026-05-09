#!/usr/bin/env python3
"""
Extended test suite for NBA Trade Value API.
Tests: health, feature schema, online scoring (with/without overrides),
       batch scoring, historical snapshots, error handling.
Usage: python test/test_extended.py [--url http://localhost:8000]
"""

import argparse
import sys
import requests
import json
from typing import Dict, Any

BASE_URL = "http://localhost:8000"

def log_result(test_name: str, success: bool, details: str = ""):
    status = "✓ PASS" if success else "✗ FAIL"
    print(f"{status} - {test_name}")
    if details:
        print(f"    {details}")

def test_health():
    """GET /health"""
    try:
        resp = requests.get(f"{BASE_URL}/health")
        data = resp.json()
        ok = resp.status_code == 200 and data.get("status") in ("ok", "degraded")
        log_result("Health check", ok, f"status={data.get('status')}")
        return ok
    except Exception as e:
        log_result("Health check", False, str(e))
        return False

def test_feature_schema():
    """GET /features/schema"""
    try:
        resp = requests.get(f"{BASE_URL}/features/schema")
        data = resp.json()
        ok = resp.status_code == 200 and "feature_columns" in data and len(data["feature_columns"]) >= 8
        log_result("Feature schema", ok, f"{len(data.get('feature_columns', []))} feature columns")
        return ok
    except Exception as e:
        log_result("Feature schema", False, str(e))
        return False

def test_online_score_default(player_id: str):
    """POST /score/online without overrides"""
    try:
        payload = {"player_id": player_id}
        resp = requests.post(f"{BASE_URL}/score/online", json=payload)
        data = resp.json()
        ok = resp.status_code == 200 and "prediction" in data
        log_result(f"Online score (no override) for {player_id}", ok, 
                   f"prediction={data.get('prediction')}")
        return ok
    except Exception as e:
        log_result(f"Online score (no override) for {player_id}", False, str(e))
        return False

def test_online_score_with_override(player_id: str, override: Dict[str, float]):
    """POST /score/online with overrides"""
    try:
        payload = {"player_id": player_id, "override_features": override}
        resp = requests.post(f"{BASE_URL}/score/online", json=payload)
        data = resp.json()
        ok = resp.status_code == 200 and "prediction" in data
        log_result(f"Online score with overrides for {player_id}", ok,
                   f"override={override}, prediction={data.get('prediction')}")
        return ok
    except Exception as e:
        log_result(f"Online score with overrides for {player_id}", False, str(e))
        return False

def test_batch_score(player_ids: list):
    """POST /score/batch"""
    try:
        payload = {"player_ids": player_ids}
        resp = requests.post(f"{BASE_URL}/score/batch", json=payload)
        data = resp.json()
        ok = resp.status_code == 200 and "results" in data and len(data["results"]) == len(player_ids)
        log_result(f"Batch score ({len(player_ids)} players)", ok,
                   f"latency={data.get('latency_ms', 'N/A')} ms")
        return ok
    except Exception as e:
        log_result("Batch score", False, str(e))
        return False

def test_batch_score_missing_player(player_ids: list):
    """Batch with non‑existent player should return 404"""
    try:
        payload = {"player_ids": player_ids}
        resp = requests.post(f"{BASE_URL}/score/batch", json=payload)
        ok = resp.status_code == 404
        log_result("Batch score with missing player", ok, f"HTTP {resp.status_code}")
        return ok
    except Exception as e:
        log_result("Batch score with missing player", False, str(e))
        return False

def test_historical_snapshot(player_ids: list, snapshot_date: str):
    """POST /score/batch/historical with valid snapshot"""
    try:
        payload = {"player_ids": player_ids, "as_of_date": snapshot_date}
        resp = requests.post(f"{BASE_URL}/score/batch/historical", json=payload)
        data = resp.json()
        ok = resp.status_code == 200 and "results" in data
        log_result(f"Historical snapshot ({snapshot_date})", ok,
                   f"{len(data.get('results', []))} players scored")
        return ok
    except Exception as e:
        log_result(f"Historical snapshot ({snapshot_date})", False, str(e))
        return False

def test_historical_snapshot_missing_date(player_ids: list, snapshot_date: str):
    """Historical with date without snapshot -> 404"""
    try:
        payload = {"player_ids": player_ids, "as_of_date": snapshot_date}
        resp = requests.post(f"{BASE_URL}/score/batch/historical", json=payload)
        ok = resp.status_code == 404
        log_result(f"Historical snapshot missing date ({snapshot_date})", ok, f"HTTP {resp.status_code}")
        return ok
    except Exception as e:
        log_result(f"Historical snapshot missing date ({snapshot_date})", False, str(e))
        return False

def test_invalid_player_id():
    """Online score with invalid player_id format"""
    try:
        payload = {"player_id": "invalid_999"}
        resp = requests.post(f"{BASE_URL}/score/online", json=payload)
        ok = resp.status_code == 404
        log_result("Invalid player ID", ok, f"HTTP {resp.status_code}")
        return ok
    except Exception as e:
        log_result("Invalid player ID", False, str(e))
        return False

def test_invalid_override_field():
    """Override with non‑existent feature field should still work (silently ignore)"""
    try:
        payload = {"player_id": "203458", "override_features": {"nonexistent_field": 999.0}}
        resp = requests.post(f"{BASE_URL}/score/online", json=payload)
        ok = resp.status_code == 200
        log_result("Invalid override field (ignored)", ok, "API returned 200")
        return ok
    except Exception as e:
        log_result("Invalid override field (ignored)", False, str(e))
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()
    global BASE_URL
    BASE_URL = args.url

    print(f"\n=== Testing NBA Trade Value API at {BASE_URL} ===\n")

    # Base test data – use players that exist in your Spark features
    existing_players = ["203458", "201143", "203952", "1628966"]
    # Use a snapshot date that you know exists (adjust as needed)
    valid_snapshot_date = "2023-06-01"
    invalid_snapshot_date = "2024-12-31"

    # Run tests
    test_health()
    test_feature_schema()
    test_online_score_default(existing_players[0])
    test_online_score_with_override(existing_players[0], {"avg_salary": 45.0, "current_injury_risk": 0.8})
    test_batch_score(existing_players[:3])
    test_batch_score_missing_player(["9999999", existing_players[0]])  # one missing
    test_historical_snapshot(existing_players[:2], valid_snapshot_date)
    test_historical_snapshot_missing_date(existing_players[:2], invalid_snapshot_date)
    test_invalid_player_id()
    test_invalid_override_field()

    print("\n=== Extended test suite finished ===\n")

if __name__ == "__main__":
    main()

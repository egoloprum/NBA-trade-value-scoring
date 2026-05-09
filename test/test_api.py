#!/usr/bin/env python3
"""
Test script for NBA Trade Value API.
Reads actual player IDs from Spark features parquet and calls the API endpoints.
Usage: python test/test_api.py [--url http://localhost:8000] [--snapshot-date 2023-06-01]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import SPARK_FEATURES_DIR, DATA_SNAPSHOTS

def get_player_ids_from_spark(limit: int = 5) -> list[str]:
    """Read Spark features parquet and return a list of player IDs (as strings)."""
    if not SPARK_FEATURES_DIR.exists():
        raise FileNotFoundError(f"Spark features not found at {SPARK_FEATURES_DIR}")
    # Find first parquet file
    parquet_files = list(SPARK_FEATURES_DIR.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {SPARK_FEATURES_DIR}")
    df = pd.read_parquet(parquet_files[0])
    if "player_id" not in df.columns:
        raise KeyError("player_id column missing from Spark features")
    # Convert to string and take first `limit` IDs
    ids = df["player_id"].astype(str).head(limit).tolist()
    return ids


def get_snapshot_dates() -> list[str]:
    """Return available snapshot dates from DATA_SNAPSHOTS."""
    if not DATA_SNAPSHOTS.exists():
        return []
    # Filenames: features_asof_YYYY-MM-DD.parquet
    dates = []
    for f in DATA_SNAPSHOTS.glob("features_asof_*.parquet"):
        # Extract date part
        name = f.stem  # features_asof_2023-06-01
        if name.startswith("features_asof_"):
            date_str = name.replace("features_asof_", "")
            dates.append(date_str)
    return sorted(dates)


def test_online_score(base_url: str, player_id: str):
    """Test /score/online endpoint."""
    url = f"{base_url}/score/online"
    payload = {"player_id": player_id}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        print(f"\n[ONLINE] Player {player_id} -> HTTP {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"  Prediction: {data['prediction']}")
            print(f"  Probabilities: {data['probabilities']}")
            print(f"  Latency: {data['latency_ms']} ms")
            print(f"  Sources: {data['feature_sources']}")
        else:
            print(f"  Error: {resp.text}")
    except Exception as e:
        print(f"  Request failed: {e}")


def test_batch_score(base_url: str, player_ids: list[str]):
    """Test /score/batch endpoint."""
    url = f"{base_url}/score/batch"
    payload = {"player_ids": player_ids}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        print(f"\n[BATCH] {len(player_ids)} players -> HTTP {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"  Latency: {data['latency_ms']} ms")
            for res in data["results"]:
                print(f"    {res['player_id']}: {res['prediction']} (prob: {res['probabilities']})")
        else:
            print(f"  Error: {resp.text}")
    except Exception as e:
        print(f"  Request failed: {e}")


def test_historical_score(base_url: str, player_ids: list[str], snapshot_date: str):
    """Test /score/batch/historical endpoint."""
    url = f"{base_url}/score/batch/historical"
    payload = {"player_ids": player_ids, "as_of_date": snapshot_date}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        print(f"\n[HISTORICAL] as_of={snapshot_date} -> HTTP {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"  Latency: {data['latency_ms']} ms")
            for res in data["results"]:
                print(f"    {res['player_id']}: {res['prediction']} (prob: {res['probabilities']})")
        else:
            print(f"  Error: {resp.text}")
    except Exception as e:
        print(f"  Request failed: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--snapshot-date", help="Use specific snapshot date (YYYY-MM-DD). If not provided, use latest available.")
    parser.add_argument("--player-ids", nargs="+", help="Manually provide player IDs (overrides reading from Spark)")
    parser.add_argument("--limit", type=int, default=3, help="Number of player IDs to read from Spark features")
    args = parser.parse_args()

    # Get player IDs
    if args.player_ids:
        player_ids = args.player_ids
    else:
        try:
            player_ids = get_player_ids_from_spark(limit=args.limit)
            print(f"Read {len(player_ids)} player IDs from Spark features: {player_ids}")
        except Exception as e:
            print(f"Failed to read Spark features: {e}", file=sys.stderr)
            print("Falling back to hardcoded test IDs", file=sys.stderr)
            player_ids = ["203458", "201143", "1630578"]  # example IDs

    # Test online scoring (first player only)
    test_online_score(args.url, player_ids[0])

    # Test batch scoring (all retrieved players)
    test_batch_score(args.url, player_ids)

    # Determine snapshot date for historical test
    if args.snapshot_date:
        snap_date = args.snapshot_date
    else:
        available = get_snapshot_dates()
        if available:
            snap_date = available[-1]  # latest
            print(f"\nUsing latest snapshot: {snap_date}")
        else:
            print("\nNo snapshots found in DATA_SNAPSHOTS. Skipping historical test.")
            snap_date = None

    if snap_date:
        # Use only player IDs that exist in snapshot? API will handle missing.
        test_historical_score(args.url, player_ids[:2], snap_date)  # test with first two


if __name__ == "__main__":
    main()

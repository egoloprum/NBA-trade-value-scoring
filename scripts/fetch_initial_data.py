#!/usr/bin/env python3
"""
Fetch NBA player and team stats from NBA API for given seasons,
enrich with fake contract data, and save raw CSV to data/raw/.

If this script fails:
- Check your internet connection (NBA API requires live access)
- Verify that the NBA API endpoints are responsive (they may change)
- Ensure you have installed required packages: nba-api, pandas, numpy
- Look at the log file (../logs/fetch_data.log) for detailed errors
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashplayerstats,
    leaguedashteamstats,
    commonplayerinfo,
)
from nba_api.stats.library.parameters import Season
from requests.exceptions import RequestException

# Configure logging
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "fetch_data.log"),
    ],
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import DATA_RAW  # noqa: E402

# ==============================
# CONFIGURATION
# ==============================
SEASONS = ["2023-24", "2022-23"]  # NBA season format
REQUEST_DELAY = 0.6  # seconds between API calls (avoid rate limits)
MAX_RETRIES = 3
TIMEOUT = 30

# Output file
OUTPUT_FILE = DATA_RAW / "nba_trade_value_dataset_full.csv"

# ==============================
# HELPERS
# ==============================
def safe_api_call(func, *args, **kwargs):
    """Execute API call with retries and delay."""
    for attempt in range(MAX_RETRIES):
        try:
            time.sleep(REQUEST_DELAY)
            result = func(*args, **kwargs)
            return result
        except RequestException as e:
            logger.warning(f"API attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
            time.sleep(2 ** attempt)  # exponential backoff
    raise RuntimeError(f"API call failed after {MAX_RETRIES} attempts: {func.__name__}")

# ==============================
# CACHES
# ==============================
_player_info_cache = {}

def get_player_info(player_id: int) -> dict:
    """Fetch age and position from NBA API, with caching."""
    if player_id in _player_info_cache:
        return _player_info_cache[player_id]

    try:
        info = safe_api_call(commonplayerinfo.CommonPlayerInfo, player_id=player_id)
        df = info.get_data_frames()[0]
        if df.empty:
            raise ValueError("Empty response")

        birthdate = datetime.strptime(df.loc[0, "BIRTHDATE"], "%Y-%m-%dT%H:%M:%S")
        today = datetime.now()
        age = today.year - birthdate.year - (
            (today.month, today.day) < (birthdate.month, birthdate.day)
        )
        position = df.loc[0, "POSITION"] if "POSITION" in df.columns else "Unknown"

        result = {"age": age, "position": position}
        _player_info_cache[player_id] = result
        return result
    except Exception as e:
        logger.error(f"Failed to get info for player {player_id}: {e}")
        result = {"age": np.nan, "position": "Unknown"}
        _player_info_cache[player_id] = result
        return result

def build_team_market_map(teams: list) -> dict:
    """Map team abbreviation to market size (large/medium/small)."""
    large = ["LAL", "LAC", "NYK", "BKN", "GSW", "CHI", "BOS", "MIA", "PHI", "DAL"]
    medium = ["HOU", "ATL", "DEN", "PHX", "TOR", "SAS", "POR", "SAC", "MIL", "CLE", "WAS", "MEM"]
    mapping = {}
    for t in teams:
        if t in large:
            mapping[t] = "large"
        elif t in medium:
            mapping[t] = "medium"
        else:
            mapping[t] = "small"
    return mapping

def get_team_context(season: str) -> pd.DataFrame:
    """Retrieve team win percentage and pace for a given season."""
    logger.info(f"Fetching team stats for {season}")
    base = safe_api_call(
        leaguedashteamstats.LeagueDashTeamStats,
        season=season,
        measure_type_detailed_defense="Base"
    ).get_data_frames()[0]
    adv = safe_api_call(
        leaguedashteamstats.LeagueDashTeamStats,
        season=season,
        measure_type_detailed_defense="Advanced"
    ).get_data_frames()[0]

    df = base.merge(adv[["TEAM_ID", "PACE"]], on="TEAM_ID", how="left")
    df = df[["TEAM_ID", "W_PCT", "PACE"]].copy()
    df.rename(columns={"W_PCT": "team_win_pct", "PACE": "team_pace"}, inplace=True)
    return df

def get_player_stats(season: str) -> pd.DataFrame:
    """Retrieve player per‑game stats and advanced metrics."""
    logger.info(f"Fetching player stats for {season}")
    base = safe_api_call(
        leaguedashplayerstats.LeagueDashPlayerStats,
        season=season,
        measure_type_detailed_defense="Base"
    ).get_data_frames()[0]
    adv = safe_api_call(
        leaguedashplayerstats.LeagueDashPlayerStats,
        season=season,
        measure_type_detailed_defense="Advanced"
    ).get_data_frames()[0]

    df = base.merge(
        adv[["PLAYER_ID", "USG_PCT", "TS_PCT", "OFF_RATING", "DEF_RATING"]],
        on="PLAYER_ID",
        how="left"
    )
    logger.info(f"Player stats rows: {len(df)}")
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived features: usage, TS%, off/def rating, injury risk."""
    df["usage_rate"] = df.get("USG_PCT", np.nan)
    df["true_shooting_pct"] = df.get("TS_PCT", np.nan)
    df["off_rating"] = df.get("OFF_RATING", np.nan)
    df["def_rating"] = df.get("DEF_RATING", np.nan)

    # Injury risk based on games played
    if "games_played" not in df.columns:
        df["games_played"] = 0
    df["injury_risk"] = 1 - (df["games_played"].clip(upper=82) / 82.0)
    return df

def add_fake_contract(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate realistic fake salary (USD millions) and contract years left.
    Salary depends on points, usage, true shooting %, age, market size.
    """
    np.random.seed(42)  # reproducibility

    pts = df.get("PTS", 0).fillna(0)
    usage = df.get("usage_rate", 0).fillna(0)
    ts = df.get("true_shooting_pct", 0).fillna(0)

    performance_score = 0.7 * pts + 0.2 * (usage * 100) + 0.1 * (ts * 100)
    salary = 2 + (performance_score / 35) * 53
    salary = salary.clip(lower=1, upper=60)

    # Market size multiplier
    market_multiplier = df["market_size"].map({"large": 1.2, "medium": 1.0, "small": 0.85})
    salary = salary * market_multiplier

    # Age factor
    age = df.get("age", 26).fillna(26)
    age_factor = 1 + (age - 26) * 0.02
    age_factor = age_factor.clip(0.8, 1.2)
    salary = salary * age_factor

    df["salary_millions"] = (salary / 0.5).round(0) * 0.5

    # Contract years left based on age
    if "age" in df.columns:
        years_left = np.where(
            age < 25,
            np.random.randint(3, 6, len(df)),
            np.where(age < 30, np.random.randint(2, 5, len(df)), np.random.randint(1, 3, len(df)))
        )
    else:
        years_left = np.random.randint(1, 5, len(df))
    df["contract_years_left"] = years_left

    return df

def add_player_info(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich DataFrame with age and position from cache/API."""
    if "player_id" not in df.columns:
        raise ValueError("player_id missing – cannot add player info")

    unique_ids = df["player_id"].unique()
    logger.info(f"Fetching info for {len(unique_ids)} players")
    for i, pid in enumerate(unique_ids):
        get_player_info(pid)
        if i % 50 == 0:
            logger.info(f"Progress: {i}/{len(unique_ids)}")
        time.sleep(0.2)

    df["age"] = df["player_id"].map(lambda x: _player_info_cache[x]["age"])
    df["position"] = df["player_id"].map(lambda x: _player_info_cache[x]["position"])
    return df

def round_float_columns(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Round all float columns to a fixed number of decimals."""
    for col in df.select_dtypes(include=["float64", "float32"]).columns:
        df[col] = df[col].round(decimals)
    return df

def build_dataset() -> None:
    """Main pipeline: fetch data for each season, enrich, and save to CSV."""
    logger.info("Starting data fetch pipeline")

    # Ensure output directory exists
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    # Get a sample to build market map
    sample = get_player_stats(SEASONS[0])
    if sample.empty:
        raise RuntimeError("No data returned for sample season")
    market_map = build_team_market_map(sample["TEAM_ABBREVIATION"].unique())

    first_write = True

    for season in SEASONS:
        logger.info(f"\n=== Processing {season} ===")
        try:
            players_df = get_player_stats(season)
            teams_df = get_team_context(season)

            # Merge player and team data
            df = players_df.merge(teams_df, on="TEAM_ID", how="left")
            df["season"] = season

            # Rename columns to match target schema
            rename_map = {
                "PLAYER_ID": "player_id",
                "PLAYER_NAME": "player_name",
                "TEAM_ABBREVIATION": "team",
                "GP": "games_played",
                "MIN": "minutes",
            }
            df.rename(columns=rename_map, inplace=True)

            # Validate critical columns exist
            if "player_id" not in df.columns:
                raise KeyError("player_id missing after rename")

            # Enrich with age, position
            df = add_player_info(df)

            # Compute derived features
            df = add_features(df)

            # Market size
            df["market_size"] = df["team"].map(market_map)

            # Fake contract data
            df = add_fake_contract(df)

            # Log basic statistics
            logger.info(f"Usage mean: {df['usage_rate'].mean():.2f}")
            logger.info(f"TS% mean: {df['true_shooting_pct'].mean():.2f}")
            logger.info(f"Injury risk mean: {df['injury_risk'].mean():.2f}")
            logger.info(f"Salary mean: ${df['salary_millions'].mean():.2f}M")

            # Select final columns (only those that exist)
            final_cols = [
                "player_id", "player_name", "season",
                "team", "position", "age",
                "games_played", "minutes",
                "PTS", "REB", "AST", "STL", "BLK",
                "usage_rate", "true_shooting_pct",
                "off_rating", "def_rating",
                "team_win_pct", "team_pace",
                "market_size", "injury_risk",
                "salary_millions", "contract_years_left",
            ]
            df = df[[c for c in final_cols if c in df.columns]]

            # Round floats
            df = round_float_columns(df)

            # Save to CSV (append after first season)
            if first_write:
                df.to_csv(OUTPUT_FILE, index=False)
                first_write = False
            else:
                df.to_csv(OUTPUT_FILE, mode="a", header=False, index=False)

            logger.info(f"Saved {len(df)} rows for {season}")

        except Exception as e:
            logger.error(f"Failed to process {season}: {e}")
            raise  # stop pipeline on failure

        time.sleep(REQUEST_DELAY)

    logger.info(f"DONE. Dataset saved to {OUTPUT_FILE}")

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    try:
        build_dataset()
    except KeyboardInterrupt:
        logger.warning("Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(2)

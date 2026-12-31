"""Data collection from free APIs (no API key needed).

Sources (all Open-Meteo, free tier, non-commercial use):
  * Weather, recent hours  : https://api.open-meteo.com/v1/forecast  (past_days)
  * Weather, history        : https://archive-api.open-meteo.com/v1/archive  (ERA5 reanalysis)
  * Air quality + UV        : https://air-quality-api.open-meteo.com/v1/air-quality
  * City search             : https://geocoding-api.open-meteo.com/v1/search

IMPORTANT HONESTY NOTES
  * "Observations" from Open-Meteo are model-assimilated / reanalysis values, not raw station readings.
  * Forecast-API rows in the future are NEVER stored as observations (they are cut at "now").
  * Demo mode produces synthetic data and is always labelled data_source="demo_synthetic".
  * This module was written against the documented Open-Meteo schema. The sandbox it was built in
    could not reach those hosts, so live calls were verified only with mocked HTTP responses.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import timedelta

import pandas as pd
import requests

import config
from database import db

log = logging.getLogger(__name__)

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"

WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
AQ_VARS = {
    "us_aqi": "aqi", "pm2_5": "pm2_5", "pm10": "pm10", "ozone": "ozone",
    "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2", "carbon_monoxide": "co",
    "uv_index": "uv_index",
}
ARCHIVE_LAG_DAYS = 6          # ERA5 archive is ~5 days behind; newer hours come from the forecast API
AQ_CHUNK_DAYS = 90
ARCHIVE_CHUNK_DAYS = 365


class ApiError(RuntimeError):
    """A weather / AQI API call failed after retries (already written to api_failure_log)."""


def _get_json(url: str, params: dict, city: str, api: str, retries: int = 3) -> dict:
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=config.HTTP_TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = exc
            log.warning("%s call failed (attempt %d/%d): %s", api, attempt + 1, retries, exc)
            time.sleep(0 if os.getenv("AGENTWEATHER_NO_SLEEP") else min(2 ** attempt, 4) * 0.5)
    db.log_api_failure(city, api, url, repr(last))
    raise ApiError(f"{api} failed after {retries} attempts: {last}")


def _hourly_to_df(payload: dict, mapping: dict) -> pd.DataFrame:
    h = payload.get("hourly") or {}
    if "time" not in h:
        raise ApiError(f"Unexpected API response (no hourly.time): keys={list(payload)[:5]}")
    df = pd.DataFrame({"ts": pd.to_datetime(h["time"])})
    for api_name, col in mapping.items():
        df[col] = pd.to_numeric(pd.Series(h.get(api_name, [None] * len(df))), errors="coerce")
    return df


# ----------------------------------------------------------------------------- geocoding
def geocode(query: str, count: int = 8) -> list[dict]:
    """City search. Falls back to the offline list if the API is unreachable."""
    query = (query or "").strip()
    if not query:
        return config.KNOWN_CITIES
    try:
        data = _get_json(GEO_URL, {"name": query, "count": count, "language": "en", "format": "json"},
                         query, "geocoding", retries=2)
        return [{"name": r["name"], "country": r.get("country", ""), "latitude": r["latitude"],
                 "longitude": r["longitude"], "admin1": r.get("admin1", "")}
                for r in data.get("results", [])]
    except ApiError:
        q = query.lower()
        return [c for c in config.KNOWN_CITIES if q in c["name"].lower()]


# ----------------------------------------------------------------------------- weather
def fetch_weather(city: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly weather for [start, end] (UTC). History from the archive API, last days from forecast API."""
    now = db.utcnow()
    end = min(pd.Timestamp(end), pd.Timestamp(now))
    start = pd.Timestamp(start)
    frames = []
    archive_end = min(end, pd.Timestamp(now.date()) - timedelta(days=ARCHIVE_LAG_DAYS))
    base = {"latitude": city["latitude"], "longitude": city["longitude"], "timezone": "UTC",
            "wind_speed_unit": "ms", "hourly": ",".join(WEATHER_VARS)}
    cur = start
    while cur <= archive_end:
        chunk_end = min(cur + timedelta(days=ARCHIVE_CHUNK_DAYS), archive_end)
        p = dict(base, start_date=cur.strftime("%Y-%m-%d"), end_date=chunk_end.strftime("%Y-%m-%d"))
        frames.append(_hourly_to_df(_get_json(ARCHIVE_URL, p, city["name"], "weather_archive"), WEATHER_VARS))
        cur = chunk_end + timedelta(days=1)
    recent_start = max(start, archive_end - timedelta(days=1)) if frames else start
    if recent_start <= end:
        past_days = int(min(92, max(1, (pd.Timestamp(now) - recent_start).days + 2)))
        p = dict(base, past_days=past_days, forecast_days=1)
        recent = _hourly_to_df(_get_json(WEATHER_URL, p, city["name"], "weather_recent"), WEATHER_VARS)
        frames.append(recent)
    # archive first -> wins in overlaps (see preprocessing.fuse_sources)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ts"] + list(WEATHER_VARS.values()))
    df = df.drop_duplicates("ts", keep="first")
    return df[(df["ts"] >= start) & (df["ts"] <= end)].reset_index(drop=True)


def fetch_air_quality(city: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    now = db.utcnow()
    end = min(pd.Timestamp(end), pd.Timestamp(now))
    start = max(pd.Timestamp(start), pd.Timestamp("2022-07-29"))  # earliest AQ history available
    frames, cur = [], start
    base = {"latitude": city["latitude"], "longitude": city["longitude"], "timezone": "UTC",
            "hourly": ",".join(AQ_VARS)}
    while cur <= end:
        chunk_end = min(cur + timedelta(days=AQ_CHUNK_DAYS), end)
        p = dict(base, start_date=cur.strftime("%Y-%m-%d"), end_date=chunk_end.strftime("%Y-%m-%d"))
        frames.append(_hourly_to_df(_get_json(AQ_URL, p, city["name"], "air_quality"), AQ_VARS))
        cur = chunk_end + timedelta(days=1)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ts"] + list(AQ_VARS.values()))
    df = df.drop_duplicates("ts", keep="last")
    return df[(df["ts"] >= start) & (df["ts"] <= end)].reset_index(drop=True)


def fetch_observations(city: dict, start, end, mode: str | None = None) -> tuple[pd.DataFrame, str]:
    """Return (fused observation frame, data_source). Raises ApiError in live mode on failure."""
    mode = (mode or config.DATA_MODE).lower()
    if mode == "demo":
        from data.demo_data import generate_demo_observations
        return generate_demo_observations(city, start, end), "demo_synthetic"
    from data.preprocessing import fuse_sources
    weather = fetch_weather(city, start, end)
    aq = fetch_air_quality(city, start, end)
    fused = fuse_sources([("weather", weather), ("air_quality", aq)])
    return fused, "open-meteo"

"""Central configuration for AgentWeather.

Everything that can change between machines (paths, API keys, thresholds) lives here
or in environment variables. API keys are NEVER hard-coded: copy `.env.example` to
`.env` locally, or use GitHub Secrets in CI.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ----------------------------------------------------------------------------- paths
STORAGE_DIR = Path(os.getenv("AGENTWEATHER_STORAGE", ROOT / "storage"))
DB_PATH = Path(os.getenv("AGENTWEATHER_DB", STORAGE_DIR / "agentweather.db"))
MODEL_DIR = STORAGE_DIR / "models"
ARTIFACT_DIR = STORAGE_DIR / "artifacts"  # SHAP summaries, EDA stats, drift references
LOG_DIR = STORAGE_DIR / "logs"
for _d in (STORAGE_DIR, MODEL_DIR, ARTIFACT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- secrets
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "")

# ----------------------------------------------------------------------------- data mode
# "live" -> call real APIs.  "demo" -> synthetic data, always labelled data_source="demo_synthetic".
DATA_MODE = os.getenv("AGENTWEATHER_MODE", "live").lower()
HTTP_TIMEOUT = float(os.getenv("AGENTWEATHER_HTTP_TIMEOUT", "20"))

# ----------------------------------------------------------------------------- default city
DEFAULT_CITY = {
    "name": os.getenv("AGENTWEATHER_CITY", "Karachi"),
    "country": "Pakistan",
    "latitude": float(os.getenv("AGENTWEATHER_LAT", "24.8607")),
    "longitude": float(os.getenv("AGENTWEATHER_LON", "67.0011")),
}

# Offline fallback list for the city picker (used when the geocoding API is unreachable).
KNOWN_CITIES = [
    {"name": "Karachi", "country": "Pakistan", "latitude": 24.8607, "longitude": 67.0011},
    {"name": "Lahore", "country": "Pakistan", "latitude": 31.5497, "longitude": 74.3436},
    {"name": "Islamabad", "country": "Pakistan", "latitude": 33.6844, "longitude": 73.0479},
    {"name": "Delhi", "country": "India", "latitude": 28.6139, "longitude": 77.2090},
    {"name": "Dubai", "country": "UAE", "latitude": 25.2048, "longitude": 55.2708},
    {"name": "London", "country": "United Kingdom", "latitude": 51.5072, "longitude": -0.1276},
    {"name": "New York", "country": "United States", "latitude": 40.7128, "longitude": -74.0060},
    {"name": "Beijing", "country": "China", "latitude": 39.9042, "longitude": 116.4074},
    {"name": "Sydney", "country": "Australia", "latitude": -33.8688, "longitude": 151.2093},
]

# ----------------------------------------------------------------------------- metrics
HORIZON_H = 24  # every model predicts the value 24 hours ahead

# The six user-facing metrics. "wind" is modelled as speed + direction (sin/cos).
METRICS = {
    "aqi": {"label": "Air Quality Index", "unit": "US AQI", "targets": ["aqi"]},
    "temperature": {"label": "Temperature", "unit": "°C", "targets": ["temperature"]},
    "precipitation": {"label": "Precipitation", "unit": "mm", "targets": ["precipitation"]},
    "humidity": {"label": "Humidity", "unit": "%", "targets": ["humidity"]},
    "uv_index": {"label": "UV Index", "unit": "", "targets": ["uv_index"]},
    "wind": {"label": "Wind", "unit": "m/s", "targets": ["wind_speed", "wind_dir_sin", "wind_dir_cos"]},
}
# Raw observation columns kept in the store (order matters for the DB schema).
OBS_COLUMNS = [
    "temperature", "humidity", "precipitation", "wind_speed", "wind_direction",
    "uv_index", "aqi", "pm2_5", "pm10", "ozone", "no2", "so2", "co",
]
# Regression targets actually fitted (one model per target and family).
REG_TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
               "wind_speed", "wind_dir_sin", "wind_dir_cos"]
CLS_TARGET = "rain_flag"       # rain probability = P(precipitation >= RAIN_MM at t+24h)
RAIN_MM = 0.1

# ----------------------------------------------------------------------------- hazard thresholds
# Configurable: drop a JSON file at config/thresholds.json (or set AGENTWEATHER_THRESHOLDS)
DEFAULT_THRESHOLDS = {
    "aqi": [
        {"level": "watch", "min": 101, "text": "Unhealthy for sensitive groups"},
        {"level": "warning", "min": 151, "text": "Unhealthy"},
        {"level": "severe", "min": 201, "text": "Very unhealthy"},
        {"level": "extreme", "min": 301, "text": "Hazardous"},
    ],
    "temperature_high": [
        {"level": "watch", "min": 35, "text": "Heat"},
        {"level": "warning", "min": 40, "text": "Dangerous heat"},
        {"level": "severe", "min": 45, "text": "Extreme heat"},
    ],
    "temperature_low": [
        {"level": "watch", "max": 2, "text": "Near-freezing cold"},
        {"level": "warning", "max": -5, "text": "Severe cold"},
    ],
    "precipitation": [
        {"level": "watch", "min": 2.5, "text": "Moderate rain"},
        {"level": "warning", "min": 7.6, "text": "Heavy rain"},
        {"level": "severe", "min": 20.0, "text": "Very heavy rain, flood risk"},
    ],
    "rain_probability": [{"level": "watch", "min": 0.70, "text": "Rain likely"}],
    "humidity_high": [{"level": "watch", "min": 90, "text": "Very humid"}],
    "humidity_low": [{"level": "watch", "max": 20, "text": "Very dry air"}],
    "uv_index": [
        {"level": "watch", "min": 6, "text": "High UV"},
        {"level": "warning", "min": 8, "text": "Very high UV"},
        {"level": "severe", "min": 11, "text": "Extreme UV"},
    ],
    "wind_speed": [
        {"level": "watch", "min": 10.8, "text": "Strong breeze"},
        {"level": "warning", "min": 17.2, "text": "Gale-force wind"},
        {"level": "severe", "min": 24.5, "text": "Storm-force wind"},
    ],
}


def load_thresholds() -> dict:
    path = Path(os.getenv("AGENTWEATHER_THRESHOLDS", ROOT / "config" / "thresholds.json"))
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception as exc:  # bad user file must never crash the agents
            logging.getLogger(__name__).warning("Bad thresholds file %s: %s; using defaults", path, exc)
    return DEFAULT_THRESHOLDS


# ----------------------------------------------------------------------------- drift settings
DRIFT = {
    "psi_threshold": float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2")),      # >0.2 = significant shift
    "ks_pvalue": float(os.getenv("DRIFT_KS_PVALUE", "0.001")),
    "model_error_ratio": float(os.getenv("DRIFT_MODEL_RATIO", "1.5")),   # recent RMSE / validation RMSE
    "min_live_rows": 48,
    "min_error_rows": 12,
    "live_window_hours": 24 * 7,
}


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "agentweather.log")],
    )

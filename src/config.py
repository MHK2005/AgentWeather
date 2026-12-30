import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

TARGET_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_prob",
    "humidity_pct",
    "uv_index",
    "wind_speed",
    "wind_direction",
]

# Fixed hazard rules for the Alert Agent: (operator, threshold, label)
HAZARD_THRESHOLDS = {
    "aqi": [(">=", 200, "Hazardous"), (">=", 150, "Unhealthy"), (">=", 100, "Moderate-High")],
    "temperature_c": [(">=", 42, "Extreme Heat"), (">=", 38, "Heat Advisory")],
    "precipitation_mm": [(">=", 25, "Heavy Rain"), (">=", 10, "Moderate Rain")],
    "rain_prob": [(">=", 0.8, "High Rain Probability")],
    "humidity_pct": [(">=", 85, "Very Humid"), ("<=", 20, "Very Dry")],
    "uv_index": [(">=", 11, "Extreme UV"), (">=", 8, "Very High UV")],
    "wind_speed": [(">=", 15, "High Wind (m/s)"), (">=", 10, "Strong Breeze (m/s)")],
}


@dataclass(frozen=True)
class Settings:
    city_name: str = os.getenv("CITY_NAME", "Karachi").strip()
    lat: float = float(os.getenv("CITY_LAT", "24.8607"))
    lon: float = float(os.getenv("CITY_LON", "67.0011"))
    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "").strip()
    aqicn_api_key: str = os.getenv("AQICN_API_KEY", "").strip()
    hopsworks_host: str = os.getenv("HOPSWORKS_HOST", "c.app.hopsworks.ai").strip()
    hopsworks_api_key: str = os.getenv("HOPSWORKS_API_KEY", "").strip()
    hopsworks_project: str = os.getenv("HOPSWORKS_PROJECT", "agentweather").strip()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    github_token: str = os.getenv("GITHUB_TOKEN", "").strip()
    github_repo: str = os.getenv("GITHUB_REPO", "").strip()
    data_drift_ks_threshold: float = 0.25
    model_drift_mae_ratio: float = 1.35


SETTINGS = Settings()
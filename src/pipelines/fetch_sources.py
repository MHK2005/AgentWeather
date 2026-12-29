import requests
import pandas as pd
from src.config import SETTINGS


def fetch_openweather_current() -> dict:
    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?lat={SETTINGS.lat}&lon={SETTINGS.lon}&appid={SETTINGS.openweather_api_key}&units=metric"
    )
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    d = r.json()
    rain_1h = d.get("rain", {}).get("1h", 0.0)
    return {
        "temperature_c": float(d["main"]["temp"]),
        "humidity_pct": float(d["main"]["humidity"]),
        "precipitation_mm": float(rain_1h),
        "rain_prob": 1.0 if rain_1h > 0 else 0.0,
        "wind_speed": float(d["wind"].get("speed", 0.0)),
        "wind_direction": float(d["wind"].get("deg", 0.0)),
    }


def fetch_openweather_uv() -> float:
    url = (
        f"https://api.openweathermap.org/data/2.5/air_pollution"
        f"?lat={SETTINGS.lat}&lon={SETTINGS.lon}&appid={SETTINGS.openweather_api_key}"
    )
    # Use Open-Meteo for free hourly UV index when OneCall 3.0 isn't enabled
    om_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={SETTINGS.lat}&longitude={SETTINGS.lon}&current=uv_index,precipitation_probability"
    )
    try:
        r = requests.get(om_url, timeout=15)
        r.raise_for_status()
        cur = r.json().get("current", {})
        return float(cur.get("uv_index", 0.0)), float(cur.get("precipitation_probability", 0.0)) / 100.0
    except Exception:
        return 0.0, 0.0


def fetch_aqicn_current() -> dict:
    url = f"https://api.waqi.info/feed/geo:{SETTINGS.lat};{SETTINGS.lon}/?token={SETTINGS.aqicn_api_key}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != "ok":
        return {"aqi": None, "pm2_5": None, "pm10": None}
    data = payload["data"]
    iaqi = data.get("iaqi", {})
    return {
        "aqi": float(data["aqi"]) if data.get("aqi") is not None else None,
        "pm2_5": float(iaqi["pm25"]["v"]) if "pm25" in iaqi else None,
        "pm10": float(iaqi["pm10"]["v"]) if "pm10" in iaqi else None,
    }


def fetch_fused_current_row(timestamp_utc) -> pd.DataFrame:
    ow = fetch_openweather_current()
    uv_idx, rain_prob = fetch_openweather_uv()
    aq = fetch_aqicn_current()

    ts = pd.Timestamp(timestamp_utc)
    ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    row = {
        "timestamp_utc": ts_utc,
        "aqi": aq["aqi"],
        "pm2_5": aq["pm2_5"],
        "pm10": aq["pm10"],
        "temperature_c": ow["temperature_c"],
        "precipitation_mm": ow["precipitation_mm"],
        "rain_prob": rain_prob if rain_prob > 0 else ow["rain_prob"],
        "humidity_pct": ow["humidity_pct"],
        "uv_index": uv_idx,
        "wind_speed": ow["wind_speed"],
        "wind_direction": ow["wind_direction"],
    }
    return pd.DataFrame([row])


def fetch_historical_openmeteo(start_date: str, end_date: str) -> pd.DataFrame:
    weather_url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={SETTINGS.lat}&longitude={SETTINGS.lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,shortwave_radiation"
    )
    aq_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={SETTINGS.lat}&longitude={SETTINGS.lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=us_aqi,pm2_5,pm10,uv_index"
    )
    w = requests.get(weather_url, timeout=30).json()["hourly"]
    a = requests.get(aq_url, timeout=30).json()["hourly"]

    df_w = pd.DataFrame(w)
    df_a = pd.DataFrame(a)
    df = df_w.merge(df_a, on="time", how="inner")
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    df = df.rename(columns={
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "humidity_pct",
        "precipitation": "precipitation_mm",
        "wind_speed_10m": "wind_speed",
        "wind_direction_10m": "wind_direction",
        "us_aqi": "aqi",
    })
    df["rain_prob"] = (df["precipitation_mm"] > 0.1).astype(float)
    df["wind_speed"] = df["wind_speed"] / 3.6  # km/h -> m/s
    keep = [
        "timestamp_utc", "aqi", "pm2_5", "pm10", "temperature_c",
        "precipitation_mm", "rain_prob", "humidity_pct", "uv_index",
        "wind_speed", "wind_direction",
    ]
    return df[keep]
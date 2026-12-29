from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureContract:
    feature_columns: list[str]
    horizons: tuple[int, ...] = (24, 48, 72)


def build_causal_features(df: pd.DataFrame, horizons: tuple[int, ...] = (24, 48, 72)) -> pd.DataFrame:
    out = df.sort_values("timestamp_utc").drop_duplicates("timestamp_utc").copy()
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)

    # Cyclical & Karachi context candidates
    hour = out["timestamp_utc"].dt.hour
    dow = out["timestamp_utc"].dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["is_weekend"] = (dow >= 4).astype(int)  # Fri/Sat context; adjust to spec
    out["pm_ratio"] = out["pm2_5"] / out["pm10"].replace(0, np.nan)

    if {"wind_speed", "wind_deg"}.issubset(out.columns):
        rad = np.deg2rad(out["wind_deg"])
        out["wind_u"] = -out["wind_speed"] * np.sin(rad)
        out["wind_v"] = -out["wind_speed"] * np.cos(rad)

    # Strictly causal lags & rolling summaries (no bfill/ffill target leakage)
    for col in ["us_aqi", "pm2_5", "pm10"]:
        for lag in (1, 3, 6, 12, 24):
            out[f"{col}_lag_{lag}h"] = out[col].shift(lag)
        out[f"{col}_roll_mean_24h"] = out[col].shift(1).rolling(24, min_periods=12).mean()

    # Direct horizon targets (avoids iterative rollout error compounding)
    for h in horizons:
        out[f"target_aqi_{h}h"] = out["us_aqi"].shift(-h)

    return out
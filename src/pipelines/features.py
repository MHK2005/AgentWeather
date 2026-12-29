import numpy as np
import pandas as pd
from src.config import TARGET_METRICS


def impute_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Documented imputation: sort UTC ascending, forward-fill short sensor gaps only,
    then fill remaining leading nulls with column median."""
    out = df.sort_values("timestamp_utc").drop_duplicates("timestamp_utc").copy()
    num_cols = [c for c in out.columns if c != "timestamp_utc"]
    out[num_cols] = out[num_cols].ffill(limit=6)
    for col in num_cols:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())
    return out


def build_features(df: pd.DataFrame, add_targets: bool = True) -> pd.DataFrame:
    out = impute_causal(df)
    ts = pd.to_datetime(out["timestamp_utc"], utc=True)
    out["timestamp_utc"] = ts

    # Time-based & cyclical features
    hour = ts.dt.hour
    dow = ts.dt.dayofweek
    month = ts.dt.month
    out["hour"] = hour
    out["day_of_week"] = dow
    out["month"] = month
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Derived wind vectors & PM ratio
    rad = np.deg2rad(out["wind_direction"])
    out["wind_u"] = -out["wind_speed"] * np.sin(rad)
    out["wind_v"] = -out["wind_speed"] * np.cos(rad)
    out["pm_ratio"] = out["pm2_5"] / out["pm10"].replace(0, np.nan)
    out["pm_ratio"] = out["pm_ratio"].fillna(0.0).clip(0.0, 2.0)

    # Strictly causal lags, rolling means, and rate of change
    for col in TARGET_METRICS:
        out[f"{col}_lag_1h"] = out[col].shift(1)
        out[f"{col}_lag_24h"] = out[col].shift(24)
        out[f"{col}_roc_1h"] = out[col] - out[col].shift(1)
        out[f"{col}_roll_mean_24h"] = out[col].shift(1).rolling(24, min_periods=6).mean()

    if add_targets:
        for col in TARGET_METRICS:
            out[f"target_{col}_24h"] = out[col].shift(-24)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"timestamp_utc"} | {c for c in df.columns if c.startswith("target_")}
    return [c for c in df.columns if c not in exclude]
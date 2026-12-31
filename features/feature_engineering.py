"""Feature engineering + 24-hour-ahead targets.

LEAKAGE RULES
  * Every feature at time t uses only observations with timestamp <= t (lags use positive shifts,
    rolling windows are trailing, rate-of-change is a backward difference).
  * Targets are the value at t+24h (negative shift) and live in `target_*` columns. They are never
    part of the feature list (`feature_columns`) and the newest 24 rows have NaN targets, so they are
    used for forecasting only.
  * The naive baseline for a row is the *current* value, i.e. exactly the value 24 hours before the
    target time (persistence over 24 h) - see `baseline_column`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

CORE = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
LAGS = [1, 3, 6, 12, 24, 48]
ROLL = [6, 24, 72]
NON_FEATURE = {"ts", "city", "data_source", "imputed_cols"}


def add_wind_components(df: pd.DataFrame) -> pd.DataFrame:
    rad = np.radians(df["wind_direction"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    return df


def build_features(obs: pd.DataFrame, with_targets: bool = True) -> pd.DataFrame:
    """obs: hourly-aligned imputed observations (columns ts + config.OBS_COLUMNS)."""
    df = obs.sort_values("ts").reset_index(drop=True).copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = add_wind_components(df)
    new: dict[str, pd.Series] = {}

    # --- time features -------------------------------------------------------------
    h, doy = df["ts"].dt.hour, df["ts"].dt.dayofyear
    new["hour"] = h
    new["dayofweek"] = df["ts"].dt.dayofweek
    new["month"] = df["ts"].dt.month
    new["hour_sin"] = np.sin(2 * np.pi * h / 24)
    new["hour_cos"] = np.cos(2 * np.pi * h / 24)
    new["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    new["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    base_cols = CORE + ["wind_dir_sin", "wind_dir_cos"]
    for c in base_cols:
        s = df[c]
        for lag in LAGS:
            new[f"{c}_lag{lag}"] = s.shift(lag)
        for w in ROLL:
            r = s.rolling(w, min_periods=max(2, w // 2))
            new[f"{c}_rmean{w}"] = r.mean()
            if c in CORE:
                new[f"{c}_rstd{w}"] = r.std()
        # rate of change (backward difference): value now minus value k hours ago
        for k in (1, 3, 6):
            new[f"{c}_roc{k}"] = s - s.shift(k)
    new["precip_sum6"] = df["precipitation"].rolling(6, min_periods=3).sum()
    new["precip_sum24"] = df["precipitation"].rolling(24, min_periods=12).sum()
    # pollutant context (current + 24h mean)
    for c in ("pm2_5", "pm10", "ozone", "no2"):
        new[f"{c}_rmean24"] = df[c].rolling(24, min_periods=12).mean()

    out = pd.concat([df, pd.DataFrame(new)], axis=1)

    # --- targets (value at t+24h) --------------------------------------------------
    if with_targets:
        H = config.HORIZON_H
        for t in config.REG_TARGETS:
            out[f"target_{t}"] = out[t].shift(-H)
        fut_p = out["precipitation"].shift(-H)
        out[f"target_{config.CLS_TARGET}"] = np.where(fut_p.isna(), np.nan, (fut_p >= config.RAIN_MM).astype(float))
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in NON_FEATURE or c.startswith("target_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def baseline_column(target: str) -> str:
    """Naive baseline = value 24 h before the target time = the current observation of that variable."""
    return target

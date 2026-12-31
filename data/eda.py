"""Exploratory data analysis helpers for the six metrics (used by the dashboard's Weather Analytics page)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller

# the six user-facing metrics -> observation column
EDA_COLUMNS = {"AQI": "aqi", "Temperature (°C)": "temperature", "Precipitation (mm)": "precipitation",
               "Humidity (%)": "humidity", "UV index": "uv_index", "Wind speed (m/s)": "wind_speed"}


def summary_table(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, c in EDA_COLUMNS.items():
        s = obs[c].dropna()
        if s.empty:
            continue
        try:
            adf_p = float(adfuller(s.iloc[-3000:], maxlag=24, autolag=None)[1])
        except Exception:
            adf_p = float("nan")
        rows.append({"metric": label, "n": len(s), "missing_%": round(100 * obs[c].isna().mean(), 2),
                     "mean": s.mean(), "std": s.std(), "min": s.min(), "p25": s.quantile(.25),
                     "median": s.median(), "p75": s.quantile(.75), "max": s.max(),
                     "skew": s.skew(), "adf_p": adf_p,
                     "stationary(adf p<0.05)": bool(adf_p < 0.05)})
    return pd.DataFrame(rows).round(3)


def diurnal_profile(obs: pd.DataFrame, col: str) -> pd.DataFrame:
    return obs.groupby(obs["ts"].dt.hour)[col].agg(["mean", "std"]).reset_index().rename(columns={"ts": "hour"})


def monthly_profile(obs: pd.DataFrame, col: str) -> pd.DataFrame:
    g = obs.groupby(obs["ts"].dt.to_period("M"))[col].mean()
    return pd.DataFrame({"month": g.index.astype(str), "mean": g.values})


def autocorrelation(obs: pd.DataFrame, col: str, nlags: int = 72) -> pd.DataFrame:
    s = obs[col].interpolate(limit=6).dropna().iloc[-5000:]
    if len(s) < nlags * 2:
        return pd.DataFrame({"lag": [], "acf": []})
    return pd.DataFrame({"lag": range(nlags + 1), "acf": acf(s, nlags=nlags, fft=True)})


def correlation_matrix(obs: pd.DataFrame) -> pd.DataFrame:
    d = obs[list(EDA_COLUMNS.values())].rename(columns={v: k for k, v in EDA_COLUMNS.items()})
    return d.corr().round(3)

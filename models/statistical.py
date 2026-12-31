"""Statistical model family: SARIMAX with a 24-hour season.

How it is used (important for the 'no leakage' requirement):
  * Parameters are fitted ONCE on the most recent FIT_HOURS of the *training* period only.
  * To forecast from an origin t, those frozen parameters are applied (Kalman filter, no re-fit)
    to the trailing WINDOW hours that end at t, then we ask for 24 steps ahead and keep the last one.
  * The same function is used for validation, test and live inference.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config

ORDER = (1, 0, 1)
SEASONAL = (1, 1, 0, 24)
FIT_HOURS = 24 * 45       # fit window (keeps fitting time bounded)
WINDOW = 24 * 5           # history window the frozen model is applied to at forecast time
CLIPS = {"aqi": (0, 500), "precipitation": (0, 300), "humidity": (0, 100), "uv_index": (0, 16),
         "wind_speed": (0, 80), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1)}


def _clean(s: pd.Series) -> pd.Series:
    return s.ffill().bfill()


def fit(series_train: pd.Series, target: str) -> dict:
    """series_train: hourly series (training period only). Returns a picklable spec."""
    y = _clean(series_train.iloc[-FIT_HOURS:]).astype(float).values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(y, order=ORDER, seasonal_order=SEASONAL, enforce_stationarity=False,
                      enforce_invertibility=False)
        res = mod.fit(disp=False, maxiter=60, method="lbfgs")
    return {"order": ORDER, "seasonal": SEASONAL, "params": np.asarray(res.params), "target": target,
            "aic": float(res.aic), "n_fit": int(len(y))}


def predict(spec: dict, series: pd.Series, positions: np.ndarray) -> np.ndarray:
    """Forecast value at (position + 24 h) for each origin position in `series` (hourly, integer-indexed)."""
    vals = series.values.astype(float)
    out = np.full(len(positions), np.nan)
    lo, hi = CLIPS.get(spec["target"], (-np.inf, np.inf))
    for k, pos in enumerate(positions):
        start = max(0, pos - WINDOW + 1)
        w = vals[start: pos + 1]
        if len(w) < 48 or np.isnan(w).all():
            continue
        w = pd.Series(w).ffill().bfill().values
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(w, order=spec["order"], seasonal_order=spec["seasonal"],
                              enforce_stationarity=False, enforce_invertibility=False).filter(spec["params"])
                f = res.forecast(config.HORIZON_H)
            out[k] = float(np.clip(f[-1], lo, hi))
        except Exception:
            out[k] = np.nan
    return out

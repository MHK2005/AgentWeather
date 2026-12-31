"""Splitting and scoring shared by all model families.

* Chronological train / validation / test split (70/15/15) - never shuffled.
* A 24-hour EMBARGO is removed at the end of train and validation: a row at time t has its label at
  t+24h, so without the embargo the last training labels would fall inside the validation period.
* Every family is scored on exactly the same evaluation rows (`eval_mask`) so the comparison is fair.
* Baseline = naive persistence (value 24 h before the target time).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

EVAL_STRIDE = 6  # score every 6th hour: keeps SARIMAX walk-forward affordable, same rows for all models


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res, ss_tot = np.sum((y - p) ** 2), np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def score(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    if ok.sum() < 5:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": int(ok.sum())}
    return {"rmse": rmse(y[ok], p[ok]), "mae": mae(y[ok], p[ok]), "r2": r2(y[ok], p[ok]), "n": int(ok.sum())}


def circular_mae_deg(sin_true, cos_true, sin_pred, cos_pred) -> float:
    """Mean absolute angular error (degrees) between two direction vectors."""
    a = np.degrees(np.arctan2(sin_true, cos_true))
    b = np.degrees(np.arctan2(sin_pred, cos_pred))
    d = np.abs((a - b + 180) % 360 - 180)
    return float(np.nanmean(d))


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Re-index to a strictly hourly grid (missing hours become NaN rows) so integer positions
    map to time exactly (needed by SARIMAX windows and LSTM sequences)."""
    d = df.sort_values("ts").drop_duplicates("ts").set_index("ts")
    full = pd.date_range(d.index.min(), d.index.max(), freq="h", name="ts")
    return d.reindex(full).reset_index()


def time_split(n: int, train=0.70, val=0.15, embargo: int = config.HORIZON_H):
    """Return index arrays (train, val, test) for a frame of length n."""
    i_tr, i_va = int(n * train), int(n * (train + val))
    tr = np.arange(0, i_tr - embargo)
    va = np.arange(i_tr, i_va - embargo)
    te = np.arange(i_va, n)
    return tr, va, te


def eval_mask(df: pd.DataFrame, idx: np.ndarray, target: str) -> np.ndarray:
    """Positions in idx used for scoring: labelled rows, every EVAL_STRIDE-th hour."""
    sub = df.iloc[idx]
    ok = sub[f"target_{target}"].notna().values & (sub["ts"].dt.hour.values % EVAL_STRIDE == 0)
    return idx[ok]


def baseline_predictions(df: pd.DataFrame, idx: np.ndarray, target: str) -> np.ndarray:
    """Persistence: the forecast for t+24h is the value observed at t (== 24h before the target time)."""
    return df[target].iloc[idx].values.astype(float)

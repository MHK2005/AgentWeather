"""Unified inference for any registered model (statistical / classical / deep learning)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models import lstm, statistical

PHYSICAL = {"aqi": (0, 500), "precipitation": (0, 300), "humidity": (0, 100), "uv_index": (0, 16),
            "wind_speed": (0, 80), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
            "temperature": (-60, 60)}


def postprocess(target: str, values: np.ndarray) -> np.ndarray:
    lo, hi = PHYSICAL.get(target, (-np.inf, np.inf))
    return np.clip(values, lo, hi)


@lru_cache(maxsize=32)
def _load_joblib(path: str):
    return joblib.load(path)


@lru_cache(maxsize=4)
def _load_lstm(path: str):
    return lstm.load(Path(path))


def predict(row: dict, df: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    """df must be hourly-contiguous (models.evaluation.prepare_frame). Returns predictions for t+24h."""
    target, family, folder = row["target"], row["family"], Path(row["path"])
    positions = np.asarray(positions)
    if family == "statistical":
        spec = _load_joblib(str(folder / "model.joblib"))
        out = statistical.predict(spec, df[spec["target"]], positions)
    elif family == "classical":
        art = _load_joblib(str(folder / "model.joblib"))
        X = df[art["features"]].iloc[positions].astype(float)
        out = art["model"].predict(X)
    elif family == "deep_learning":
        out = lstm.predict(_load_lstm(str(folder)), df, positions)[target].values
    else:
        raise ValueError(f"unknown family {family}")
    return postprocess(target, np.asarray(out, float))


def predict_rain_probability(row: dict, df: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    art = _load_joblib(str(Path(row["path"]) / "model.joblib"))
    X = df[art["features"]].iloc[np.asarray(positions)].astype(float)
    return art["model"].predict_proba(X)[:, 1]


def clear_cache() -> None:
    _load_joblib.cache_clear()
    _load_lstm.cache_clear()

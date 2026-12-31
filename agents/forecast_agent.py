"""Agent 1 - Forecast Agent.

Every model predicts the value 24 h after its *forecast origin* t. To get a full next-24-hours curve
we use the newest 24 origins: origin T-23 predicts T+1, ..., origin T predicts T+24. Each of those
forecasts uses only data up to its own origin, so the curve is honest (no look-ahead).
Steps: load latest features -> load the ACTIVE model of every target from the registry -> predict ->
append to the Forecast Ledger -> hand the table to the Alert and Weather Report agents.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from database import db
from features.feature_store import FeatureStore
from models import evaluation as ev, predictor
from models.registry import ModelRegistry

log = logging.getLogger(__name__)
HISTORY_ROWS = 24 * 10          # enough for SARIMAX window (120 h) + LSTM sequence (48 h) + 72 h rolling


def run(state: dict, store: FeatureStore | None = None) -> dict:
    store = store or FeatureStore()
    city = state["city"]["name"]
    reg = ModelRegistry(city)
    feats = store.latest_features(city, HISTORY_ROWS)
    if feats.empty:
        raise RuntimeError(f"No features for {city}: run the ingestion/backfill first")
    df = ev.prepare_frame(feats)
    n = len(df)
    positions = np.arange(max(0, n - config.HORIZON_H), n)
    origins = df["ts"].iloc[positions].reset_index(drop=True)
    data_source = str(df["data_source"].dropna().iloc[-1]) if df["data_source"].notna().any() else "unknown"

    models = {t: reg.active(t) for t in config.REG_TARGETS}
    missing = [t for t, m in models.items() if m is None]
    if missing:
        raise RuntimeError(f"No active model for {missing}. Run the training pipeline first.")

    preds = {}
    for t, row in models.items():
        preds[t] = predictor.predict(row, df, positions)
    out = pd.DataFrame({"origin": origins})
    out["target_time"] = out["origin"] + pd.Timedelta(hours=config.HORIZON_H)
    for t in ("aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"):
        out[t] = preds[t]
    out["wind_direction"] = np.degrees(np.arctan2(preds["wind_dir_sin"], preds["wind_dir_cos"])) % 360
    cls = reg.active(config.CLS_TARGET)
    if cls is not None:
        out["rain_probability"] = predictor.predict_rain_probability(cls, df, positions)
    else:
        out["rain_probability"] = np.nan

    now = db.ts_str(db.utcnow())
    latest_origin = out["origin"].max()
    rows = []
    for _, r in out.iterrows():
        for metric in ("aqi", "temperature", "precipitation", "rain_probability", "humidity",
                       "uv_index", "wind_speed", "wind_direction"):
            if pd.isna(r[metric]):
                continue
            tname = metric if metric in models else config.CLS_TARGET if metric == "rain_probability" else "wind_dir_sin"
            m = models.get(tname) or cls
            rows.append({"run_id": state.get("run_id"), "city": city, "issued_at": db.ts_str(r["origin"]),
                         "target_time": db.ts_str(r["target_time"]), "metric": metric,
                         "predicted_value": float(r[metric]), "model_name": f"{m['family']}:{m['name']}" if m else None,
                         "data_source": data_source, "generated_at": now,
                         "backfilled": int(r["origin"] != latest_origin)})
    written = store.write_forecasts(rows)

    table = out.drop(columns="origin").copy()
    table["target_time"] = table["target_time"].astype(str)
    cur = df.iloc[-1]
    current = {c: (None if pd.isna(cur[c]) else float(cur[c])) for c in
               ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "uv_index", "aqi"]}
    current["ts"] = str(cur["ts"])
    log.info("Forecast Agent: %d new ledger rows for %s (origin %s)", written, city, latest_origin)
    return {"forecast_table": table.to_dict("records"), "current_obs": current,
            "issued_at": db.ts_str(latest_origin), "data_source": data_source,
            "model_names": {t: f"{m['family']}:{m['name']}" for t, m in models.items()}}

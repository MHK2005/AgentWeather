"""Ingestion + historical backfill.

The *same* code path serves both: `ingest(city, hours_back=...)` is what the hourly job runs
(short window), `backfill(city, days=...)` runs it for a long past window to build training data.
Targets are created by shifting observations 24 h ahead; the newest 24 h therefore have no target
and are used for forecasting only.
"""
from __future__ import annotations

import json
import logging
import uuid

import pandas as pd

import config
from data import ingestion, preprocessing
from database import db
from features.feature_engineering import build_features
from features.feature_store import FeatureStore

log = logging.getLogger(__name__)
CONTEXT_HOURS = 24 * 5  # extra history needed for 72 h rolling windows and 48 h lags


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def log_run(kind: str, city: str, run_id: str, started, status: str, details: dict, path=None) -> None:
    db.insert_row("pipeline_runs", {"run_id": run_id, "kind": kind, "city": city,
                                    "started_at": db.ts_str(started), "finished_at": db.ts_str(db.utcnow()),
                                    "status": status, "details": json.dumps(details, default=str)}, path)


def ingest(city: dict, hours_back: int = 24 * 7, mode: str | None = None,
           store: FeatureStore | None = None, end=None) -> dict:
    store = store or FeatureStore()
    mode = (mode or config.DATA_MODE).lower()
    run_id, started = new_run_id(), db.utcnow()
    name = city["name"]
    end = pd.Timestamp(end) if end is not None else pd.Timestamp(db.utcnow()).floor("h")
    start = end - pd.Timedelta(hours=hours_back)
    try:
        existing = store.data_sources(name)
        want = "demo_synthetic" if mode == "demo" else "open-meteo"
        if existing and want not in existing:
            raise ValueError(
                f"City '{name}' already holds data from {existing} but this run would add '{want}'. "
                "Refusing to mix demo and real data - use another city name or delete storage/agentweather.db.")
        raw, source = ingestion.fetch_observations(city, start, end, mode)
        if raw.empty:
            raise ingestion.ApiError("API returned no rows")
        fused = preprocessing.impute(raw)
        n_obs = store.write_observations(fused, name, source)

        ctx_start = start - pd.Timedelta(hours=CONTEXT_HOURS)
        hist = store.read_observations(name, ctx_start, end)
        full = preprocessing.impute(hist[["ts"] + config.OBS_COLUMNS])
        feats = build_features(full, with_targets=True)
        # rows 24 h before `start` can only now receive their target
        feats = feats[feats["ts"] >= start - pd.Timedelta(hours=config.HORIZON_H + 1)]
        n_feat = store.write_features(feats, name, source)
        details = {"rows_observations": n_obs, "rows_features": n_feat, "start": str(start),
                   "end": str(end), "data_source": source,
                   "last_target_ts": str(feats.dropna(subset=["target_aqi"])["ts"].max())}
        log_run("ingestion", name, run_id, started, "success", details)
        log.info("Ingestion ok for %s: %s", name, details)
        return {"run_id": run_id, "status": "success", **details}
    except Exception as exc:
        log_run("ingestion", name, run_id, started, "failed", {"error": repr(exc)})
        log.error("Ingestion failed for %s: %s", name, exc)
        raise


def backfill(city: dict, days: int = 365, mode: str | None = None, store: FeatureStore | None = None,
             end=None) -> dict:
    """Historical backfill: same script, longer window."""
    return ingest(city, hours_back=days * 24, mode=mode, store=store, end=end)

"""Service layer shared by the FastAPI backend and the Streamlit dashboard.

The dashboard imports these functions directly (so it can be deployed alone on Streamlit Community
Cloud); the FastAPI routes expose the same functions over HTTP.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

import config
from agents.graph import run_agents
from data import eda, ingestion
from data.backfill import backfill, ingest
from database import db
from explainability import shap_analysis
from features.feature_store import FeatureStore
from models import evaluation as ev, predictor
from models.registry import ModelRegistry, slug
from models.training import train_all

log = logging.getLogger(__name__)
METRIC_ORDER = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def store() -> FeatureStore:
    return FeatureStore()


# ------------------------------------------------------------------------------ cities
def known_cities() -> list[str]:
    df = db.read_sql("SELECT DISTINCT city FROM features ORDER BY city")
    return df["city"].tolist()


def search_city(q: str) -> list[dict]:
    return ingestion.geocode(q)


def city_record(name: str, candidates: list[dict] | None = None) -> dict:
    """Coordinates for a city name: from candidates, saved state, defaults, or the offline list."""
    for c in (candidates or []):
        if c["name"] == name:
            return c
    saved = db.get_state(name, "city_record")
    if saved:
        return saved
    for c in [config.DEFAULT_CITY] + config.KNOWN_CITIES:
        if c["name"] == name:
            return c
    raise KeyError(f"Unknown city {name!r}: search for it first so coordinates are available")


def remember_city(city: dict) -> None:
    db.set_state(city["name"], "city_record", city)


# ------------------------------------------------------------------------------ status
def data_status(city: str) -> dict:
    fs = store()
    srcs = fs.data_sources(city)
    latest = db.read_sql("SELECT MAX(ts) ts, COUNT(*) n FROM features WHERE city=?", [city])
    reg = ModelRegistry(city)
    return {"city": city, "data_sources": srcs, "is_demo": "demo_synthetic" in srcs,
            "mode": config.DATA_MODE, "feature_rows": int(latest["n"].iloc[0] or 0),
            "latest_ts": latest["ts"].iloc[0], "models_active": int(len(reg.table(active_only=True))),
            "groq_configured": bool(config.GROQ_API_KEY), "hopsworks_configured": bool(config.HOPSWORKS_API_KEY)}


# ------------------------------------------------------------------------------ forecast views
def latest_forecast(city: str) -> pd.DataFrame:
    """Next-24-hours table: for every target hour the most recently issued forecast of each metric."""
    led = db.read_sql("SELECT * FROM forecast_ledger WHERE city=? ORDER BY issued_at", [city])
    if led.empty:
        return pd.DataFrame()
    last_origin = led["issued_at"].max()
    first_target = pd.Timestamp(last_origin) + pd.Timedelta(hours=1)
    led = led[pd.to_datetime(led["target_time"]) >= first_target]
    led = led.sort_values("issued_at").drop_duplicates(["target_time", "metric"], keep="last")
    tbl = led.pivot(index="target_time", columns="metric", values="predicted_value").reset_index()
    tbl["target_time"] = pd.to_datetime(tbl["target_time"])
    return tbl.sort_values("target_time").reset_index(drop=True)


def current_observation(city: str) -> dict:
    obs = store().read_observations(city).tail(1)
    return {} if obs.empty else obs.iloc[0].to_dict()


def active_alerts(city: str) -> list[dict]:
    return (db.get_state(city, "graph_state", {}) or {}).get("active_alerts", [])


def latest_report(city: str) -> dict | None:
    df = db.read_sql("SELECT * FROM reports WHERE city=? ORDER BY id DESC LIMIT 1", [city])
    return None if df.empty else df.iloc[0].to_dict()


def alert_history(city: str, limit: int = 200) -> pd.DataFrame:
    return db.read_sql("SELECT * FROM alerts WHERE city=? ORDER BY id DESC LIMIT ?", [city, limit])


def history_vs_predicted(city: str, metric: str, hours: int = 96) -> tuple[pd.DataFrame, str]:
    """Actual vs predicted series. Uses verified live forecasts from the ledger when enough exist,
    otherwise an out-of-sample BACKTEST over the test period (clearly labelled)."""
    fs = store()
    obs = fs.read_observations(city).tail(hours + 24)
    if obs.empty or metric not in obs.columns:
        return pd.DataFrame(), "none"
    led = db.read_sql("SELECT target_time, predicted_value FROM forecast_ledger WHERE city=? AND metric=? "
                      "AND backfilled=0 ORDER BY issued_at", [city, metric])
    if not led.empty:
        led["ts"] = pd.to_datetime(led["target_time"])
        j = led.drop_duplicates("ts", keep="last").merge(obs[["ts", metric]], on="ts", how="inner")
        if len(j) >= 12:
            return j.rename(columns={metric: "actual", "predicted_value": "predicted"})[["ts", "actual", "predicted"]].tail(hours), "live"
    reg = ModelRegistry(city)
    row = reg.active(metric)
    feats = fs.read_features(city, labeled_only=True)
    if row is None or feats.empty:
        return pd.DataFrame(), "none"
    df = ev.prepare_frame(fs.read_features(city))
    labeled = df[df[f"target_{metric}"].notna()]
    pos = labeled.index.values[-hours:]
    pred = predictor.predict(row, df, pos)
    out = pd.DataFrame({"ts": df["ts"].iloc[pos].values + pd.Timedelta(hours=config.HORIZON_H),
                        "actual": df[f"target_{metric}"].iloc[pos].values, "predicted": pred})
    return out, "backtest"


# ------------------------------------------------------------------------------ analytics
def observations(city: str) -> pd.DataFrame:
    return store().read_observations(city)


def eda_bundle(city: str) -> dict:
    obs = observations(city)
    return {"obs": obs, "summary": eda.summary_table(obs) if not obs.empty else pd.DataFrame(),
            "corr": eda.correlation_matrix(obs) if not obs.empty else pd.DataFrame()}


# ------------------------------------------------------------------------------ models
def training_summary(city: str) -> dict | None:
    p = config.ARTIFACT_DIR / slug(city) / "training_summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def model_comparison(city: str) -> pd.DataFrame:
    """Long table: target x model (baseline + 3 families) x split with RMSE / MAE / R2."""
    s = training_summary(city)
    if not s:
        return pd.DataFrame()
    rows = []
    for target, fams in s["results"].items():
        for fam, v in fams.items():
            if fam == "baseline":
                name = "naive (24h ago)"
            else:
                name = f"{fam}:{v.get('name', '')}"
            for split in ("val", "test"):
                m = v.get(split)
                if m:
                    rows.append({"target": target, "family": fam, "model": name, "split": split,
                                 "rmse": m.get("rmse"), "mae": m.get("mae"), "r2": m.get("r2")})
    return pd.DataFrame(rows)


def registry_table(city: str) -> pd.DataFrame:
    return ModelRegistry(city).table()


def shap_artifact(city: str, target: str) -> dict | None:
    return shap_analysis.load(city, target)


def shap_latest(city: str, target: str, top_k: int = 10) -> pd.DataFrame:
    reg = ModelRegistry(city)
    row = reg.active(target)
    cls = row if row and row["family"] == "classical" else None
    # SHAP always explains the XGBoost model; use the newest classical artifact of this target
    hist = reg.table()
    cand = hist[(hist["target"] == target) & (hist["family"] == "classical")]
    if cand.empty:
        return pd.DataFrame()
    path = cand.iloc[0]["path"]
    feats = store().latest_features(city, 1)
    if feats.empty:
        return pd.DataFrame()
    return shap_analysis.explain_row(path, feats, top_k)


# ------------------------------------------------------------------------------ drift + logs
def drift_log(city: str, limit: int = 2000) -> pd.DataFrame:
    return db.read_sql("SELECT * FROM drift_log WHERE city=? ORDER BY id DESC LIMIT ?", [city, limit])


def agent_calls(city: str, limit: int = 500) -> pd.DataFrame:
    return db.read_sql("SELECT * FROM agent_call_log WHERE city=? ORDER BY id DESC LIMIT ?", [city, limit])


def agent_runs(city: str, limit: int = 200) -> pd.DataFrame:
    return db.read_sql("SELECT * FROM pipeline_runs WHERE city=? ORDER BY id DESC LIMIT ?", [city, limit])


def api_failures(city: str | None = None, limit: int = 200) -> pd.DataFrame:
    if city:
        return db.read_sql("SELECT * FROM api_failure_log WHERE city=? OR city IS NULL ORDER BY id DESC LIMIT ?", [city, limit])
    return db.read_sql("SELECT * FROM api_failure_log ORDER BY id DESC LIMIT ?", [limit])


def ledger(city: str, limit: int = 500) -> pd.DataFrame:
    return db.read_sql("SELECT * FROM forecast_ledger WHERE city=? ORDER BY id DESC LIMIT ?", [city, limit])


def team_alerts(city: str) -> list[dict]:
    return db.get_state(city, "team_alerts", []) or []


# ------------------------------------------------------------------------------ actions (real work, no stubs)
def action_ingest(city: dict, hours_back: int = 24 * 7) -> dict:
    remember_city(city)
    return ingest(city, hours_back=hours_back)


def action_bootstrap(city: dict, days: int = 120) -> dict:
    """Backfill history, train all models, run the agents once. Takes a few minutes."""
    remember_city(city)
    r1 = backfill(city, days=days)
    r2 = train_all(city["name"], trigger="bootstrap")
    st = run_agents(city, trigger="daily", force_report=True)
    return {"backfill": r1, "training_seconds": r2["seconds"], "agents": st.get("node_status")}


def action_train(city: str, trigger: str = "manual") -> dict:
    return train_all(city, trigger=trigger)


def action_run_agents(city: dict, force_report: bool = False) -> dict:
    st = run_agents(city, trigger="manual", force_report=force_report)
    return {"node_status": st.get("node_status"), "errors": st.get("errors"),
            "alerts": len(st.get("alerts", [])), "drift": (st.get("drift") or {}).get("drifted")}

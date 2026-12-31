"""Agent 4 - Drift Detection Agent.

DATA DRIFT  : live features (last 7 days) vs the TRAINING distribution saved at training time.
              score = Population Stability Index over training deciles; drift if PSI > 0.2 (the usual
              "significant shift" rule of thumb). A two-sample KS test is logged too and also flags
              drift when p < 0.001 and the KS statistic > 0.25 (a large, not merely significant, shift).
MODEL DRIFT : recent forecast error vs the usual (validation) error of the active model.
              score = recent RMSE / validation RMSE over verified ledger forecasts (target time already
              observed); drift if the ratio > 1.5.
ACTION      : every check is written to the Drift Log. If anything drifted the team is alerted (log +
              persisted team alert) and an extra training run is requested. How it is "started" is set by
              DRIFT_AUTO_TRAIN: `flag` (default, only records the request), `inline` (train right now),
              `dispatch` (fire a GitHub repository_dispatch event; the train workflow listens to it).
A 12 h cool-down prevents retraining loops.
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
from scipy import stats

import config
from database import db
from features.feature_store import FeatureStore
from models.registry import ModelRegistry, slug

log = logging.getLogger(__name__)
COOLDOWN_H = 12
MODEL_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]
METRIC_OF = {"wind_speed": "wind"}


def psi(reference_edges: list[float], live: np.ndarray, eps: float = 1e-4) -> float:
    edges = np.array(reference_edges, float)
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    exp = np.full(len(edges) - 1, 1.0 / (len(edges) - 1))   # deciles -> equal share by construction
    act = np.histogram(live, bins=edges)[0] / max(len(live), 1)
    exp, act = np.clip(exp, eps, None), np.clip(act, eps, None)
    return float(np.sum((act - exp) * np.log(act / exp)))


def _data_drift(city: str, store: FeatureStore) -> list[dict]:
    ref_path = config.ARTIFACT_DIR / slug(city) / "drift_reference.json"
    if not ref_path.exists():
        return []
    ref = json.loads(ref_path.read_text())
    live = store.latest_features(city, config.DRIFT["live_window_hours"])
    if len(live) < config.DRIFT["min_live_rows"]:
        return []
    per_metric: dict[str, dict] = {}
    for col, r in ref.items():
        x = live[col].dropna().values
        if len(x) < config.DRIFT["min_live_rows"] // 2:
            continue
        p = psi(r["edges"], x)
        ks = stats.ks_2samp(r["sample"], x)
        m = per_metric.setdefault(r["metric"], {"psi": 0.0, "psi_col": "", "ks_stat": 0.0, "ks_p": 1.0, "ks_col": ""})
        if p > m["psi"]:
            m["psi"], m["psi_col"] = p, col
        if ks.statistic > m["ks_stat"]:
            m["ks_stat"], m["ks_p"], m["ks_col"] = float(ks.statistic), float(ks.pvalue), col
    events = []
    for metric, m in per_metric.items():
        events.append({"metric": metric, "drift_type": "data_psi", "score": m["psi"],
                       "threshold": config.DRIFT["psi_threshold"], "drifted": m["psi"] > config.DRIFT["psi_threshold"],
                       "detail": m["psi_col"]})
        ks_drift = m["ks_p"] < config.DRIFT["ks_pvalue"] and m["ks_stat"] > 0.25
        events.append({"metric": metric, "drift_type": "data_ks", "score": m["ks_stat"], "threshold": 0.25,
                       "drifted": bool(ks_drift), "detail": f"{m['ks_col']} p={m['ks_p']:.2g}"})
    return events


def _model_drift(city: str, store: FeatureStore) -> list[dict]:
    reg = ModelRegistry(city)
    since = db.ts_str(db.utcnow() - pd.Timedelta(hours=config.DRIFT["live_window_hours"]))
    ledger = db.read_sql(
        "SELECT target_time, metric, predicted_value FROM forecast_ledger WHERE city=? AND target_time>=? "
        "AND metric IN ({})".format(",".join("?" * len(MODEL_METRICS))), [city, since, *MODEL_METRICS])
    if ledger.empty:
        return []
    obs = store.read_observations(city, start=ledger["target_time"].min())
    obs["target_time"] = obs["ts"].dt.strftime(db.TS_FMT)
    events = []
    for m in MODEL_METRICS:
        act = reg.active(m)
        if act is None or not act.get("val_rmse"):
            continue
        l = ledger[ledger["metric"] == m].drop_duplicates("target_time", keep="last")
        j = l.merge(obs[["target_time", m]], on="target_time", how="inner").dropna()
        if len(j) < config.DRIFT["min_error_rows"]:
            continue
        recent = float(np.sqrt(np.mean((j["predicted_value"] - j[m]) ** 2)))
        ratio = recent / max(float(act["val_rmse"]), 1e-9)
        events.append({"metric": METRIC_OF.get(m, m), "drift_type": "model_error", "score": ratio,
                       "threshold": config.DRIFT["model_error_ratio"],
                       "drifted": ratio > config.DRIFT["model_error_ratio"],
                       "detail": f"recent RMSE {recent:.3f} vs val RMSE {float(act['val_rmse']):.3f} (n={len(j)})"})
    return events


def _recently_trained(city: str) -> bool:
    df = db.read_sql("SELECT finished_at FROM pipeline_runs WHERE kind='training' AND status='success' "
                     "AND city=? ORDER BY id DESC LIMIT 1", [city])
    if df.empty:
        return False
    return pd.Timestamp(db.utcnow()) - pd.Timestamp(df["finished_at"].iloc[0]) < pd.Timedelta(hours=COOLDOWN_H)


def trigger_retraining(city: str, reason: str) -> str:
    mode = os.getenv("DRIFT_AUTO_TRAIN", "flag").lower()
    if _recently_trained(city):
        return "retrain suppressed (trained < 12h ago)"
    if mode == "inline":
        from models.training import train_all
        try:
            train_all(city, trigger="drift")
            return "retraining run completed (inline)"
        except Exception as exc:
            return f"retraining run FAILED (inline): {exc!r}"
    if mode == "dispatch":
        import requests
        token, repo = os.getenv("GITHUB_TOKEN", ""), os.getenv("GITHUB_REPOSITORY", "")
        if not token or not repo:
            return "retrain requested; dispatch skipped (GITHUB_TOKEN/GITHUB_REPOSITORY not set)"
        try:
            r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", timeout=config.HTTP_TIMEOUT,
                              headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                              json={"event_type": "drift-detected", "client_payload": {"city": city, "reason": reason}})
            r.raise_for_status()
            return "retraining dispatched to GitHub Actions"
        except Exception as exc:
            return f"retrain requested; dispatch FAILED: {exc!r}"
    return "retrain requested (flag only; DRIFT_AUTO_TRAIN=flag)"


def run(state: dict, store: FeatureStore | None = None) -> dict:
    store = store or FeatureStore()
    city = state["city"]["name"]
    events = _data_drift(city, store) + _model_drift(city, store)
    drifted = [e for e in events if e["drifted"]]
    action_all = "none"
    if drifted:
        reason = "; ".join(sorted({f"{e['metric']}/{e['drift_type']}" for e in drifted}))
        log.warning("DRIFT detected for %s: %s", city, reason)
        team = db.get_state(city, "team_alerts", []) or []
        team.append({"ts": db.ts_str(db.utcnow()), "reason": reason})
        db.set_state(city, "team_alerts", team[-50:])
        action_all = trigger_retraining(city, reason)
    now = db.ts_str(db.utcnow())
    for e in events:
        db.insert_row("drift_log", {
            "ts": now, "run_id": state.get("run_id"), "city": city, "metric": e["metric"],
            "drift_type": e["drift_type"], "score": round(float(e["score"]), 5),
            "threshold": e["threshold"], "drifted": int(e["drifted"]),
            "action_taken": (action_all if e["drifted"] else "none") + (f" | {e['detail']}" if e.get("detail") else "")})
    return {"drift": {"checked": len(events), "drifted": [f"{e['metric']}/{e['drift_type']}" for e in drifted],
                      "action": action_all, "events": events},
            "retrain_requested": bool(drifted)}

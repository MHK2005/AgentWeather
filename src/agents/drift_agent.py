import uuid
import pandas as pd
import requests
from scipy.stats import ks_2samp
from src.config import SETTINGS, TARGET_METRICS
from src.utils.hopsworks_io import get_best_model_record, read_fg, upsert_fg
from src.utils.time_utils import utc_now_hour


def trigger_github_retrain() -> bool:
    if not (SETTINGS.github_token and SETTINGS.github_repo):
        return False
    url = f"https://api.github.com/repos/{SETTINGS.github_repo}/actions/workflows/train_on_drift.yml/dispatches"
    r = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {SETTINGS.github_token}",
            "Accept": "application/vnd.github+json",
        },
        json={"ref": "main"},
        timeout=15,
    )
    return r.status_code in (201, 204)


def drift_node(state: dict) -> dict:
    ts = utc_now_hour()
    df = read_fg("weather_features")
    events = []
    retrain = False

    if len(df) >= 200:
        df = df.sort_values("timestamp_utc")
        ref = df.iloc[:-48]
        live = df.iloc[-48:]

        # 1) Data drift (KS statistic)
        for metric in TARGET_METRICS:
            stat, _ = ks_2samp(ref[metric].dropna(), live[metric].dropna())
            if stat >= SETTINGS.data_drift_ks_threshold:
                events.append({
                    "event_id": str(uuid.uuid4()),
                    "timestamp_utc": ts,
                    "metric": metric,
                    "drift_type": "data_drift",
                    "score": float(round(stat, 4)),
                    "threshold": SETTINGS.data_drift_ks_threshold,
                    "action_taken": "trigger_retrain",
                })
                retrain = True

    # 2) Model drift (recent MAE vs validation MAE)
    ledger = read_fg("forecast_ledger")
    if not ledger.empty and not df.empty:
        merged = ledger.merge(df[["timestamp_utc"] + TARGET_METRICS], on="timestamp_utc", how="inner")
        for metric in TARGET_METRICS:
            sub = merged[merged["metric"] == metric].tail(24)
            _, m_metrics = get_best_model_record(metric)
            if len(sub) >= 6 and m_metrics and m_metrics.get("val_mae", 0) > 0:
                recent_mae = float((sub["forecast_24h"] - sub[metric]).abs().mean())
                ratio = recent_mae / float(m_metrics["val_mae"])
                if ratio >= SETTINGS.model_drift_mae_ratio:
                    events.append({
                        "event_id": str(uuid.uuid4()),
                        "timestamp_utc": ts,
                        "metric": metric,
                        "drift_type": "model_drift",
                        "score": float(round(ratio, 3)),
                        "threshold": SETTINGS.model_drift_mae_ratio,
                        "action_taken": "trigger_retrain",
                    })
                    retrain = True

    if events:
        upsert_fg("drift_log", pd.DataFrame(events), primary_key=["event_id"], event_time="timestamp_utc")
        if retrain:
            trigger_github_retrain()

    return {**state, "drift_events": events, "retrain_triggered": retrain}
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import config
from agents import alert_agent, drift_agent, forecast_agent, llm, rules
from agents.graph import run_agents
from database import db
from features.feature_store import FeatureStore

LOW_THRESHOLDS = {  # make hazards certain to trigger so the alert path is exercised
    "temperature_high": [{"level": "watch", "min": -100, "text": "Heat"}, {"level": "warning", "min": 1000, "text": "x"}],
    "aqi": [{"level": "watch", "min": 0, "text": "Unhealthy for sensitive groups"}],
}


# ------------------------------------------------------------------------------ pure rule logic
def test_rules_levels_peaks_and_direction():
    t = pd.DataFrame({"target_time": pd.date_range("2026-01-01", periods=4, freq="h").astype(str),
                      "aqi": [40, 90, 160, 120], "temperature": [-8, 1, 3, 0],
                      "precipitation": [0, 0, 9, 1], "rain_probability": [0.1, 0.8, 0.9, 0.2],
                      "humidity": [50, 50, 50, 50], "uv_index": [0, 3, 9, 2], "wind_speed": [2, 3, 4, 19]})
    h = {(x["metric"], x["rule"]): x for x in rules.evaluate_rules(t, config.DEFAULT_THRESHOLDS)}
    assert h[("aqi", "aqi")]["level"] == "warning" and h[("aqi", "aqi")]["value"] == 160
    assert h[("temperature", "temperature_low")]["level"] == "warning"      # min -8 <= -5
    assert ("temperature", "temperature_high") not in h
    assert h[("precipitation", "precipitation")]["level"] == "warning"
    assert h[("uv_index", "uv_index")]["level"] == "warning"
    assert h[("wind_speed", "wind_speed")]["level"] == "warning"
    assert ("humidity", "humidity_high") not in h and ("humidity", "humidity_low") not in h
    for x in h.values():                      # fallback wording exists for every rule, all 3 audiences
        f = rules.fallback_texts(x)
        assert f["public"] and f["sensitive"] and f["workers"]


def test_helpers():
    assert rules.aqi_category(35) == "Good" and rules.aqi_category(320) == "Hazardous"
    assert rules.compass(0) == "N" and rules.compass(185) == "S" and rules.compass(359) == "N"


# ------------------------------------------------------------------------------ the whole graph
def test_graph_runs_all_four_agents(trained_env):
    st = run_agents(trained_env["city"], trigger="hourly")
    assert st["node_status"] == {"forecast": "success", "alert": "success", "drift": "success", "report": "success"}
    assert st["errors"] == []
    tbl = pd.DataFrame(st["forecast_table"])
    assert len(tbl) == 24
    assert tbl["humidity"].between(0, 100).all() and tbl["rain_probability"].between(0, 1).all()
    assert tbl["aqi"].between(0, 500).all() and (tbl["precipitation"] >= 0).all()
    led = FeatureStore().read_ledger("TrainCity")
    assert set(led["metric"]) == {"aqi", "temperature", "precipitation", "rain_probability", "humidity",
                                  "uv_index", "wind_speed", "wind_direction"}
    assert len(led) == 24 * 8 and led["data_source"].eq("demo_synthetic").all()
    rep = db.read_sql("SELECT * FROM reports")
    assert len(rep) == 1 and "DEMO DATA" in rep["text"].iloc[0] and rep["text_source"].iloc[0] == "template"
    # no key configured -> the skipped LLM calls are visible in the call log, not hidden
    calls = db.read_sql("SELECT * FROM agent_call_log")
    assert {"skipped", "fallback"} <= set(calls["status"])
    runs = db.read_sql("SELECT kind, status FROM pipeline_runs WHERE kind LIKE 'agent:%'")
    assert set(runs["kind"]) == {"agent:forecast", "agent:alert", "agent:drift", "agent:report"}


def test_state_persists_and_report_not_repeated_hourly(trained_env):
    run_agents(trained_env["city"], trigger="hourly")
    saved = db.get_state("TrainCity", "graph_state")
    assert saved["last_forecast_issued"] and saved["last_report_at"] and saved["last_run_id"]
    st2 = run_agents(trained_env["city"], trigger="hourly")
    assert st2["node_status"].get("report") is None       # daily report already written, no new alerts
    assert len(db.read_sql("SELECT * FROM reports")) == 1
    assert len(FeatureStore().read_ledger("TrainCity")) == 24 * 8      # ledger is append-only, no duplicates
    st3 = run_agents(trained_env["city"], trigger="daily")
    assert st3["node_status"]["report"] == "success" and len(db.read_sql("SELECT * FROM reports")) == 2


def test_new_alert_triggers_report_and_dedup(trained_env, monkeypatch):
    monkeypatch.setattr(config, "load_thresholds", lambda: LOW_THRESHOLDS)
    run_agents(trained_env["city"], trigger="hourly")                      # first run: daily report + alerts
    n_alerts = len(db.read_sql("SELECT * FROM alerts"))
    assert n_alerts >= 2
    db.set_state("TrainCity", "graph_state", {**db.get_state("TrainCity", "graph_state"), "active_alerts": []})
    st = run_agents(trained_env["city"], trigger="hourly")                 # alerts "new" again -> report again
    assert st["new_alerts"] and st["node_status"]["report"] == "success"
    reps = db.read_sql("SELECT trigger FROM reports")
    assert "new_alert" in set(reps["trigger"])
    st = run_agents(trained_env["city"], trigger="hourly")                 # same alerts still active -> not new
    assert not st["new_alerts"]


# ------------------------------------------------------------------------------ LLM success + failure
def _fake_client(content=None, exc=None):
    def create(**kw):
        if exc:
            raise exc
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_llm_success_is_used_and_logged(trained_env, monkeypatch):
    monkeypatch.setattr(config, "load_thresholds", lambda: LOW_THRESHOLDS)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")

    def fake_reply(**kw):
        user = kw["messages"][1]["content"]
        if "Hazards:" in user:
            n = user.count('"id"')
            return json.dumps([{"id": i, "headline": f"LLM headline {i}", "public": "LLM public text.",
                                "sensitive": "LLM sensitive text.", "workers": "LLM worker text."} for i in range(n)])
        return "LLM Headline\n\nParagraph about the day."

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fake_reply(**kw)))]))))
    monkeypatch.setattr(llm, "_client", lambda: client)
    run_agents(trained_env["city"], trigger="hourly")
    al = db.read_sql("SELECT * FROM alerts")
    assert (al["text_source"] == "llm").all() and al["headline"].str.startswith("LLM headline").all()
    rep = db.read_sql("SELECT * FROM reports").iloc[-1]
    assert rep["text_source"] == "llm" and "Paragraph about the day." in rep["text"]
    calls = db.read_sql("SELECT * FROM agent_call_log WHERE status='success'")
    assert set(calls["agent"]) == {"alert_agent", "weather_report_agent"}
    assert (calls["latency_ms"] >= 0).all() and calls["prompt"].str.len().min() > 20 and calls["response"].str.len().min() > 5


def test_llm_failure_is_logged_and_falls_back(trained_env, monkeypatch):
    monkeypatch.setattr(config, "load_thresholds", lambda: LOW_THRESHOLDS)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_client", lambda: _fake_client(exc=ConnectionError("groq unreachable")))
    st = run_agents(trained_env["city"], trigger="hourly")
    assert st["node_status"]["alert"] == "success" and st["node_status"]["report"] == "success"
    failed = db.read_sql("SELECT * FROM agent_call_log WHERE status='failed'")
    assert len(failed) >= 2 and failed["error"].str.contains("groq unreachable").all()   # failure log
    assert (db.read_sql("SELECT * FROM alerts")["text_source"] == "template").all()
    assert db.read_sql("SELECT * FROM reports")["text_source"].iloc[-1] == "template"
    assert "fallback" in set(db.read_sql("SELECT status FROM agent_call_log")["status"])


def test_llm_garbage_json_falls_back(trained_env, monkeypatch):
    monkeypatch.setattr(config, "load_thresholds", lambda: LOW_THRESHOLDS)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_client", lambda: _fake_client(content="Sorry, I cannot do that."))
    run_agents(trained_env["city"], trigger="hourly")
    assert (db.read_sql("SELECT * FROM alerts")["text_source"] == "template").all()


def test_failing_agent_does_not_stop_graph(trained_env, monkeypatch):
    def boom(state, store=None):
        raise RuntimeError("model registry unavailable")
    monkeypatch.setattr(forecast_agent, "run", boom)
    st = run_agents(trained_env["city"], trigger="hourly")
    assert st["node_status"]["forecast"] == "failed" and st["node_status"]["drift"] == "success"
    assert any("model registry unavailable" in e for e in st["errors"])
    assert st.get("alerts", []) == []
    runs = db.read_sql("SELECT status FROM pipeline_runs WHERE kind='agent:forecast'")
    assert runs["status"].iloc[-1] == "failed"


def test_forecast_agent_needs_trained_models(tmp_env, city):
    from data.backfill import backfill
    backfill(city, days=20, mode="demo", end=pd.Timestamp("2026-03-01"))
    with pytest.raises(RuntimeError, match="No active model"):
        forecast_agent.run({"city": city, "run_id": "x"})


# ------------------------------------------------------------------------------ drift
def test_psi_math():
    rng = np.random.default_rng(0)
    ref = rng.normal(20, 3, 5000)
    edges = np.quantile(ref, np.linspace(0, 1, 11)).tolist()
    assert drift_agent.psi(edges, rng.normal(20, 3, 2000)) < 0.05
    assert drift_agent.psi(edges, rng.normal(26, 3, 2000)) > 0.2


def test_data_drift_detected_and_logged(trained_env, monkeypatch):
    store = FeatureStore()
    feats = store.read_features("TrainCity")
    shifted = feats.tail(24 * 7).copy()
    shifted["temperature"] += 15                                 # simulated sensor / climate shift
    store.write_features(shifted, "TrainCity", "demo_synthetic")
    monkeypatch.setenv("DRIFT_AUTO_TRAIN", "flag")
    monkeypatch.setattr(drift_agent, "_recently_trained", lambda c: False)
    out = drift_agent.run({"city": trained_env["city"], "run_id": "r1"})
    assert out["retrain_requested"] and "temperature/data_psi" in out["drift"]["drifted"]
    log_ = db.read_sql("SELECT * FROM drift_log WHERE metric='temperature' AND drift_type='data_psi'")
    row = log_.iloc[-1]
    assert row["drifted"] == 1 and row["score"] > row["threshold"] and "retrain requested" in row["action_taken"]
    assert db.get_state("TrainCity", "team_alerts")            # "alerts the team"


def test_model_drift_detected(trained_env, monkeypatch):
    store = FeatureStore()
    obs = store.read_observations("TrainCity").tail(24 * 5)
    val_rmse = ModelReg().active("temperature")["val_rmse"]
    rows = [{"run_id": "x", "city": "TrainCity", "issued_at": db.ts_str(ts - pd.Timedelta(hours=24)),
             "target_time": db.ts_str(ts), "metric": "temperature",
             "predicted_value": float(v + 6 * val_rmse), "model_name": "t", "data_source": "demo_synthetic",
             "generated_at": db.ts_str(ts), "backfilled": 0} for ts, v in zip(obs["ts"], obs["temperature"])]
    store.write_forecasts(rows)
    monkeypatch.setattr(db, "utcnow", lambda: obs["ts"].max().to_pydatetime())
    monkeypatch.setattr(drift_agent, "_recently_trained", lambda c: False)
    out = drift_agent.run({"city": trained_env["city"], "run_id": "r2"})
    assert "temperature/model_error" in out["drift"]["drifted"]
    ev_ = [e for e in out["drift"]["events"] if e["drift_type"] == "model_error" and e["metric"] == "temperature"][0]
    assert ev_["score"] == pytest.approx(6, rel=0.35) and ev_["threshold"] == 1.5


def ModelReg():
    from models.registry import ModelRegistry
    return ModelRegistry("TrainCity")


def test_no_model_drift_when_errors_normal(trained_env, monkeypatch):
    store = FeatureStore()
    obs = store.read_observations("TrainCity").tail(24 * 5)
    rows = [{"run_id": "x", "city": "TrainCity", "issued_at": db.ts_str(ts - pd.Timedelta(hours=24)),
             "target_time": db.ts_str(ts), "metric": "temperature", "predicted_value": float(v),
             "model_name": "t", "data_source": "demo_synthetic", "generated_at": db.ts_str(ts), "backfilled": 0}
            for ts, v in zip(obs["ts"], obs["temperature"])]
    store.write_forecasts(rows)                                   # perfect forecasts -> ratio 0
    monkeypatch.setattr(db, "utcnow", lambda: obs["ts"].max().to_pydatetime())
    out = drift_agent._model_drift("TrainCity", store)
    t = [e for e in out if e["metric"] == "temperature"][0]
    assert not t["drifted"] and t["score"] < 0.01


def test_retraining_actions(trained_env, monkeypatch):
    calls = {}
    monkeypatch.setattr(drift_agent, "_recently_trained", lambda c: False)
    # flag
    monkeypatch.setenv("DRIFT_AUTO_TRAIN", "flag")
    assert "flag only" in drift_agent.trigger_retraining("TrainCity", "r")
    # inline
    import models.training as tr
    monkeypatch.setattr(tr, "train_all", lambda city, trigger="": calls.setdefault("inline", (city, trigger)))
    monkeypatch.setenv("DRIFT_AUTO_TRAIN", "inline")
    assert "completed" in drift_agent.trigger_retraining("TrainCity", "r") and calls["inline"] == ("TrainCity", "drift")
    # dispatch (HTTP mocked: no network in the sandbox)
    import requests
    def fake_post(url, headers=None, json=None, timeout=None):
        calls["post"] = (url, json)
        return SimpleNamespace(raise_for_status=lambda: None)
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setenv("DRIFT_AUTO_TRAIN", "dispatch")
    monkeypatch.setenv("GITHUB_TOKEN", "t"); monkeypatch.setenv("GITHUB_REPOSITORY", "me/agentweather")
    assert "dispatched" in drift_agent.trigger_retraining("TrainCity", "r")
    assert calls["post"][0].endswith("/repos/me/agentweather/dispatches") and calls["post"][1]["event_type"] == "drift-detected"
    # cool-down
    monkeypatch.setattr(drift_agent, "_recently_trained", lambda c: True)
    assert "suppressed" in drift_agent.trigger_retraining("TrainCity", "r")

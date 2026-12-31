import pytest
from fastapi.testclient import TestClient

from agents.graph import run_agents


@pytest.fixture()
def client(trained_env):
    from backend import services
    from backend.main import app
    services.remember_city(trained_env["city"])      # what the ingestion action does in real use
    run_agents(trained_env["city"], trigger="daily", force_report=True)
    return TestClient(app)


def test_health_and_status(client):
    assert client.get("/health").json()["status"] == "ok"
    s = client.get("/status/TrainCity").json()
    assert s["is_demo"] is True and s["models_active"] >= 9 and s["feature_rows"] > 1000


def test_forecast_report_alerts_models_drift_logs(client):
    f = client.get("/forecast/TrainCity").json()
    assert len(f["forecast"]) == 24 and f["data_source"] == ["demo_synthetic"]
    assert {"aqi", "temperature", "rain_probability", "wind_direction"} <= set(f["forecast"][0])
    assert "text" in client.get("/report/TrainCity").json()
    assert "active" in client.get("/alerts/TrainCity").json()
    m = client.get("/models/TrainCity").json()
    assert len(m["comparison"]) > 50 and len(m["registry"]) == 8 * 3 + 1
    assert client.get("/shap/TrainCity/temperature").json()["importance"]
    assert client.get("/shap/TrainCity/nope").status_code == 404
    assert "events" in client.get("/drift/TrainCity").json()
    assert len(client.get("/logs/ledger/TrainCity").json()) > 100
    assert isinstance(client.get("/logs/agent-calls/TrainCity").json(), list)
    assert client.get("/logs/runs/TrainCity").json()
    assert client.get("/forecast/NoSuchCity").status_code == 404


def test_write_endpoints_need_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("AGENTWEATHER_API_KEY", "s3cret")
    assert client.post("/agents/run/TrainCity").status_code == 401
    r = client.post("/agents/run/TrainCity", headers={"X-API-Key": "s3cret"})
    assert r.status_code == 200 and r.json()["node_status"]["forecast"] == "success"
    assert client.post("/pipeline/ingest/Atlantis", headers={"X-API-Key": "s3cret"}).status_code == 404


def test_city_search_offline_fallback(client, monkeypatch):
    from data import ingestion

    def boom(*a, **k):
        raise ingestion.ApiError("no network")
    monkeypatch.setattr(ingestion, "_get_json", boom)
    res = client.get("/cities/search", params={"q": "kara"}).json()
    assert res and res[0]["name"] == "Karachi"

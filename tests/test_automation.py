"""CLI entry points used by GitHub Actions (demo data, no network)."""
import json

from automation import ingestion_pipeline, train_pipeline
from backend import services


def test_hourly_then_train_cli(tmp_env, tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "DATA_MODE", "demo")
    out = tmp_path / "r.json"
    # first run: backfill + bootstrap training + agents
    rc = ingestion_pipeline.main(["--city", "Karachi", "--backfill-days", "40", "--bootstrap-epochs", "1", "--output", str(out)])
    r = json.loads(out.read_text())
    assert rc == 0 and r["ingestion"] == "success" and r["backfill"] is True
    assert r["agents"]["forecast"] == "success"
    assert services.data_status("Karachi")["models_active"] == 8 + 1
    # second run: incremental only, fast, no training
    rc = ingestion_pipeline.main(["--city", "Karachi", "--hours", "24", "--output", str(out)])
    r2 = json.loads(out.read_text())
    assert rc == 0 and r2["backfill"] is False and "bootstrap_training_seconds" not in r2
    # training CLI: a retrain that cannot beat the active model must not replace it
    rc = train_pipeline.main(["--city", "Karachi", "--trigger", "daily", "--lstm-epochs", "1", "--output", str(out)])
    r3 = json.loads(out.read_text())
    assert rc == 0 and r3["training"] == "success"
    assert r3["promoted_count"] + r3["kept_active_count"] == 8


def test_unknown_city_without_coordinates_exits(tmp_env, monkeypatch):
    import config
    import pytest
    monkeypatch.setattr(config, "DATA_MODE", "demo")
    monkeypatch.setattr("backend.services.search_city", lambda q: [])
    with pytest.raises(SystemExit):
        ingestion_pipeline.main(["--city", "Nowhereville", "--no-agents"])

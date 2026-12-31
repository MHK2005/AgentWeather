import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AGENTWEATHER_NO_SLEEP", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    """Isolated storage dir + DB for every test (never touches the user's real storage)."""
    import config
    monkeypatch.setattr(config, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    for d in (config.MODEL_DIR, config.ARTIFACT_DIR, config.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DATA_MODE", "demo")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    return tmp_path


@pytest.fixture()
def city():
    return {"name": "TestCity", "country": "Testland", "latitude": 24.86, "longitude": 67.0}


TEMPLATE_CITY = {"name": "TrainCity", "country": "Testland", "latitude": 24.86, "longitude": 67.0}
DATA_END = "2026-03-01 00:00:00"


def _patch_config(monkeypatch, root: Path):
    import config
    monkeypatch.setattr(config, "STORAGE_DIR", root)
    monkeypatch.setattr(config, "DB_PATH", root / "t.db")
    monkeypatch.setattr(config, "MODEL_DIR", root / "models")
    monkeypatch.setattr(config, "ARTIFACT_DIR", root / "artifacts")
    monkeypatch.setattr(config, "LOG_DIR", root / "logs")
    for d in (config.MODEL_DIR, config.ARTIFACT_DIR, config.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DATA_MODE", "demo")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")


@pytest.fixture(scope="session")
def trained_template(tmp_path_factory):
    """ONE real training run (120 days of DEMO data, all three families) shared by many tests."""
    import pandas as pd
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("template")
    _patch_config(mp, root)
    from data.backfill import backfill
    from models.training import train_all
    backfill(TEMPLATE_CITY, days=120, mode="demo", end=pd.Timestamp(DATA_END))
    train_all(TEMPLATE_CITY["name"], lstm_epochs=3)
    mp.undo()
    return root


@pytest.fixture()
def trained_env(trained_template, tmp_path, monkeypatch):
    import json
    import shutil
    dest = tmp_path / "s"
    shutil.copytree(trained_template, dest)
    _patch_config(monkeypatch, dest)
    from models import predictor
    predictor.clear_cache()
    summary = json.loads((dest / "artifacts" / "traincity" / "training_summary.json").read_text())
    return {"city": dict(TEMPLATE_CITY), "dir": dest, "summary": summary}

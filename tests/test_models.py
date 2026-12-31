import json

import numpy as np
import pandas as pd
import pytest

import config
from models import evaluation as ev, predictor
from models.registry import ModelRegistry
from models.training import train_all


def test_time_split_embargo():
    tr, va, te = ev.time_split(1000)
    assert tr.max() + 24 < va.min() + 1 and va.max() + 24 < te.min() + 1
    assert len(set(tr) & set(va)) == 0 and len(set(va) & set(te)) == 0
    assert tr.max() < va.min() < va.max() < te.min()           # chronological, no shuffling


def test_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s = ev.score(y, y)
    assert s["rmse"] == 0 and s["mae"] == 0 and s["r2"] == 1
    assert ev.score(y, y + 1)["rmse"] == pytest.approx(1.0)
    assert ev.circular_mae_deg(0, 1, 0, 1) == 0
    assert ev.circular_mae_deg(np.sin(np.radians(350)), np.cos(np.radians(350)),
                               np.sin(np.radians(10)), np.cos(np.radians(10))) == pytest.approx(20, abs=1e-6)


def test_promotion_only_if_better(tmp_env):
    reg = ModelRegistry("C")
    base = {"target": "temperature", "family": "classical", "name": "xgboost", "path": "x", "data_source": "t"}
    a = reg.register({**base, "version": 1, "val_rmse": 2.0})
    ok, _ = reg.promote_if_better(a, 2.0, None)
    assert ok and reg.active("temperature")["id"] == a
    b = reg.register({**base, "version": 2, "val_rmse": 2.5})
    ok, why = reg.promote_if_better(b, 2.5, 2.0)             # worse than active -> must NOT replace
    assert not ok and reg.active("temperature")["id"] == a and "kept" in why
    c = reg.register({**base, "version": 3, "val_rmse": 1.5})
    ok, _ = reg.promote_if_better(c, 1.5, 2.0)               # better -> replaces
    assert ok and reg.active("temperature")["id"] == c
    assert reg.table()["is_active"].sum() == 1


def test_three_families_and_baseline_reported(trained_env):
    summary = trained_env["summary"]
    for t in config.REG_TARGETS:
        r = summary["results"][t]
        assert {"baseline", "statistical", "classical", "deep_learning"} <= set(r), t
        for fam in ("baseline", "statistical", "classical", "deep_learning"):
            assert {"rmse", "mae", "r2"} <= set(r[fam]["val"]) and {"rmse", "mae", "r2"} <= set(r[fam]["test"])
    assert summary["data_source"] == "demo_synthetic"
    assert summary["train_period"][1] < summary["test_period"][0]      # no temporal leakage


def test_registry_has_one_active_per_target_and_predicts(trained_env):
    reg = ModelRegistry("TrainCity")
    act = reg.table(active_only=True)
    assert set(config.REG_TARGETS) <= set(act["target"]) and config.CLS_TARGET in set(act["target"])
    assert act.groupby("target").size().max() == 1
    from features.feature_store import FeatureStore
    df = ev.prepare_frame(FeatureStore().read_features("TrainCity"))
    pos = np.array([len(df) - 1])
    for t in config.REG_TARGETS:
        assert np.isfinite(predictor.predict(reg.active(t), df, pos)).all(), t
    pr = predictor.predict_rain_probability(reg.active(config.CLS_TARGET), df, pos)
    assert 0 <= pr[0] <= 1


def test_second_run_keeps_one_active_and_logs_decision(trained_env):
    s2 = train_all("TrainCity", lstm_epochs=2, families=("classical",), trigger="test")
    for t, p in s2["promotions"].items():
        assert "reason" in p and ("promoted" in p["reason"] or "kept" in p["reason"])
    reg = ModelRegistry("TrainCity")
    assert reg.table(active_only=True).groupby("target").size().max() == 1


def test_shap_and_drift_reference_artifacts(trained_env):
    from explainability import shap_analysis
    s = shap_analysis.load("TrainCity", "temperature")
    assert s and len(s["importance"]) >= 5 and len(s["beeswarm"]["shap"]) > 10
    ref = json.loads((config.ARTIFACT_DIR / "traincity" / "drift_reference.json").read_text())
    assert "temperature" in ref and len(ref["temperature"]["edges"]) == 11

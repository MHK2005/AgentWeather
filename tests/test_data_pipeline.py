import numpy as np
import pandas as pd
import pytest

import config
from data import ingestion, preprocessing
from data.backfill import backfill, ingest
from data.demo_data import generate_demo_observations
from database import db
from features.feature_engineering import build_features, feature_columns
from features.feature_store import FeatureStore


def test_db_upsert_and_state(tmp_env):
    db.init_db()
    df = pd.DataFrame({"city": ["a", "a"], "ts": ["2026-01-01 00:00:00"] * 2, "data_source": ["x", "x"], "v": [1.0, 2.0]})
    df = df.drop_duplicates(["city", "ts"], keep="last")
    db.upsert_df("features", df, ["city", "ts"])
    db.upsert_df("features", df.assign(v=5.0, w=3.0), ["city", "ts"])  # update + new column
    out = db.read_sql("SELECT * FROM features")
    assert len(out) == 1 and out.loc[0, "v"] == 5.0 and out.loc[0, "w"] == 3.0
    db.set_state("a", "k", {"x": 1})
    assert db.get_state("a", "k") == {"x": 1}


def test_demo_data_is_labelled_and_deterministic(city):
    a = generate_demo_observations(city, "2025-01-01", "2025-01-10")
    b = generate_demo_observations(city, "2025-01-01", "2025-01-10")
    pd.testing.assert_frame_equal(a, b)
    assert a["wind_direction"].between(0, 360).all() and a["humidity"].between(0, 100).all()


def test_imputation_strategy():
    ts = pd.date_range("2026-01-01", periods=24 * 10, freq="h")
    df = pd.DataFrame({"ts": ts, **{c: 20.0 for c in config.OBS_COLUMNS}})
    df["temperature"] = 20 + np.sin(np.arange(len(df)) * 2 * np.pi / 24)
    df.loc[100:101, "temperature"] = np.nan        # short gap -> interpolation
    df.loc[150:160, "temperature"] = np.nan        # 11 h gap  -> same-hour profile
    df.loc[200:240, "humidity"] = np.nan           # >24 h gap -> stays NaN
    df.loc[50:51, "precipitation"] = np.nan        # short gap -> 0 mm
    df.loc[10, "temperature"] = 999                # impossible value -> treated as missing
    out = preprocessing.impute(df)
    assert out["temperature"].iloc[100:102].notna().all()
    assert out["temperature"].iloc[150:161].notna().all()
    assert out["humidity"].iloc[210:230].isna().all()
    assert (out["precipitation"].iloc[50:52] == 0).all()
    assert out["temperature"].iloc[10] < 100
    assert "temperature" in out["imputed_cols"].iloc[100]
    assert out["ts"].is_monotonic_increasing


def test_fuse_sources_priority():
    ts = pd.date_range("2026-01-01", periods=3, freq="h")
    a = pd.DataFrame({"ts": ts, "temperature": [1, np.nan, 3.0]})
    b = pd.DataFrame({"ts": ts, "temperature": [9, 9, 9.0], "aqi": [50, 60, 70.0]})
    out = preprocessing.fuse_sources([("a", a), ("b", b)])
    assert out["temperature"].tolist() == [1, 9, 3]       # first source wins, second fills the hole
    assert out["aqi"].tolist() == [50, 60, 70]


def test_features_no_leakage(city):
    obs = generate_demo_observations(city, "2025-01-01", "2025-02-15")
    full = preprocessing.impute(obs)
    f = build_features(full)
    cols = feature_columns(f)
    assert not any(c.startswith("target_") for c in cols)
    # targets are exactly the value 24 h later
    t = f["target_temperature"].iloc[:-24].values
    assert np.allclose(t, f["temperature"].iloc[24:].values)
    assert f["target_temperature"].iloc[-24:].isna().all()          # newest 24 h: forecasting only
    # causality check: changing the future must not change today's features
    obs2 = full.copy()
    obs2.loc[obs2.index[-48:], "temperature"] += 50
    f2 = build_features(obs2)
    k = len(f) - 49
    pd.testing.assert_series_equal(f.loc[k, cols].astype(float), f2.loc[k, cols].astype(float), check_names=False)


def test_backfill_and_incremental_ingest(tmp_env, city):
    end = pd.Timestamp("2026-03-01 00:00:00")
    r = backfill(city, days=30, mode="demo", end=end)
    assert r["status"] == "success"
    store = FeatureStore()
    feats = store.read_features(city["name"])
    assert len(feats) >= 30 * 24 - 5 and set(feats["data_source"]) == {"demo_synthetic"}
    labeled = store.read_features(city["name"], labeled_only=True)
    assert len(labeled) == len(feats) - 24 or len(labeled) >= len(feats) - 30
    n_before = len(feats)
    ingest(city, hours_back=48, mode="demo", end=end + pd.Timedelta(hours=6))
    feats2 = store.read_features(city["name"])
    assert len(feats2) == n_before + 6                 # idempotent upsert, only new hours appended
    assert feats2["target_aqi"].notna().sum() > labeled["target_aqi"].notna().sum()


def test_refuses_to_mix_demo_and_live(tmp_env, city):
    ingest(city, hours_back=72, mode="demo", end=pd.Timestamp("2026-03-01"))
    with pytest.raises(ValueError):
        ingest(city, hours_back=72, mode="live", end=pd.Timestamp("2026-03-01"))


# ---- live API client, verified against mocked Open-Meteo responses ----------------------------
class _Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ingestion.requests.HTTPError(str(self.status_code))


def _hourly(times, mapping):
    return {"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
                       **{k: [float(i % 20) for i in range(len(times))] for k in mapping}}}


def test_live_client_parses_open_meteo_schema(tmp_env, city, monkeypatch):
    now = pd.Timestamp(db.utcnow()).floor("h")

    def fake_get(url, params=None, timeout=None):
        a = params.get("start_date")
        if "air-quality" in url:
            rng = pd.date_range(a, params["end_date"] + " 23:00", freq="h")
            return _Resp(_hourly(rng, ingestion.AQ_VARS))
        if "archive" in url:
            rng = pd.date_range(a, params["end_date"] + " 23:00", freq="h")
            return _Resp(_hourly(rng, ingestion.WEATHER_VARS))
        rng = pd.date_range(now - pd.Timedelta(days=params["past_days"]), now + pd.Timedelta(hours=23), freq="h")
        return _Resp(_hourly(rng, ingestion.WEATHER_VARS))

    monkeypatch.setattr(ingestion.requests, "get", fake_get)
    start = now - pd.Timedelta(days=20)
    df, src = ingestion.fetch_observations(city, start, now, mode="live")
    assert src == "open-meteo"
    assert df["ts"].max() <= now                       # future forecast hours are never stored as observations
    assert {"temperature", "aqi", "uv_index", "wind_direction"} <= set(df.columns)
    assert df["ts"].is_unique


def test_live_failure_is_logged_not_faked(tmp_env, city, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("blocked")

    monkeypatch.setattr(ingestion.requests, "get", boom)
    with pytest.raises(ingestion.ApiError):
        ingest(city, hours_back=48, mode="live")
    fails = db.read_sql("SELECT * FROM api_failure_log")
    assert len(fails) >= 1 and "blocked" in fails["error"].iloc[0]
    assert db.read_sql("SELECT * FROM features").empty            # nothing fabricated
    runs = db.read_sql("SELECT status FROM pipeline_runs")
    assert runs["status"].iloc[-1] == "failed"

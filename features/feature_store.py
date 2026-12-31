"""Feature Store.

* Default backend: SQLite (local development fallback, also used in demo mode).
* Optional backend: Hopsworks (free tier). If HOPSWORKS_API_KEY + the `hopsworks` package are
  available, features and the Forecast Ledger are *mirrored* to Hopsworks feature groups.
  The mirror is best-effort and never crashes the pipeline.

NOTE: the Hopsworks mirror could not be exercised in the development sandbox (no network).
It follows the public Hopsworks feature-group API but is UNTESTED against a live project.
"""
from __future__ import annotations

import logging

import pandas as pd

import config
from database import db

log = logging.getLogger(__name__)


class FeatureStore:
    def __init__(self, path=None):
        self.path = path
        db.init_db(path)
        self._hw = None
        self._hw_tried = False

    # ------------------------------------------------------------------ raw observations
    def write_observations(self, df: pd.DataFrame, city: str, data_source: str) -> int:
        d = df.copy()
        d["city"] = city
        d["data_source"] = data_source
        d["ts"] = pd.to_datetime(d["ts"]).dt.strftime(db.TS_FMT)
        keep = ["city", "ts", "data_source"] + [c for c in config.OBS_COLUMNS if c in d.columns]
        if "imputed_cols" in d.columns:
            keep.append("imputed_cols")
        return db.upsert_df("observations", d[keep], ["city", "ts"], self.path)

    def read_observations(self, city: str, start=None, end=None) -> pd.DataFrame:
        sql, p = "SELECT * FROM observations WHERE city=?", [city]
        if start is not None:
            sql += " AND ts>=?"; p.append(db.ts_str(start))
        if end is not None:
            sql += " AND ts<=?"; p.append(db.ts_str(end))
        df = db.read_sql(sql + " ORDER BY ts", p, self.path)
        df["ts"] = pd.to_datetime(df["ts"])
        return df

    # ------------------------------------------------------------------ features
    def write_features(self, df: pd.DataFrame, city: str, data_source: str) -> int:
        d = df.copy()
        d["city"] = city
        d["data_source"] = data_source
        d["ts"] = pd.to_datetime(d["ts"]).dt.strftime(db.TS_FMT)
        n = db.upsert_df("features", d, ["city", "ts"], self.path)
        self._mirror_hopsworks("features", d, ["city", "ts"])
        return n

    def read_features(self, city: str, labeled_only: bool = False) -> pd.DataFrame:
        df = db.read_sql("SELECT * FROM features WHERE city=? ORDER BY ts", [city], self.path)
        if df.empty:
            return df
        df["ts"] = pd.to_datetime(df["ts"])
        if labeled_only:
            df = df.dropna(subset=[f"target_{t}" for t in config.REG_TARGETS])
        return df.reset_index(drop=True)

    def latest_features(self, city: str, n: int = 24) -> pd.DataFrame:
        df = db.read_sql("SELECT * FROM features WHERE city=? ORDER BY ts DESC LIMIT ?", [city, n], self.path)
        if df.empty:
            return df
        df["ts"] = pd.to_datetime(df["ts"])
        return df.sort_values("ts").reset_index(drop=True)

    def data_sources(self, city: str) -> list[str]:
        df = db.read_sql("SELECT DISTINCT data_source FROM features WHERE city=?", [city], self.path)
        return df["data_source"].tolist()

    # ------------------------------------------------------------------ forecast ledger
    def write_forecasts(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        df = pd.DataFrame(rows)
        # The ledger is append-only: a forecast that was already issued is never overwritten
        # (otherwise a retrained model would silently rewrite history).
        keys = ["city", "issued_at", "target_time", "metric"]
        old = db.read_sql("SELECT city, issued_at, target_time, metric FROM forecast_ledger WHERE city=? AND issued_at>=?",
                          [df["city"].iloc[0], df["issued_at"].min()], self.path)
        if not old.empty:
            marker = old.assign(_old=1)
            df = df.merge(marker, on=keys, how="left")
            df = df[df["_old"].isna()].drop(columns="_old")
        if df.empty:
            return 0
        n = db.upsert_df("forecast_ledger", df, keys, self.path)
        self._mirror_hopsworks("forecast_ledger", df, ["city", "issued_at", "target_time", "metric"])
        return n

    def read_ledger(self, city: str, limit: int | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM forecast_ledger WHERE city=? ORDER BY issued_at DESC, target_time"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return db.read_sql(sql, [city], self.path)

    # ------------------------------------------------------------------ Hopsworks mirror
    def _hopsworks(self):
        if self._hw_tried:
            return self._hw
        self._hw_tried = True
        if not config.HOPSWORKS_API_KEY:
            return None
        try:
            import hopsworks  # optional dependency

            project = hopsworks.login(api_key_value=config.HOPSWORKS_API_KEY,
                                      project=config.HOPSWORKS_PROJECT or None)
            self._hw = project.get_feature_store()
            log.info("Connected to Hopsworks feature store")
        except Exception as exc:
            log.warning("Hopsworks unavailable (%s); using SQLite only", exc)
            self._hw = None
        return self._hw

    def _mirror_hopsworks(self, name: str, df: pd.DataFrame, keys: list[str]) -> None:
        fs = self._hopsworks()
        if fs is None:
            return
        try:
            d = df.copy()
            d["ts_event"] = pd.to_datetime(d.get("ts", d.get("issued_at")))
            fg = fs.get_or_create_feature_group(
                name=f"agentweather_{name}", version=1, primary_key=keys, event_time="ts_event",
                description=f"AgentWeather {name}")
            fg.insert(d, write_options={"wait_for_job": False})
        except Exception as exc:
            log.warning("Hopsworks mirror of %s failed: %s", name, exc)

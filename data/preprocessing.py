"""Fusion, time alignment and imputation of raw observations.

DOCUMENTED IMPUTATION STRATEGY (applied in this order, per column)
  1. Physical sanity limits: values outside the plausible range become NaN (sensor/API glitches).
  2. Regular hourly grid: missing hours are inserted as NaN.
  3. Gap <= 3 h   : time-based linear interpolation (continuous variables) /
                    0 mm for precipitation (short dry gap, flagged) /
                    circular interpolation for wind direction (via sin/cos).
  4. Gap 4..24 h  : fill with the mean of the same hour-of-day over the previous 7 days
                    (diurnal-profile fill; keeps the daily cycle instead of a flat line).
  5. Gap > 24 h   : left as NaN. Training drops those rows; nothing is invented for long outages.
Every imputed cell is recorded in `imputed_cols` (comma separated) so it stays auditable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

LIMITS = {
    "temperature": (-60, 60), "humidity": (0, 100), "precipitation": (0, 300),
    "wind_speed": (0, 80), "wind_direction": (0, 360), "uv_index": (0, 16),
    "aqi": (0, 500), "pm2_5": (0, 1500), "pm10": (0, 3000), "ozone": (0, 1000),
    "no2": (0, 1000), "so2": (0, 2000), "co": (0, 50000),
}
SHORT_GAP, MAX_GAP = 3, 24


def fuse_sources(sources: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Fuse several frames (listed in priority order) into one record per timestamp.

    Strategy = *source priority*: for a column present in several sources the first source wins,
    later sources only fill its holes. Disjoint columns (weather vs air quality) are simply joined.
    """
    out = None
    for _, df in sources:
        if df is None or df.empty:
            continue
        d = df.drop_duplicates("ts").set_index("ts").sort_index()
        out = d if out is None else out.combine_first(d)
    if out is None:
        return pd.DataFrame(columns=["ts"] + config.OBS_COLUMNS)
    out = out.reset_index().sort_values("ts")
    for c in config.OBS_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    return out[["ts"] + config.OBS_COLUMNS].reset_index(drop=True)


def clip_to_limits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c, (lo, hi) in LIMITS.items():
        if c in df.columns:
            df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    return df


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """For each NaN cell: length of the NaN run it belongs to (0 for non-NaN)."""
    grp = (~isna).cumsum()
    runs = isna.groupby(grp).transform("sum")
    return runs.where(isna, 0)


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Return an hourly-aligned, imputed frame with an `imputed_cols` audit column."""
    df = clip_to_limits(df)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    if df.empty:
        df = df.reindex(columns=config.OBS_COLUMNS)
        df["imputed_cols"] = ""
        return df.reset_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="ts")
    df = df.reindex(full)
    for c in config.OBS_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan

    # circular variable: work on components
    rad = np.radians(df["wind_direction"])
    comp = {"_wsin": np.sin(rad), "_wcos": np.cos(rad)}
    for k, v in comp.items():
        df[k] = v

    audit = pd.DataFrame("", index=df.index, columns=["imputed_cols"])
    cols = [c for c in config.OBS_COLUMNS if c != "wind_direction"] + ["_wsin", "_wcos"]
    for c in cols:
        s = df[c]
        na = s.isna()
        if not na.any():
            continue
        gap = _gap_lengths(na)
        filled = s.copy()
        # step 3: short gaps
        if c == "precipitation":
            short = na & (gap <= SHORT_GAP)
            filled[short] = 0.0
        else:
            interp = s.interpolate(method="time", limit=SHORT_GAP, limit_area="inside")
            short = na & (gap <= SHORT_GAP) & interp.notna()
            filled[short] = interp[short]
        # step 4: medium gaps -> same hour mean of previous 7 days
        medium = na & (gap > SHORT_GAP) & (gap <= MAX_GAP)
        if medium.any():
            hour = df.index.hour
            for ts in df.index[medium]:
                past = filled.loc[ts - pd.Timedelta(days=7): ts - pd.Timedelta(hours=1)]
                past = past[past.index.hour == ts.hour].dropna()
                if len(past):
                    filled[ts] = past.mean()
                    short[ts] = True
        df[c] = filled
        changed = (na & filled.notna())
        name = "wind_direction" if c in ("_wsin", "_wcos") else c
        audit.loc[changed, "imputed_cols"] = audit.loc[changed, "imputed_cols"].apply(
            lambda x, n=name: n if not x else (x if n in x.split(",") else x + "," + n))
    df["wind_direction"] = np.degrees(np.arctan2(df["_wsin"], df["_wcos"])) % 360
    df.loc[df["_wsin"].isna() | df["_wcos"].isna(), "wind_direction"] = np.nan
    df = df.drop(columns=["_wsin", "_wcos"])
    df["imputed_cols"] = audit["imputed_cols"]
    return df.reset_index()[["ts"] + config.OBS_COLUMNS + ["imputed_cols"]]

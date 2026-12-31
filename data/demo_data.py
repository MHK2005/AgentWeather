"""DEMO DATA GENERATOR  -  SYNTHETIC, NOT REAL OBSERVATIONS.

Used only when AGENTWEATHER_MODE=demo (or in tests). It creates a plausible-looking hourly series
(daily + seasonal cycles, autocorrelated noise, wet/dry spells, wind-driven pollution) so that the whole
pipeline (features -> models -> agents -> dashboard) can be exercised without network access.

Rules enforced everywhere else in the app:
  * every row is stored with data_source = "demo_synthetic"
  * the dashboard shows a permanent DEMO banner while demo data is active
  * metrics computed on this data say NOTHING about real-world forecasting skill.

The series is a deterministic function of (city, hour) so repeated ingestion runs stay consistent.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

ANCHOR = pd.Timestamp("2024-01-01 00:00:00")


def _ar1(rng, n, phi, sigma):
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def generate_demo_observations(city: dict, start, end) -> pd.DataFrame:
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).floor("h")
    seed = zlib.crc32(city["name"].encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    first = min(ANCHOR, start)
    idx = pd.date_range(first, end, freq="h")
    n = len(idx)
    hour = idx.hour.values
    doy = idx.dayofyear.values
    lat = float(city.get("latitude", 25.0))
    north = 1 if lat >= 0 else -1

    # temperature: annual + diurnal cycle + AR(1) weather noise
    mean_t = 27 - 0.35 * abs(lat)
    amp_year = 3 + 0.25 * abs(lat)
    seasonal = north * -np.cos(2 * np.pi * (doy - 15) / 365.25)
    diurnal = -np.cos(2 * np.pi * (hour - 3.5) / 24)
    temp = mean_t + amp_year * seasonal + 4.5 * diurnal + _ar1(rng, n, 0.97, 0.45)

    # precipitation: two-state Markov chain (wet spells) * gamma intensity, wetter in "summer"
    wet_season = 0.5 + 0.5 * north * -np.cos(2 * np.pi * (doy - 200) / 365.25) * -1
    p_start = 0.012 + 0.05 * wet_season
    wet = np.zeros(n, bool)
    for i in range(1, n):
        wet[i] = rng.random() < (0.88 if wet[i - 1] else p_start[i])
    precip = np.where(wet, rng.gamma(1.2, 1.1, n), 0.0)

    # humidity anti-correlated with temperature, up when raining
    hum = 62 - 1.6 * (temp - mean_t) + 18 * wet + _ar1(rng, n, 0.95, 2.0)
    hum = np.clip(hum, 8, 100)

    # wind speed: sea-breeze style afternoon max + AR noise; direction random walk (radians)
    wspd = np.clip(3.2 + 1.4 * np.sin(2 * np.pi * (hour - 9) / 24) + _ar1(rng, n, 0.93, 0.5)
                   + 1.2 * wet + rng.normal(0, 0.25, n), 0.1, None)
    wdir = (np.cumsum(rng.normal(0, 0.08, n)) + (np.pi if north > 0 else 0)) % (2 * np.pi)
    wdir_deg = np.degrees(wdir)

    # UV: clear-sky solar elevation proxy * cloud factor
    decl = 23.44 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    elev = np.sin(np.radians(lat)) * np.sin(np.radians(decl)) + \
        np.cos(np.radians(lat)) * np.cos(np.radians(decl)) * np.cos(np.radians((hour - 12) * 15))
    cloud = np.clip(1 - 0.55 * wet - 0.25 * (hum > 85) + rng.normal(0, 0.05, n), 0.15, 1)
    uv = np.clip(12.5 * np.clip(elev, 0, None) ** 1.3 * cloud, 0, 16)

    # AQI: base + rush hours + cold-season inversions - wind and rain washout
    rush = 18 * np.exp(-((hour - 8) / 2.2) ** 2) + 22 * np.exp(-((hour - 20) / 2.5) ** 2)
    inversion = 35 * (0.5 + 0.5 * north * np.cos(2 * np.pi * (doy - 15) / 365.25))
    aqi = np.clip(70 + rush + inversion - 7 * wspd - 25 * wet + _ar1(rng, n, 0.985, 4.0), 8, 480)
    pm25 = aqi * 0.42 + rng.normal(0, 2, n)

    df = pd.DataFrame({
        "ts": idx,
        "temperature": temp.round(2), "humidity": hum.round(1), "precipitation": precip.round(2),
        "wind_speed": wspd.round(2), "wind_direction": wdir_deg.round(0), "uv_index": uv.round(2),
        "aqi": aqi.round(0), "pm2_5": np.clip(pm25, 1, None).round(1),
        "pm10": np.clip(pm25 * 1.7, 1, None).round(1), "ozone": np.clip(40 + 25 * np.clip(elev, 0, None) + rng.normal(0, 6, n), 1, None).round(1),
        "no2": np.clip(18 + rush * 0.6 + rng.normal(0, 3, n), 1, None).round(1),
        "so2": np.clip(6 + rng.normal(0, 1.5, n), 0.5, None).round(1),
        "co": np.clip(260 + rush * 4 + rng.normal(0, 25, n), 50, None).round(0),
    })
    return df[(df["ts"] >= start) & (df["ts"] <= end)].reset_index(drop=True)

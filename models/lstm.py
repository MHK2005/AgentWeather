"""Deep-learning family: one multi-output LSTM for all regression targets.

Input  : the last SEQ_LEN hours (strictly up to and including the forecast origin t) of a compact
         set of channels (6 weather/AQI variables, wind direction components, PM2.5, time encodings).
Output : the 8 regression targets at t+24h, standardised with TRAIN statistics only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd

import config

SEQ_LEN = 48
CHANNELS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
            "wind_dir_sin", "wind_dir_cos", "pm2_5", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
TARGETS = config.REG_TARGETS


def _channel_matrix(df: pd.DataFrame, med: np.ndarray | None = None):
    X = df[CHANNELS].astype(float).copy()
    X = X.ffill()                      # past-only fill (no look-ahead)
    X = np.array(X.values, dtype=float, copy=True)
    if med is None:
        med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    return X, med


def make_sequences(X: np.ndarray, positions: np.ndarray) -> np.ndarray:
    seqs = np.zeros((len(positions), SEQ_LEN, X.shape[1]), dtype=np.float32)
    for k, p in enumerate(positions):
        lo = p - SEQ_LEN + 1
        if lo < 0:
            pad = np.repeat(X[:1], -lo, axis=0)
            seqs[k] = np.vstack([pad, X[: p + 1]])
        else:
            seqs[k] = X[lo: p + 1]
    return seqs


def _build(n_ch: int, n_out: int):
    import tensorflow as tf
    from tensorflow import keras
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    m = keras.Sequential([
        keras.layers.Input((SEQ_LEN, n_ch)),
        keras.layers.LSTM(64),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(48, activation="relu"),
        keras.layers.Dense(n_out),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def fit(df: pd.DataFrame, tr: np.ndarray, va: np.ndarray, epochs: int = 40, seed: int = 42) -> dict:
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(seed)
    X_all, med = _channel_matrix(df)
    mu, sd = np.nanmean(X_all[tr], axis=0), np.nanstd(X_all[tr], axis=0) + 1e-6   # TRAIN stats only

    def targets(idx):
        return df[[f"target_{t}" for t in TARGETS]].iloc[idx].values.astype(float)

    Y_tr_raw = targets(tr)
    ok_tr = ~np.isnan(Y_tr_raw).any(axis=1)
    ok_va = ~np.isnan(targets(va)).any(axis=1)
    y_mu, y_sd = np.nanmean(Y_tr_raw[ok_tr], axis=0), np.nanstd(Y_tr_raw[ok_tr], axis=0) + 1e-6
    Xn = (X_all - mu) / sd
    Xtr = make_sequences(Xn, tr[ok_tr]); Ytr = (Y_tr_raw[ok_tr] - y_mu) / y_sd
    Xva = make_sequences(Xn, va[ok_va]); Yva = (targets(va)[ok_va] - y_mu) / y_sd
    model = _build(Xtr.shape[2], len(TARGETS))
    cb = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss")]
    hist = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=epochs, batch_size=128, verbose=0, callbacks=cb)
    spec = {"med": med.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "y_mu": y_mu.tolist(),
            "y_sd": y_sd.tolist(), "targets": TARGETS, "seq_len": SEQ_LEN, "channels": CHANNELS,
            "epochs_run": len(hist.history["loss"]), "best_val_loss": float(min(hist.history["val_loss"]))}
    return {"model": model, "spec": spec}


def save(bundle: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    bundle["model"].save(folder / "lstm.keras")
    (folder / "spec.json").write_text(json.dumps(bundle["spec"]))
    return folder


def load(folder: Path) -> dict:
    from tensorflow import keras
    return {"model": keras.models.load_model(folder / "lstm.keras", compile=False),
            "spec": json.loads((folder / "spec.json").read_text())}


def predict(bundle: dict, df: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
    """Return DataFrame (rows = positions, columns = targets) of de-standardised predictions."""
    s = bundle["spec"]
    X, _ = _channel_matrix(df, np.array(s["med"]))
    Xn = (X - np.array(s["mu"])) / np.array(s["sd"])
    seqs = make_sequences(Xn, np.asarray(positions))
    out = bundle["model"].predict(seqs, verbose=0, batch_size=256) * np.array(s["y_sd"]) + np.array(s["y_mu"])
    return pd.DataFrame(out, columns=s["targets"])

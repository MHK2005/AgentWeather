"""End-to-end training: three model families vs a naive baseline, registry promotion, SHAP, drift reference.

Per run (for one city):
  1. Load labelled features from the feature store, put them on a strict hourly grid.
  2. Chronological split 70/15/15 with a 24 h embargo; evaluation rows are identical for all models.
  3. Fit  - statistical : SARIMAX (24 h season), parameters frozen after fitting on the train period
          - classical   : Ridge vs XGBoost (best on validation is the family's candidate)
          - deep        : one multi-output LSTM
  4. Score everything (RMSE / MAE / R2) on validation and test and compare with the persistence baseline.
  5. Register every candidate; for each target the best family on validation is promoted to ACTIVE only
     if it beats the current active model re-scored on the same validation rows.
  6. Store SHAP artifacts and the training-time feature reference used by the Drift Agent.
"""
from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

import config
from data.backfill import log_run, new_run_id
from database import db
from explainability import shap_analysis
from features.feature_engineering import feature_columns
from features.feature_store import FeatureStore
from models import classical_ml, evaluation as ev, lstm, predictor, statistical
from models.registry import ModelRegistry, slug

log = logging.getLogger(__name__)

MONITORED = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
             "wind_dir_sin", "wind_dir_cos", "pm2_5"]
METRIC_OF = {"aqi": "aqi", "temperature": "temperature", "precipitation": "precipitation",
             "humidity": "humidity", "uv_index": "uv_index", "wind_speed": "wind",
             "wind_dir_sin": "wind", "wind_dir_cos": "wind", "pm2_5": "aqi"}


def _save_drift_reference(city: str, df: pd.DataFrame, tr: np.ndarray) -> None:
    ref = {}
    for c in MONITORED:
        s = df[c].iloc[tr].dropna()
        if len(s) < 50:
            continue
        sample = s.sample(min(1500, len(s)), random_state=0).round(4).tolist()
        ref[c] = {"metric": METRIC_OF[c], "edges": np.quantile(s, np.linspace(0, 1, 11)).round(5).tolist(),
                  "mean": float(s.mean()), "std": float(s.std()), "sample": sample}
    d = config.ARTIFACT_DIR / slug(city)
    d.mkdir(parents=True, exist_ok=True)
    (d / "drift_reference.json").write_text(json.dumps(ref))


def train_all(city: str, store: FeatureStore | None = None, trigger: str = "manual",
              families=("statistical", "classical", "deep_learning"), lstm_epochs: int = 40,
              min_rows: int = 24 * 21, run_id: str | None = None) -> dict:
    t0 = time.time()
    started, run_id = db.utcnow(), run_id or new_run_id()
    store = store or FeatureStore()
    reg = ModelRegistry(city)
    try:
        raw = store.read_features(city, labeled_only=False)
        if raw.empty:
            raise RuntimeError(f"No features stored for {city}. Run the backfill first.")
        sources = sorted(raw["data_source"].unique())
        data_source = sources[0] if len(sources) == 1 else "mixed"
        df = ev.prepare_frame(raw)
        feats = feature_columns(df)
        labeled = df[[f"target_{t}" for t in config.REG_TARGETS]].notna().all(axis=1).sum()
        if labeled < min_rows:
            raise RuntimeError(f"Only {labeled} labelled rows (< {min_rows}); backfill more history.")
        tr, va, te = ev.time_split(len(df))
        log.info("Training %s on %d rows (train %d / val %d / test %d)", city, len(df), len(tr), len(va), len(te))

        results: dict = {t: {} for t in config.REG_TARGETS}
        candidates: dict = {t: [] for t in config.REG_TARGETS}
        eval_idx = {t: (ev.eval_mask(df, va, t), ev.eval_mask(df, te, t)) for t in config.REG_TARGETS}

        # ------------------------------------------------------------------ baseline
        for t in config.REG_TARGETS:
            iv, it = eval_idx[t]
            results[t]["baseline"] = {
                "val": ev.score(df[f"target_{t}"].iloc[iv], ev.baseline_predictions(df, iv, t)),
                "test": ev.score(df[f"target_{t}"].iloc[it], ev.baseline_predictions(df, it, t))}

        # ------------------------------------------------------------------ statistical
        if "statistical" in families:
            for t in config.REG_TARGETS:
                spec = statistical.fit(df[t].iloc[tr], t)
                iv, it = eval_idx[t]
                sv = ev.score(df[f"target_{t}"].iloc[iv], statistical.predict(spec, df[t], iv))
                st = ev.score(df[f"target_{t}"].iloc[it], statistical.predict(spec, df[t], it))
                results[t]["statistical"] = {"name": "sarimax", "val": sv, "test": st}
                candidates[t].append(("statistical", "sarimax", spec, sv, st, None))
            log.info("statistical done (%.0fs)", time.time() - t0)

        # ------------------------------------------------------------------ classical
        if "classical" in families:
            for t in config.REG_TARGETS:
                y = df[f"target_{t}"]
                trm = tr[y.iloc[tr].notna().values]
                vam = va[y.iloc[va].notna().values]
                fit = classical_ml.fit_regressor(df[feats].iloc[trm], y.iloc[trm], df[feats].iloc[vam], y.iloc[vam])
                iv, it = eval_idx[t]
                sv = ev.score(y.iloc[iv], fit["model"].predict(df[feats].iloc[iv].astype(float)))
                st = ev.score(y.iloc[it], fit["model"].predict(df[feats].iloc[it].astype(float)))
                results[t]["classical"] = {"name": fit["name"], "val": sv, "test": st,
                                           "val_rmse_by_model": fit["val_rmse_by_model"]}
                art = {"model": fit["model"], "xgb": fit["all"]["xgboost"], "features": feats, "target": t}
                candidates[t].append(("classical", fit["name"], art, sv, st, None))
                # SHAP on the XGBoost model (test period sample)
                try:
                    shap_analysis.compute_and_save(city, t, fit["all"]["xgboost"], df[feats].iloc[it])
                except Exception as exc:
                    log.warning("SHAP failed for %s: %s", t, exc)
            # rain probability classifier
            yc = df[f"target_{config.CLS_TARGET}"]
            trm, vam = tr[yc.iloc[tr].notna().values], va[yc.iloc[va].notna().values]
            if yc.iloc[trm].nunique() > 1 and yc.iloc[vam].nunique() > 1:
                clf = classical_ml.fit_rain_classifier(df[feats].iloc[trm], yc.iloc[trm], df[feats].iloc[vam], yc.iloc[vam])
                itest = te[yc.iloc[te].notna().values]
                base_p = (df["precipitation"] >= config.RAIN_MM).astype(float)
                results[config.CLS_TARGET] = {
                    "classical": {"name": clf["name"],
                                  "val": classical_ml.classification_scores(yc.iloc[vam], clf["model"].predict_proba(df[feats].iloc[vam].astype(float))[:, 1]),
                                  "test": classical_ml.classification_scores(yc.iloc[itest], clf["model"].predict_proba(df[feats].iloc[itest].astype(float))[:, 1])},
                    "baseline": {"val": classical_ml.classification_scores(yc.iloc[vam], base_p.iloc[vam]),
                                 "test": classical_ml.classification_scores(yc.iloc[itest], base_p.iloc[itest])}}
                ver = reg.next_version(config.CLS_TARGET, "classical")
                folder = reg.artifact_dir(config.CLS_TARGET, "classical", ver)
                joblib.dump({"model": clf["model"], "xgb": clf["model"], "features": feats,
                             "target": config.CLS_TARGET}, folder / "model.joblib")
                cid = reg.register({"target": config.CLS_TARGET, "family": "classical", "name": clf["name"],
                                    "version": ver, "path": str(folder),
                                    "val_rmse": results[config.CLS_TARGET]["classical"]["val"]["rmse"],
                                    "val_mae": results[config.CLS_TARGET]["classical"]["val"]["mae"],
                                    "test_rmse": results[config.CLS_TARGET]["classical"]["test"]["rmse"],
                                    "test_mae": results[config.CLS_TARGET]["classical"]["test"]["mae"],
                                    "baseline_val_rmse": results[config.CLS_TARGET]["baseline"]["val"]["rmse"],
                                    "baseline_test_rmse": results[config.CLS_TARGET]["baseline"]["test"]["rmse"],
                                    "data_source": data_source, "n_train": int(len(trm)),
                                    "note": f"rain probability; val AUC={results[config.CLS_TARGET]['classical']['val']['auc']:.3f}"})
                act = reg.active(config.CLS_TARGET)
                rescored = None
                if act is not None and act["id"] != cid:
                    try:
                        pa = predictor.predict_rain_probability(act, df, vam)
                        rescored = classical_ml.classification_scores(yc.iloc[vam], pa)["rmse"]
                    except Exception as exc:
                        log.warning("Could not re-score active rain model: %s", exc)
                reg.promote_if_better(cid, results[config.CLS_TARGET]["classical"]["val"]["rmse"], rescored)
            log.info("classical done (%.0fs)", time.time() - t0)

        # ------------------------------------------------------------------ deep learning
        if "deep_learning" in families:
            bundle = lstm.fit(df, tr, va, epochs=lstm_epochs)
            pv_all = {}
            for t in config.REG_TARGETS:
                iv, it = eval_idx[t]
                pv = lstm.predict(bundle, df, iv)[t].values
                pt = lstm.predict(bundle, df, it)[t].values
                sv = ev.score(df[f"target_{t}"].iloc[iv], predictor.postprocess(t, pv))
                st = ev.score(df[f"target_{t}"].iloc[it], predictor.postprocess(t, pt))
                results[t]["deep_learning"] = {"name": "lstm", "val": sv, "test": st}
                candidates[t].append(("deep_learning", "lstm", bundle, sv, st, None))
            log.info("deep learning done (%.0fs)", time.time() - t0)

        # ------------------------------------------------------------------ register + promote
        promotions = {}
        for t in config.REG_TARGETS:
            ids = {}
            for family, name, obj, sv, st, _ in candidates[t]:
                ver = reg.next_version(t, family)
                folder = reg.artifact_dir(t, family, ver)
                if family == "deep_learning":
                    lstm.save(obj, folder)
                else:
                    joblib.dump(obj, folder / "model.joblib")
                ids[family] = reg.register({
                    "target": t, "family": family, "name": name, "version": ver, "path": str(folder),
                    "val_rmse": sv["rmse"], "val_mae": sv["mae"], "val_r2": sv["r2"],
                    "test_rmse": st["rmse"], "test_mae": st["mae"], "test_r2": st["r2"],
                    "baseline_val_rmse": results[t]["baseline"]["val"]["rmse"],
                    "baseline_test_rmse": results[t]["baseline"]["test"]["rmse"],
                    "data_source": data_source, "n_train": int(len(tr)), "note": f"trigger={trigger}"})
            best_family = min((c for c in candidates[t] if not np.isnan(c[3]["rmse"])),
                              key=lambda c: c[3]["rmse"])[0]
            cid = ids[best_family]
            cand_val = results[t][best_family]["val"]["rmse"]
            active = reg.active(t)
            rescored = None
            if active is not None:
                try:
                    iv = eval_idx[t][0]
                    pa = predictor.predict(active, df, iv)
                    rescored = ev.score(df[f"target_{t}"].iloc[iv], pa)["rmse"]
                except Exception as exc:
                    log.warning("Could not re-score active %s model: %s", t, exc)
            promoted, why = reg.promote_if_better(cid, cand_val, rescored)
            promotions[t] = {"candidate": best_family, "promoted": promoted, "reason": why}

        _save_drift_reference(city, df, tr)
        summary = {"city": city, "run_id": run_id, "trigger": trigger, "data_source": data_source,
                   "trained_at": db.ts_str(db.utcnow()), "n_rows": int(len(df)),
                   "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
                   "train_period": [str(df["ts"].iloc[tr[0]]), str(df["ts"].iloc[tr[-1]])],
                   "test_period": [str(df["ts"].iloc[te[0]]), str(df["ts"].iloc[te[-1]])],
                   "results": results, "promotions": promotions, "seconds": round(time.time() - t0, 1)}
        d = config.ARTIFACT_DIR / slug(city)
        d.mkdir(parents=True, exist_ok=True)
        (d / "training_summary.json").write_text(json.dumps(summary, default=str, indent=1))
        log_run("training", city, run_id, started, "success",
                {"trigger": trigger, "seconds": summary["seconds"], "promotions": promotions})
        predictor.clear_cache()
        return summary
    except Exception as exc:
        log_run("training", city, run_id, started, "failed", {"error": repr(exc), "trigger": trigger})
        log.error("Training failed: %s", exc)
        raise

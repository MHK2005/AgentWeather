"""SHAP explainability for the classical-ML family (XGBoost, via the exact TreeExplainer).

At training time we store, per target, a compact artifact:
  * global importance  : mean(|SHAP|) per feature on a sample of the TEST period
  * beeswarm sample    : SHAP values + feature values of up to 300 rows for the top features
At forecast time `explain_row` returns the per-feature contributions for the newest row.
The statistical and LSTM models are not explained with SHAP (documented in the report).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import config
from models.registry import slug

log = logging.getLogger(__name__)


def _path(city: str, target: str) -> Path:
    d = config.ARTIFACT_DIR / slug(city)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"shap_{target}.json"


def compute_and_save(city: str, target: str, xgb_model, X: pd.DataFrame, max_rows: int = 400,
                     top_k: int = 15, seed: int = 0) -> dict:
    X = X.astype(float).dropna(how="all")
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed).sort_index()
    explainer = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(X)
    sv = np.asarray(sv)
    if sv.ndim == 3:        # classifier outputs can be (n, f, classes)
        sv = sv[..., -1]
    importance = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    top = importance.head(top_k).index.tolist()
    ix = [list(X.columns).index(c) for c in top]
    out = {
        "target": target, "n_rows": int(len(X)),
        "expected_value": float(np.ravel(explainer.expected_value)[-1]),
        "importance": {k: float(v) for k, v in importance.head(30).items()},
        "beeswarm": {"features": top,
                     "shap": np.round(sv[:, ix], 5).tolist(),
                     "values": np.round(X[top].values, 4).tolist()},
    }
    _path(city, target).write_text(json.dumps(out))
    return out


def load(city: str, target: str) -> dict | None:
    p = _path(city, target)
    return json.loads(p.read_text()) if p.exists() else None


def explain_row(artifact_dir: Path, X_row: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Per-feature SHAP contributions for one row, using the saved XGBoost model of a target."""
    art = joblib.load(Path(artifact_dir) / "model.joblib")
    xgb = art.get("xgb")
    if xgb is None:
        return pd.DataFrame(columns=["feature", "value", "shap"])
    X = X_row[art["features"]].astype(float)
    sv = np.asarray(shap.TreeExplainer(xgb).shap_values(X))
    if sv.ndim == 3:
        sv = sv[..., -1]
    df = pd.DataFrame({"feature": art["features"], "value": X.iloc[0].values, "shap": sv[0]})
    return df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(top_k).reset_index(drop=True)

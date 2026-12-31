"""Classical ML family: Ridge regression and XGBoost on engineered features.

For each target we fit both, keep the one with the lower VALIDATION RMSE as the family's candidate
(`name` = 'ridge' or 'xgboost'). XGBoost uses the validation set for early stopping, which is why the
untouched TEST set is reported separately.
The rain-probability model is an XGBoost classifier (P(precip >= 0.1 mm at t+24h)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from models.evaluation import rmse


def fit_regressor(X_tr, y_tr, X_va, y_va, seed: int = 42) -> dict:
    X_tr, X_va = X_tr.astype(float), X_va.astype(float)
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 12)))
    ridge.fit(X_tr, y_tr)
    xgb = XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=5, subsample=0.85,
                       colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, n_jobs=2,
                       random_state=seed, early_stopping_rounds=40, tree_method="hist")
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    cands = {"ridge": ridge, "xgboost": xgb}
    scores = {k: rmse(y_va, m.predict(X_va)) for k, m in cands.items()}
    best = min(scores, key=scores.get)
    return {"name": best, "model": cands[best], "all": cands, "val_rmse_by_model": scores}


def fit_rain_classifier(X_tr, y_tr, X_va, y_va, seed: int = 42) -> dict:
    clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.85,
                        colsample_bytree=0.8, n_jobs=2, random_state=seed, eval_metric="logloss",
                        early_stopping_rounds=30, tree_method="hist")
    clf.fit(X_tr.astype(float), y_tr, eval_set=[(X_va.astype(float), y_va)], verbose=False)
    return {"name": "xgboost_classifier", "model": clf}


def classification_scores(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    out = {"brier": float(brier_score_loss(y, p)), "rmse": float(np.sqrt(brier_score_loss(y, p))),
           "mae": float(np.mean(np.abs(y - p))), "n": int(len(y)), "positive_rate": float(y.mean())}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return out

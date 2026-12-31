"""Model Registry (local filesystem + SQLite table `model_registry`).

One row per trained candidate (city, target, family, version). Exactly one row per (city, target) is
`is_active=1`. A new candidate becomes active ONLY if it beats the active model on the validation set
(the active model is re-scored on the *same, current* validation rows, so the comparison is fair).

NOTE: a Hopsworks model-registry backend is not implemented; the registry is local. In CI the
`storage/` folder is persisted between runs (see .github/workflows).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import config
from database import db


def slug(city: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", city.lower()).strip("_")


class ModelRegistry:
    def __init__(self, city: str, path=None):
        self.city, self.path = city, path
        db.init_db(path)

    # --------------------------------------------------------------------------- paths
    def next_version(self, target: str, family: str) -> int:
        df = db.read_sql("SELECT MAX(version) v FROM model_registry WHERE city=? AND target=? AND family=?",
                         [self.city, target, family], self.path)
        v = df["v"].iloc[0]
        return 1 if v is None or pd.isna(v) else int(v) + 1

    def artifact_dir(self, target: str, family: str, version: int) -> Path:
        p = config.MODEL_DIR / slug(self.city) / target / f"{family}_v{version}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    # --------------------------------------------------------------------------- rows
    def register(self, row: dict) -> int:
        row = {**row, "city": self.city, "is_active": 0, "trained_at": db.ts_str(db.utcnow())}
        for k, v in list(row.items()):
            if isinstance(v, (np.floating, np.integer)):
                row[k] = v.item()
            if isinstance(v, float) and np.isnan(v):
                row[k] = None
        return db.insert_row("model_registry", row, self.path)

    def get(self, model_id: int) -> dict | None:
        df = db.read_sql("SELECT * FROM model_registry WHERE id=?", [model_id], self.path)
        return None if df.empty else df.iloc[0].to_dict()

    def active(self, target: str) -> dict | None:
        df = db.read_sql("SELECT * FROM model_registry WHERE city=? AND target=? AND is_active=1",
                         [self.city, target], self.path)
        return None if df.empty else df.iloc[0].to_dict()

    def set_active(self, model_id: int) -> None:
        row = self.get(model_id)
        db.execute("UPDATE model_registry SET is_active=0 WHERE city=? AND target=?",
                   [row["city"], row["target"]], self.path)
        db.execute("UPDATE model_registry SET is_active=1 WHERE id=?", [model_id], self.path)

    def table(self, active_only: bool = False) -> pd.DataFrame:
        sql = "SELECT * FROM model_registry WHERE city=?" + (" AND is_active=1" if active_only else "")
        return db.read_sql(sql + " ORDER BY target, trained_at DESC", [self.city], self.path)

    # --------------------------------------------------------------------------- promotion rule
    def promote_if_better(self, candidate_id: int, candidate_val_rmse: float,
                          active_rescored_val_rmse: float | None) -> tuple[bool, str]:
        """Replace the active model only if the candidate is strictly better on validation data."""
        cand = self.get(candidate_id)
        act = self.active(cand["target"])
        if act is None:
            self.set_active(candidate_id)
            return True, "no active model: promoted"
        if active_rescored_val_rmse is None or np.isnan(active_rescored_val_rmse):
            self.set_active(candidate_id)
            return True, "active model could not be re-scored: promoted"
        if candidate_val_rmse < active_rescored_val_rmse:
            self.set_active(candidate_id)
            return True, (f"promoted: val RMSE {candidate_val_rmse:.4f} < active "
                          f"{active_rescored_val_rmse:.4f} (re-scored on the same validation rows)")
        return False, (f"kept active model: candidate val RMSE {candidate_val_rmse:.4f} "
                       f">= active {active_rescored_val_rmse:.4f}")

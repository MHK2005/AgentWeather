from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def chronological_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.15):
    n = len(df)
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    return df.iloc[:t_end], df.iloc[t_end:v_end], df.iloc[v_end:]


def train_horizon_bundles(
    df: pd.DataFrame,
    feature_cols: list[str],
    horizons: tuple[int, ...] = (24, 48, 72),
    out_dir: Path = Path("artifacts/models"),
) -> dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}

    for h in horizons:
        target_col = f"target_aqi_{h}h"
        sub = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
        train_df, val_df, test_df = chronological_split(sub)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols])
        X_val = scaler.transform(val_df[feature_cols])
        X_test = scaler.transform(test_df[feature_cols])

        model = XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=4,
        )
        model.fit(X_train, train_df[target_col], eval_set=[(X_val, val_df[target_col])], verbose=False)

        test_preds = model.predict(X_test)
        bundle_path = out_dir / f"aqi_{h}h_bundle.joblib"
        joblib.dump(
            {
                "horizon_hours": h,
                "feature_columns": feature_cols,
                "scaler": scaler,
                "model": model,
            },
            bundle_path,
        )
        report[f"{h}h"] = {
            "mae": float(mean_absolute_error(test_df[target_col], test_preds)),
            "r2": float(r2_score(test_df[target_col], test_preds)),
            "artifact": str(bundle_path),
        }

    return report
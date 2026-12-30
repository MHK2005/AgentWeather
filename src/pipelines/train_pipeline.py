import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import TARGET_METRICS
from src.pipelines.features import get_feature_columns
from src.utils.explain import compute_shap_summary
from src.utils.hopsworks_io import get_best_model_record, read_fg, register_model, save_json_artifact


class SmallLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def score(y_true, y_pred) -> dict[str, float]:
    return {
        "val_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "val_mae": float(mean_absolute_error(y_true, y_pred)),
        "val_r2": float(r2_score(y_true, y_pred)),
    }


def train_lstm(X_train, y_train, X_val, epochs: int = 12) -> tuple[SmallLSTM, np.ndarray]:
    X_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    X_v = torch.tensor(X_val, dtype=torch.float32).unsqueeze(1)

    model = SmallLSTM(input_dim=X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_v).numpy()
    return model, preds


def run_training():
    df = read_fg("weather_features")
    if df.empty:
        raise RuntimeError("weather_features is empty. Run backfill first.")

    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    feature_cols = get_feature_columns(df)
    report = {}

    for metric in TARGET_METRICS:
        target_col = f"target_{metric}_24h"
        sub = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
        if len(sub) < 120:
            print(f"Skipping {metric}: insufficient rows ({len(sub)})")
            continue

        split = int(len(sub) * 0.8)
        train_df, val_df = sub.iloc[:split], sub.iloc[split:]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols])
        X_val = scaler.transform(val_df[feature_cols])
        y_train = train_df[target_col].values
        y_val = val_df[target_col].values

        # 0) Naive baseline: value from 24 hours ago
        naive_pred = val_df[metric].values
        candidates = {"naive_24h": (None, score(y_val, naive_pred))}

        # 1) Statistical: SARIMAX (rolling 24h-ahead validation)
        try:
            train_vals = train_df[metric].values.astype(float)
            val_vals = val_df[metric].values.astype(float)
            sarimax_fit = SARIMAX(
                train_vals,
                order=(1, 0, 1),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)

            sarimax_preds = []
            # For each validation point i, forecast 24h ahead from observations available at time i
            history = list(train_vals)
            # Sample every 12h if val set is large to keep runtime fast while avoiding 200-step drift
            eval_step = max(1, len(val_vals) // 40)
            sarimax_idx = list(range(0, len(val_vals), eval_step))
            sarimax_true = []
            for i in sarimax_idx:
                hist_slice = np.asarray(history + list(val_vals[: i + 1]), dtype=float)
                res = sarimax_fit.apply(hist_slice, refit=False)
                sarimax_preds.append(float(res.forecast(steps=24)[-1]))
                sarimax_true.append(float(y_val[i]))
            candidates["sarimax"] = (sarimax_fit, score(sarimax_true, sarimax_preds))
        except Exception as e:
            print(f"SARIMAX failed for {metric}: {e}")

        # 2) Classical ML: Random Forest
        rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_val)
        candidates["random_forest"] = (rf, score(y_val, rf_pred))

        # 3) Deep Learning: LSTM
        lstm, lstm_pred = train_lstm(X_train, y_train, X_val)
        candidates["lstm"] = (lstm, score(y_val, lstm_pred))

        best_family = min(
            [k for k in candidates if k != "naive_24h"],
            key=lambda k: candidates[k][1]["val_rmse"],
        )
        best_model, best_metrics = candidates[best_family]
        # Keep Hopsworks registry metrics strictly numeric
        registry_metrics = {
            "val_rmse": float(best_metrics["val_rmse"]),
            "val_mae": float(best_metrics["val_mae"]),
            "val_r2": float(best_metrics["val_r2"]),
            "naive_rmse": float(candidates["naive_24h"][1]["val_rmse"]),
        }

        report[metric] = {
            **{k: v[1] for k, v in candidates.items()},
            "best_family": best_family,
        }

        # Promote only if better than current registry model
        _, current_metrics = get_best_model_record(metric)
        curr_rmse = current_metrics.get("val_rmse", float("inf")) if current_metrics else float("inf")

        if registry_metrics["val_rmse"] < curr_rmse:
            out_dir = Path(f"artifacts/models/{metric}")
            out_dir.mkdir(parents=True, exist_ok=True)
            bundle = {
                "metric": metric,
                "model_family": best_family,
                "feature_columns": feature_cols,
                "scaler": scaler,
                "model": best_model if best_family != "lstm" else None,
                "lstm_state_dict": best_model.state_dict() if best_family == "lstm" else None,
                "input_dim": len(feature_cols),
            }
            joblib.dump(bundle, out_dir / "bundle.joblib")

            # Compute SHAP summary on RF model for dashboard explainability
            shap_df = compute_shap_summary(rf, pd.DataFrame(X_val, columns=feature_cols))
            shap_df.to_csv(out_dir / "shap_summary.csv", index=False)

            register_model(metric, out_dir, registry_metrics)
            print(f"Promoted {best_family} for {metric}: RMSE {registry_metrics['val_rmse']:.3f} < {curr_rmse:.3f}")
        else:
            print(f"Kept existing model for {metric}: {registry_metrics['val_rmse']:.3f} >= {curr_rmse:.3f}")

    save_json_artifact(Path("artifacts/training_report.json"), report)


if __name__ == "__main__":
    run_training()
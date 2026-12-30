from pathlib import Path
import joblib
import pandas as pd
import torch
from src.config import TARGET_METRICS
from src.pipelines.train_pipeline import SmallLSTM
from src.utils.hopsworks_io import get_best_model_record, read_fg, upsert_fg
from src.utils.time_utils import utc_now_hour


def forecast_node(state: dict) -> dict:
    ts = utc_now_hour()
    df = read_fg("weather_features")
    if df.empty:
        return {**state, "timestamp_utc": ts.isoformat(), "forecasts": {}}

    df_sorted = df.sort_values("timestamp_utc")
    latest = df_sorted.tail(1)
    forecasts: dict[str, float] = {}
    ledger_rows = []

    for metric in TARGET_METRICS:
        try:
            model_rec, _ = get_best_model_record(metric)
            if model_rec is None:
                continue
            model_dir = Path(model_rec.download())
            bundle = joblib.load(model_dir / "bundle.joblib")
            cols = bundle["feature_columns"]
            scaler = bundle["scaler"]
            row_df = latest.reindex(columns=cols)
            # Impute any missing/NaN feature with the training mean rather than 0.0
            means = pd.Series(scaler.mean_, index=cols)
            row_df = row_df.fillna(means)
            X_scaled = scaler.transform(row_df)

            fam = bundle["model_family"]
            if fam == "random_forest":
                pred = float(bundle["model"].predict(X_scaled)[0])
            elif fam == "sarimax":
                hist_vals = df_sorted[metric].dropna().tail(168).values.astype(float)
                if len(hist_vals) > 0:
                    res = bundle["model"].apply(hist_vals, refit=False)
                    pred = float(res.forecast(steps=24)[-1])
                else:
                    pred = float(bundle["model"].forecast(steps=24)[-1])
            elif fam == "lstm":
                seq_len = int(bundle.get("lstm_seq_len") or 1)
                hist_df = df_sorted.tail(seq_len).reindex(columns=cols).fillna(means)
                if len(hist_df) < seq_len:
                    pad_rows = seq_len - len(hist_df)
                    pad_df = pd.concat([hist_df.iloc[[0]]] * pad_rows, ignore_index=True)
                    hist_df = pd.concat([pad_df, hist_df], ignore_index=True)
                X_seq = scaler.transform(hist_df)
                net = SmallLSTM(input_dim=bundle["input_dim"])
                net.load_state_dict(bundle["lstm_state_dict"])
                net.eval()
                with torch.no_grad():
                    pred_norm = float(net(torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0)).item())
                y_std = float(bundle.get("lstm_y_std") if bundle.get("lstm_y_std") is not None else 1.0)
                y_mean = float(bundle.get("lstm_y_mean") if bundle.get("lstm_y_mean") is not None else 0.0)
                pred = pred_norm * y_std + y_mean
            else:
                continue

            forecasts[metric] = round(pred, 2)
            ledger_rows.append({
                "timestamp_utc": ts,
                "metric": metric,
                "forecast_24h": round(pred, 2),
                "model_family": fam,
            })
        except Exception as exc:
            print(f"Forecast failed for {metric}: {exc}")

    if ledger_rows:
        upsert_fg("forecast_ledger", pd.DataFrame(ledger_rows), primary_key=["timestamp_utc", "metric"])

    return {**state, "timestamp_utc": ts.isoformat(), "forecasts": forecasts}
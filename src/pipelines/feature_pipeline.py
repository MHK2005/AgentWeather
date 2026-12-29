import pandas as pd
from src.pipelines.fetch_sources import fetch_fused_current_row
from src.pipelines.features import build_features
from src.utils.hopsworks_io import read_fg, upsert_fg
from src.utils.time_utils import utc_now_hour


def run_hourly_feature_pipeline():
    ts = utc_now_hour()
    new_row = fetch_fused_current_row(ts)
    hist = read_fg("weather_features")
    if not hist.empty:
        base_cols = [c for c in new_row.columns if c in hist.columns]
        combined = pd.concat([hist[base_cols].tail(72), new_row], ignore_index=True)
    else:
        combined = new_row

    featured = build_features(combined, add_targets=True)
    upsert_fg("weather_features", featured.tail(25), primary_key=["timestamp_utc"], event_time="timestamp_utc")
    print(f"Ingested and stored features for {ts.isoformat()}.")


if __name__ == "__main__":
    run_hourly_feature_pipeline()
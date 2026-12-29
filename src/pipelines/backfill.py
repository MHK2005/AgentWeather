import argparse
from datetime import datetime, timedelta, timezone
from src.pipelines.fetch_sources import fetch_historical_openmeteo
from src.pipelines.features import build_features
from src.utils.hopsworks_io import upsert_fg


def run_backfill(days: int = 90):
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=days)
    raw_df = fetch_historical_openmeteo(start.isoformat(), end.isoformat())
    feat_df = build_features(raw_df, add_targets=True)
    upsert_fg("weather_features", feat_df, primary_key=["timestamp_utc"], event_time="timestamp_utc")
    print(f"Backfilled {len(feat_df)} hourly rows from {start} to {end}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    run_backfill(args.days)
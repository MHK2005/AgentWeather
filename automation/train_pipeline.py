"""Training job: refresh data, train all three model families, register / promote, run the agents once.

    python -m automation.train_pipeline --city Karachi --trigger daily

--trigger daily  : the scheduled run
--trigger drift  : started by the Drift Agent's repository_dispatch (see .github/workflows/train_on_drift.yml)
A new model only replaces the active one if it is better on validation (the registry decides, not this script).
"""
from __future__ import annotations

import argparse
import logging
import sys

import config
from agents.graph import run_agents
from automation.common import add_city_args, emit, resolve_city
from backend import services
from data.backfill import backfill, ingest
from models.training import train_all

log = logging.getLogger("automation.train")


def main(argv=None) -> int:
    config.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    add_city_args(p)
    p.add_argument("--trigger", default="daily", choices=["daily", "drift", "manual"])
    p.add_argument("--hours", type=int, default=72)
    p.add_argument("--backfill-days", type=int, default=240)
    p.add_argument("--lstm-epochs", type=int, default=40)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)

    city = resolve_city(args)
    result: dict = {"city": city["name"], "trigger": args.trigger, "mode": config.DATA_MODE}
    try:
        first = services.data_status(city["name"])["feature_rows"] == 0
        r = backfill(city, args.backfill_days) if first else ingest(city, args.hours)
        result["data_source"] = r.get("data_source")
    except Exception as exc:
        log.error("data refresh failed (%s); training on the data already stored", exc)
        result["data_refresh_error"] = repr(exc)
    try:
        t = train_all(city["name"], trigger=args.trigger, lstm_epochs=args.lstm_epochs)
        promoted = {k: v["promoted"] for k, v in t["promotions"].items()}
        result.update(training="success", seconds=t["seconds"], promoted=promoted,
                      promoted_count=sum(promoted.values()), kept_active_count=len(promoted) - sum(promoted.values()))
    except Exception as exc:
        result.update(training="failed", error=repr(exc))
        log.error("training failed: %s", exc)
        emit(result, args.output)
        return 1
    try:
        st = run_agents(city, trigger="daily", force_report=True)
        result["agents"] = st.get("node_status")
    except Exception as exc:
        result["agents"] = f"failed: {exc!r}"
    emit(result, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

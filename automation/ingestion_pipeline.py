"""Hourly job: fetch new data, then run the four agents.

    python -m automation.ingestion_pipeline --city Karachi

First run for a city (no data yet): backfills --backfill-days of history.
If the city has no trained models yet, trains them once (so the first run is slow, later runs take seconds).
Later runs: fetch the last --hours hours (overlap is safe, rows are upserted).
Exit code 1 if ingestion failed, so a CI run shows red instead of hiding the problem.
The agents still run after a failed ingestion (they use the data already stored) and the failure is logged.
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

log = logging.getLogger("automation.ingestion")


def main(argv=None) -> int:
    config.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    add_city_args(p)
    p.add_argument("--hours", type=int, default=72, help="hours of recent data to fetch on a normal run")
    p.add_argument("--backfill-days", type=int, default=180, help="history to fetch the first time")
    p.add_argument("--bootstrap-epochs", type=int, default=40, help="LSTM epochs if this run has to train the first models")
    p.add_argument("--no-agents", action="store_true", help="only ingest, do not run the agent graph")
    p.add_argument("--output", default=None, help="write the JSON result to this file")
    args = p.parse_args(argv)

    city = resolve_city(args)
    result: dict = {"city": city["name"], "mode": config.DATA_MODE}
    failed = False
    try:
        first = services.data_status(city["name"])["feature_rows"] == 0
        r = backfill(city, args.backfill_days) if first else ingest(city, args.hours)
        result.update(ingestion="success", backfill=first, rows=r.get("rows_features"), data_source=r.get("data_source"))
    except Exception as exc:  # ingestion already logged it to api_failure_log / pipeline_runs
        failed = True
        result.update(ingestion="failed", error=repr(exc))
        log.error("ingestion failed: %s", exc)

    if not args.no_agents and not failed and services.data_status(city["name"])["models_active"] == 0:
        try:  # very first run for this city: nothing to forecast with yet
            from models.training import train_all
            t = train_all(city["name"], trigger="bootstrap", lstm_epochs=args.bootstrap_epochs)
            result["bootstrap_training_seconds"] = t["seconds"]
        except Exception as exc:
            failed = True
            result.update(bootstrap_training="failed", error=repr(exc))
            log.error("bootstrap training failed: %s", exc)
    if not args.no_agents:
        try:
            st = run_agents(city, trigger="hourly")
            result.update(agents=st.get("node_status"), agent_errors=st.get("errors"),
                          retrain_requested=bool(st.get("retrain_requested")))
        except Exception as exc:
            failed = True
            result.update(agents="failed", error=repr(exc))
            log.error("agent graph failed: %s", exc)
    emit(result, args.output)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

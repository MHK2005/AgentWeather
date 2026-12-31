"""Shared LangGraph state + persistence.

All four agents read and write ONE state dict. Between runs the durable part of it is saved in the
`agent_state` table under key `graph_state` (the 'Forecast Ledger' state): last forecast time, active
alerts, last report time, last drift result. It is loaded at the start of every run.
"""
from __future__ import annotations

from typing import Any, TypedDict

from database import db

PERSISTED = ["last_forecast_issued", "active_alerts", "last_report_at", "last_drift", "retrain_requested",
             "last_run_id", "data_source"]


class AgentState(TypedDict, total=False):
    city: dict
    run_id: str
    trigger: str                    # hourly | daily | manual
    force_report: bool
    # forecast agent
    forecast_table: list[dict]      # 24 rows: target_time + one column per metric
    current_obs: dict
    issued_at: str
    data_source: str
    # alert agent
    alerts: list[dict]              # active hazards for this run
    new_alerts: list[dict]          # hazards that are new or escalated since the previous run
    # report agent
    report: dict
    # drift agent
    drift: dict
    retrain_requested: bool
    # bookkeeping
    node_status: dict[str, str]
    errors: list[str]
    # persisted between runs
    last_forecast_issued: str
    active_alerts: list[dict]
    last_report_at: str
    last_drift: dict
    last_run_id: str


def load_persisted(city: str) -> dict[str, Any]:
    saved = db.get_state(city, "graph_state", {}) or {}
    return {k: saved[k] for k in PERSISTED if k in saved}


def save_persisted(city: str, state: AgentState) -> None:
    saved = db.get_state(city, "graph_state", {}) or {}
    saved.update({
        "last_forecast_issued": state.get("issued_at", saved.get("last_forecast_issued")),
        "active_alerts": state.get("alerts", saved.get("active_alerts", [])),
        "last_report_at": (db.ts_str(db.utcnow()) if state.get("report") else saved.get("last_report_at")),
        "last_drift": state.get("drift", saved.get("last_drift")),
        "retrain_requested": bool(state.get("retrain_requested", saved.get("retrain_requested", False))),
        "last_run_id": state.get("run_id"),
        "data_source": state.get("data_source", saved.get("data_source")),
    })
    db.set_state(city, "graph_state", saved)

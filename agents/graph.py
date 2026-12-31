"""One LangGraph workflow, four agents, one shared state.

    START -> forecast -> alert -> drift --(report needed?)--> report -> END
                                         \\--(no)------------------> END

Report is needed when: it is the first report of the day (>= 20 h since the last), a NEW or escalated
alert was raised in this run, or the caller forces it. Each node is wrapped so a failing agent is
logged, marked in `node_status`, and never stops the rest of the graph.
"""
from __future__ import annotations

import logging
import time
import traceback

import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents import alert_agent, drift_agent, forecast_agent, weather_report_agent
from agents.state import AgentState, load_persisted, save_persisted
from data.backfill import log_run, new_run_id
from database import db
from features.feature_store import FeatureStore

log = logging.getLogger(__name__)


def _wrap(name: str, fn):
    def node(state: AgentState) -> dict:
        t0, started = time.perf_counter(), db.utcnow()
        status = dict(state.get("node_status") or {})
        errors = list(state.get("errors") or [])
        try:
            update = fn(state) or {}
            status[name] = "success"
            details = {"seconds": round(time.perf_counter() - t0, 2)}
            log_run(f"agent:{name}", state["city"]["name"], state["run_id"], started, "success", details)
        except Exception as exc:
            update = {}
            status[name] = "failed"
            errors.append(f"{name}: {exc!r}")
            log.error("Agent %s failed: %s\n%s", name, exc, traceback.format_exc())
            log_run(f"agent:{name}", state["city"]["name"], state["run_id"], started, "failed", {"error": repr(exc)})
        return {**update, "node_status": status, "errors": errors}
    return node


def _needs_report(state: AgentState) -> str:
    if state.get("force_report") or state.get("new_alerts") or state.get("trigger") == "daily":
        return "report"
    last = state.get("last_report_at")
    if not last or pd.Timestamp(db.utcnow()) - pd.Timestamp(last) >= pd.Timedelta(hours=20):
        return "report"
    return "end"


def build_graph(store: FeatureStore | None = None):
    store = store or FeatureStore()
    g = StateGraph(AgentState)
    g.add_node("forecast", _wrap("forecast", lambda s: forecast_agent.run(s, store)))
    g.add_node("alert", _wrap("alert", alert_agent.run))
    g.add_node("drift", _wrap("drift", lambda s: drift_agent.run(s, store)))

    def report(s: AgentState) -> dict:
        trig = "manual" if s.get("force_report") else "new_alert" if s.get("new_alerts") else "daily"
        return weather_report_agent.run(s, trig)

    g.add_node("report", _wrap("report", report))
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "drift")
    g.add_conditional_edges("drift", _needs_report, {"report": "report", "end": END})
    g.add_edge("report", END)
    return g.compile()


def run_agents(city: dict, trigger: str = "hourly", force_report: bool = False,
               store: FeatureStore | None = None) -> AgentState:
    """Run the whole graph once for a city and persist the shared state."""
    store = store or FeatureStore()
    run_id = new_run_id()
    init: AgentState = {"city": city, "run_id": run_id, "trigger": trigger, "force_report": force_report,
                        "node_status": {}, "errors": [], **load_persisted(city["name"])}
    final = build_graph(store).invoke(init)
    save_persisted(city["name"], final)
    log.info("Agent run %s done: %s", run_id, final.get("node_status"))
    return final

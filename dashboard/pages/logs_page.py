"""10. System Logs."""
from __future__ import annotations

import streamlit as st

from backend import services
from dashboard.components import ui


def _tbl(df, name: str, key: str):
    if df.empty:
        st.info("Nothing logged yet.")
        return
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button(f"Download {name} CSV", df.to_csv(index=False), f"{name}.csv", "text/csv", key=key)


def render(ctx: dict) -> None:
    st.markdown("## System Logs")
    city = ctx["city"]
    tabs = st.tabs(["Forecast ledger", "Agent call log", "Drift log", "Pipeline runs", "API failures", "Data status"])
    with tabs[0]:
        st.caption("Append-only: each row is a forecast that was issued, kept unchanged so it can be checked against what happened.")
        led = services.ledger(city, 1000)
        n = st.slider("Rows", 50, 1000, 200, 50, key="ledger_rows")
        _tbl(led.head(n), "forecast_ledger", "dl_led")
    with tabs[1]:
        st.caption("Every LLM call, including failed and skipped ones, with prompt, response, latency and error.")
        _tbl(services.agent_calls(city, 1000), "agent_call_log", "dl_calls")
    with tabs[2]:
        _tbl(services.drift_log(city, 2000), "drift_log", "dl_drift")
    with tabs[3]:
        _tbl(services.agent_runs(city, 500), "pipeline_runs", "dl_runs")
    with tabs[4]:
        st.caption("Failed weather or air-quality API requests. Live mode never falls back silently to demo data.")
        _tbl(services.api_failures(city, 500), "api_failures", "dl_api")
    with tabs[5]:
        s = ctx["status"]
        st.json({k: (str(v) if not isinstance(v, (int, float, bool, list, str, type(None))) else v) for k, v in s.items()})
        st.markdown("**Data actions**")
        c = st.columns(2)
        hours = c[0].slider("Hours of recent data to fetch", 24, 24 * 14, 24 * 7, 24, key="ing_hours")
        if c[1].button("Fetch latest data now", key="ingest_btn"):
            with st.spinner("Fetching..."):
                try:
                    r = services.action_ingest(ctx["rec"], hours)
                    st.cache_data.clear()
                    st.success(f"Ingestion finished: {r}")
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}. See the API failures tab.")

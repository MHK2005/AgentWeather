"""AgentWeather - Streamlit dashboard entry point.   Run:  streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

import config
from backend import services
from dashboard.components import ui
from dashboard.pages import (agent_activity, air_quality, analytics, drift_page, forecast_24h, logs_page,
                             model_performance, overview, report, shap_page)

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide", initial_sidebar_state="expanded")
config.setup_logging()
ui.inject_css()

PAGES = {
    "Overview": overview.render,
    "24-Hour Forecast": forecast_24h.render,
    "Air Quality Intelligence": air_quality.render,
    "Weather Analytics": analytics.render,
    "AI Weather Report": report.render,
    "Agent Activity": agent_activity.render,
    "Model Performance": model_performance.render,
    "SHAP Explainability": shap_page.render,
    "Drift Monitoring": drift_page.render,
    "System Logs": logs_page.render,
}


def _select_city() -> dict:
    """Sidebar city picker with live geocoding search. Returns the city record."""
    known = services.known_cities()
    default = config.DEFAULT_CITY["name"]
    options = list(dict.fromkeys(known + [default] + [c["name"] for c in config.KNOWN_CITIES]))
    if "city" not in st.session_state:
        st.session_state.city = known[0] if known else default
    with st.sidebar.form("city_search", clear_on_submit=False):
        q = st.text_input("Search a city", placeholder="e.g. Karachi, Lahore, London", key="city_q")
        go = st.form_submit_button("Search")
    if go and q.strip():
        try:
            st.session_state.cands = services.search_city(q.strip())
        except Exception as exc:
            st.session_state.cands = []
            st.sidebar.error(f"City search failed: {exc}")
        if not st.session_state.get("cands"):
            st.sidebar.warning("No match found.")
    cands = st.session_state.get("cands", [])
    if cands:
        labels = {f"{c['name']}, {c.get('country', '')} ({c['latitude']:.2f}, {c['longitude']:.2f})": c for c in cands}
        pick = st.sidebar.selectbox("Search results", list(labels), key="cand_pick")
        if st.sidebar.button("Use this city", key="use_city"):
            c = labels[pick]
            services.remember_city(c)
            st.session_state.city = c["name"]
            st.session_state.cands = []
            st.rerun()
    if st.session_state.city not in options:
        options.insert(0, st.session_state.city)
    city = st.sidebar.selectbox("City", options, index=options.index(st.session_state.city), key="city_select")
    st.session_state.city = city
    return services.city_record(city)


def _context(rec: dict, tz: str) -> dict:
    city = rec["name"]
    status = services.data_status(city)
    fc = services.latest_forecast(city)
    issued = None
    if not fc.empty:
        issued = (fc["target_time"].min() - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
        fc = fc.assign(t=ui.to_tz(fc["target_time"], tz))
    return {"city": city, "rec": rec, "tz": tz, "status": status, "fc": fc, "issued": issued,
            "cur": services.current_observation(city), "alerts": services.active_alerts(city),
            "report": services.latest_report(city)}


def main() -> None:
    st.sidebar.markdown('<div class="sidebar-brand">AgentWeather</div><div class="small-muted">Agentic weather and air-quality forecasting</div>',
                        unsafe_allow_html=True)
    st.sidebar.write("")
    rec = _select_city()
    tz = st.sidebar.selectbox("Show times in", ui.TIMEZONES, index=1 if "Karachi" in rec["name"] else 0, key="tz")
    page = st.sidebar.radio("Section", list(PAGES), key="page", label_visibility="collapsed")
    ctx = _context(rec, tz)
    s = ctx["status"]
    st.sidebar.markdown("---")
    st.sidebar.markdown(f'<span class="pill">{"DEMO data" if s["is_demo"] else ("live data" if s["feature_rows"] else "no data yet")}</span>'
                        f'<span class="pill">{s["models_active"]} active models</span>'
                        f'<span class="pill">LLM: {"Groq" if s["groq_configured"] else "template"}</span>', unsafe_allow_html=True)
    if config.DATA_MODE == "demo":
        st.sidebar.caption("AGENTWEATHER_MODE=demo: data comes from a synthetic generator.")
    ui.demo_banner(s)
    PAGES[page](ctx)


main()

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import SETTINGS, TARGET_METRICS
from src.utils.hopsworks_io import read_fg

st.set_page_config(page_title=f"AgentWeather - {SETTINGS.city_name}", layout="wide")
st.title(f"AgentWeather: {SETTINGS.city_name} 24-Hour Forecast")

ledger = read_fg("forecast_ledger")
features = read_fg("weather_features")
agent_logs = read_fg("agent_call_log")
drift_logs = read_fg("drift_log")

# 1) 24h Forecasts
st.subheader("24-Hour Ahead Forecasts")
if not ledger.empty:
    latest = ledger.sort_values("timestamp_utc").groupby("metric").tail(1)
    cols = st.columns(4)
    for idx, row in enumerate(latest.itertuples()):
        cols[idx % 4].metric(row.metric.replace("_", " ").upper(), f"{row.forecast_24h}")
else:
    st.info("No forecasts logged yet. Run the hourly feature + agent pipeline.")

# 2) News-style Weather Report & Agent Activity Panel
col_left, col_right = st.columns([2, 1])
with col_left:
    st.subheader("News-Style Weather Report")
    if not agent_logs.empty:
        reports = agent_logs[agent_logs["agent_name"] == "weather_report_agent"].sort_values("timestamp_utc")
        st.write(reports.iloc[-1]["response"] if not reports.empty else "Pending daily report.")
    else:
        st.write("Pending daily report.")

with col_right:
    st.subheader("Agent Activity: Alerts")
    if not agent_logs.empty:
        alerts = agent_logs[agent_logs["agent_name"] == "alert_agent"].sort_values("timestamp_utc").tail(5)
        for row in alerts.itertuples():
            st.warning(row.response)
    else:
        st.success("No active hazard alerts.")

# 3) EDA & SHAP Explainability
st.subheader("EDA & Model Explainability (SHAP)")
selected_metric = st.selectbox("Select metric", TARGET_METRICS)
if not features.empty:
    fig = px.line(features.sort_values("timestamp_utc").tail(168), x="timestamp_utc", y=selected_metric, title=f"{selected_metric} (Last 7 Days)")
    st.plotly_chart(fig, use_container_width=True)

shap_path = Path(f"artifacts/models/{selected_metric}/shap_summary.csv")
if shap_path.exists():
    shap_df = pd.read_csv(shap_path).head(15)
    st.plotly_chart(px.bar(shap_df, x="mean_abs_shap", y="feature", orientation="h", title=f"Top SHAP Features ({selected_metric})"), use_container_width=True)
else:
    st.caption("Run training pipeline to generate SHAP summaries.")

# 4) Drift & Failed Agent Calls
st.subheader("Monitoring: Drift Events & Failed LLM Calls")
d_col, f_col = st.columns(2)
with d_col:
    st.markdown("**Drift Log**")
    st.dataframe(drift_logs.sort_values("timestamp_utc", ascending=False).head(20) if not drift_logs.empty else pd.DataFrame(), use_container_width=True)
with f_col:
    st.markdown("**Failed Agent Calls**")
    if not agent_logs.empty:
        failed = agent_logs[agent_logs["status"] != "success"].sort_values("timestamp_utc", ascending=False)
        st.dataframe(failed.head(20), use_container_width=True)
    else:
        st.caption("No failures recorded.")
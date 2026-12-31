import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import SETTINGS, TARGET_METRICS
from src.utils.hopsworks_io import get_best_model_record, read_fg
from src.utils.time_utils import to_karachi_str


def load_shap_summary(metric: str) -> pd.DataFrame:
    local_path = Path(f"artifacts/models/{metric}/shap_summary.csv")
    if local_path.exists():
        return pd.read_csv(local_path)
    try:
        model_rec, _ = get_best_model_record(metric)
        if model_rec is not None:
            model_dir = Path(model_rec.download())
            reg_path = model_dir / "shap_summary.csv"
            if reg_path.exists():
                return pd.read_csv(reg_path)
    except Exception:
        pass
    return pd.DataFrame()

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
        if not reports.empty:
            last_report = reports.iloc[-1]
            st.caption(f"Generated: {to_karachi_str(pd.to_datetime(last_report['timestamp_utc'], utc=True).to_pydatetime())}")
            st.write(last_report["response"])
        else:
            st.write("Pending daily report.")
    else:
        st.write("Pending daily report.")

with col_right:
    st.subheader("Agent Activity: Alerts")
    if not agent_logs.empty:
        alerts = agent_logs[agent_logs["agent_name"] == "alert_agent"].sort_values("timestamp_utc").tail(5)
        if not alerts.empty:
            for row in alerts.itertuples():
                ts_label = to_karachi_str(pd.to_datetime(row.timestamp_utc, utc=True).to_pydatetime())
                st.warning(f"**{ts_label}**\n\n{row.response}")
        else:
            st.success("No active hazard alerts.")
    else:
        st.success("No active hazard alerts.")

# 3) EDA & SHAP Explainability
st.subheader("EDA & Model Explainability (SHAP)")
selected_metric = st.selectbox("Select metric", TARGET_METRICS)
if not features.empty:
    fig = px.line(features.sort_values("timestamp_utc").tail(168), x="timestamp_utc", y=selected_metric, title=f"{selected_metric} (Last 7 Days)")
    st.plotly_chart(fig, use_container_width=True)

shap_df = load_shap_summary(selected_metric)
if not shap_df.empty:
    st.plotly_chart(px.bar(shap_df.head(15), x="mean_abs_shap", y="feature", orientation="h", title=f"Top SHAP Features ({selected_metric})"), use_container_width=True)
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
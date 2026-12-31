"""4. Weather Analytics - exploratory data analysis of all six metrics."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from backend import services
from data import eda
from dashboard.components import charts, theme, ui


@st.cache_data(ttl=120, show_spinner=False)
def _bundle(city: str, key: str):
    return services.eda_bundle(city)


def render(ctx: dict) -> None:
    st.markdown("## Weather Analytics")
    b = _bundle(ctx["city"], str(ctx["status"]["latest_ts"]))
    obs = b["obs"]
    if obs.empty:
        ui.empty_state("No observations yet. Open Overview to set this city up.")
        return
    st.caption(f"{len(obs):,} hourly records from {obs['ts'].min():%Y-%m-%d} to {obs['ts'].max():%Y-%m-%d}. "
               + ("SYNTHETIC demo data." if ctx["status"]["is_demo"] else "Open-Meteo model-assimilated observations."))
    t1, t2, t3, t4, t5 = st.tabs(["Summary", "Distributions", "Daily & seasonal patterns", "Autocorrelation", "Correlations"])
    with t1:
        st.dataframe(b["summary"], width="stretch", hide_index=True)
        st.caption("adf_p < 0.05 -> series looks stationary (Augmented Dickey-Fuller). Missing % is BEFORE imputation was applied "
                   "to gaps; imputed cells are flagged in the observations table (column imputed_cols).")
    label = st.selectbox("Metric", list(eda.EDA_COLUMNS), key="eda_metric")
    col = eda.EDA_COLUMNS[label]
    color = theme.METRIC_COLORS.get(col if col != "wind_speed" else "wind_speed", theme.VIOLET)
    with t2:
        a, c = st.columns(2)
        fig = go.Figure(go.Histogram(x=obs[col].dropna(), nbinsx=50, marker=dict(color=color)))
        a.plotly_chart(charts._base(fig, f"Distribution of {label}", 330), width="stretch", theme=None)
        recent = obs.tail(24 * 21)
        fig = go.Figure(go.Scatter(x=ui.to_tz(recent["ts"], ctx["tz"]), y=recent[col], line=dict(color=color, width=2)))
        c.plotly_chart(charts._base(fig, f"{label}: last 21 days", 330), width="stretch", theme=None)
        fig = go.Figure(go.Box(y=obs[col].dropna(), marker_color=color, name=label, boxpoints="outliers"))
        st.plotly_chart(charts._base(fig, "Spread and outliers", 300), width="stretch", theme=None)
    with t3:
        a, c = st.columns(2)
        d = eda.diurnal_profile(obs, col)
        fig = go.Figure([go.Scatter(x=d["hour"], y=d["mean"], line=dict(color=color, width=3), name="mean"),
                         go.Scatter(x=d["hour"], y=d["mean"] + d["std"], line=dict(width=0), showlegend=False),
                         go.Scatter(x=d["hour"], y=d["mean"] - d["std"], fill="tonexty", line=dict(width=0),
                                    fillcolor=charts._rgba(color, .18), name="±1 sd")])
        fig.update_xaxes(title="hour of day (UTC)")
        a.plotly_chart(charts._base(fig, f"Typical day: {label}", 330), width="stretch", theme=None)
        m = eda.monthly_profile(obs, col)
        fig = go.Figure(go.Bar(x=m["month"], y=m["mean"], marker=dict(color=color)))
        c.plotly_chart(charts._base(fig, f"Monthly mean: {label}", 330), width="stretch", theme=None)
    with t4:
        ac = eda.autocorrelation(obs, col)
        if ac.empty:
            st.info("Not enough data for an autocorrelation plot.")
        else:
            fig = go.Figure(go.Bar(x=ac["lag"], y=ac["acf"], marker=dict(color=ac["acf"], colorscale=[[0, theme.CYAN], [1, theme.PINK]])))
            fig.update_xaxes(title="lag (hours)")
            st.plotly_chart(charts._base(fig, f"Autocorrelation of {label}", 330), width="stretch", theme=None)
            st.caption("Peaks at lag 24, 48, 72 show the daily cycle - the reason the models use a 24-hour seasonal term, "
                       "24 h lags, and the 'value 24 h ago' baseline.")
    with t5:
        st.plotly_chart(charts.heatmap(b["corr"]), width="stretch", theme=None)

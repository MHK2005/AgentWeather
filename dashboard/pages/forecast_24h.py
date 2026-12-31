"""2. 24-Hour Forecast - one interactive chart per metric + historical vs predicted comparison."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from backend import services
from dashboard.components import charts, theme, ui

SPEC = [("temperature", "Temperature", "°C"), ("precipitation", "Precipitation", "mm/h"),
        ("humidity", "Humidity", "%"), ("uv_index", "UV index", ""), ("wind_speed", "Wind speed", "m/s")]


def render(ctx: dict) -> None:
    st.markdown("## 24-Hour Forecast")
    fc = ctx["fc"]
    if fc.empty:
        ui.empty_state("No forecast yet. Open Overview to set this city up.")
        return
    st.caption("Each point is a 24 h-ahead forecast issued from the data available 24 h earlier; "
               "together the newest 24 forecast origins form the curve for the next 24 hours.")
    tabs = st.tabs(["Temperature", "Rain", "Humidity", "UV", "Wind", "AQI", "Table"])
    with tabs[0]:
        st.plotly_chart(charts.forecast_line(fc, "temperature", "Temperature", "°C", theme.PINK,
                                             hlines=[(35, "heat watch")] if fc["temperature"].max() > 30 else None), width="stretch", theme=None)
    with tabs[1]:
        a, b = st.columns(2)
        a.plotly_chart(charts.forecast_line(fc, "precipitation", "Precipitation (mm per hour)", "mm/h", theme.CYAN), width="stretch", theme=None)
        import plotly.graph_objects as go
        fig = go.Figure(go.Bar(x=fc["t"], y=fc["rain_probability"] * 100, marker=dict(color=fc["rain_probability"], colorscale=[[0, "#1e3a8a"], [1, theme.CYAN]])))
        fig.update_yaxes(title="%", range=[0, 100])
        b.plotly_chart(charts._base(fig, "Probability of rain (>= 0.1 mm)", 340), width="stretch", theme=None)
    with tabs[2]:
        st.plotly_chart(charts.forecast_line(fc, "humidity", "Relative humidity", "%", "#38bdf8"), width="stretch", theme=None)
    with tabs[3]:
        st.plotly_chart(charts.forecast_line(fc, "uv_index", "UV index", "", "#fb923c", hlines=[(6, "high"), (8, "very high")]), width="stretch", theme=None)
    with tabs[4]:
        a, b = st.columns([3, 2])
        a.plotly_chart(charts.forecast_line(fc, "wind_speed", "Wind speed", "m/s", theme.GREEN), width="stretch", theme=None)
        b.plotly_chart(charts.wind_polar(fc), width="stretch", theme=None)
    with tabs[5]:
        st.plotly_chart(charts.aqi_band_chart(fc), width="stretch", theme=None)
    with tabs[6]:
        show = fc.drop(columns=["target_time"], errors="ignore").rename(columns={"t": f"time ({ctx['tz']})"}).round(2)
        st.dataframe(show, width="stretch", hide_index=True)
        st.download_button("Download forecast CSV", show.to_csv(index=False), f"{ctx['city']}_forecast.csv", "text/csv")

    st.markdown("### Historical vs predicted")
    metric = st.selectbox("Metric", [m for m in ("temperature", "aqi", "humidity", "uv_index", "wind_speed", "precipitation")],
                          key="hist_metric")
    hours = st.slider("Hours to show", 48, 240, 120, 24, key="hist_hours")
    hist, kind = services.history_vs_predicted(ctx["city"], metric, hours)
    if hist.empty:
        ui.empty_state("No actual-vs-predicted data yet.")
    else:
        hist = hist.copy()
        hist["ts"] = ui.to_tz(hist["ts"], ctx["tz"])
        st.plotly_chart(charts.history_vs_pred(hist, f"{metric}: actual vs 24 h-ahead prediction", ""), width="stretch", theme=None)
        err = (hist["predicted"] - hist["actual"]).dropna()
        c = st.columns(3)
        c[0].metric("RMSE (shown window)", f"{(err ** 2).mean() ** .5:.3f}")
        c[1].metric("MAE (shown window)", f"{err.abs().mean():.3f}")
        c[2].metric("Bias", f"{err.mean():+.3f}")
        if kind == "backtest":
            st.info("Backtest view: predictions of the active model for historical forecast origins in the held-out TEST period "
                    "(the model was not trained on them). Live comparisons appear here once 24 h of forecasts have been verified.")
        else:
            st.success("Live view: forecasts from the Forecast Ledger compared with what was later observed.")

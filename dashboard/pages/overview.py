"""1. Overview - six metric cards, alerts banner, report headline, bootstrap for new cities."""
from __future__ import annotations

import streamlit as st

from agents import rules
from backend import services
from dashboard.components import theme, ui


def bootstrap_box(ctx: dict) -> None:
    """Shown when a city has no data or models yet: runs the full real pipeline."""
    st.markdown("### Set up this city")
    mode = "DEMO (synthetic data)" if ctx["status"]["mode"] == "demo" else "LIVE (Open-Meteo APIs)"
    ui.card(f"<b>{ui.esc(ctx['city'])}</b> has no trained models yet. The set-up fetches history, trains "
            f"SARIMAX + Ridge/XGBoost + LSTM, and runs the four agents once. Data mode: <b>{mode}</b>. "
            "It takes a few minutes.")
    days = st.slider("History to fetch (days)", 30, 365, 120, 10, key="boot_days")
    if st.button("Fetch data, train models and run agents", key="boot_btn"):
        with st.spinner("Fetching history, training models, running agents... (a few minutes)"):
            try:
                r = services.action_bootstrap(ctx["rec"], days)
                st.cache_data.clear()
                st.success(f"Done. Agents: {r['agents']}. Training took {r['training_seconds']} s.")
                st.rerun()
            except Exception as exc:
                st.error(f"Set-up failed: {exc}")
                st.caption("If you are in live mode and see network errors, check the 'System Logs' page "
                           "(failed API calls) and your internet access to open-meteo.com.")


def render(ctx: dict) -> None:
    fc, cur, status = ctx["fc"], ctx["cur"], ctx["status"]
    rec = ctx["rec"]
    ui.hero(f"{rec['name']}, {rec.get('country', '')}", "Next-24-hour weather and air-quality intelligence",
            [f"{rec['latitude']:.2f}, {rec['longitude']:.2f}", f"times in {ctx['tz']}",
             "demo data" if status["is_demo"] else "open-meteo data"] + (["AI report: Groq" if status["groq_configured"] else "AI report: template fallback"]))
    st.write("")
    if fc.empty:
        bootstrap_box(ctx)
        return

    alerts = ctx["alerts"]
    if alerts:
        top = max(alerts, key=lambda a: rules.LEVEL_ORDER[a["level"]])
        col = theme.LEVEL_COLORS[top["level"]]
        ui.card(f'<b style="color:{col}">{len(alerts)} active alert(s)</b> - highest: {ui.esc(top["level"]).upper()} '
                f'- {ui.esc(top["headline"])}. See Agent Activity for guidance for the public, sensitive groups and workers.',
                f"border-left:4px solid {col}")
    else:
        ui.card('<b style="color:#34d399">No active alerts</b> - all six metrics are inside their safe thresholds for the next 24 hours.',
                "border-left:4px solid #34d399")
    st.write("")

    c = st.columns(3)
    now_t = cur.get("temperature")
    items = [
        ("Temperature", ui.fmt(fc["temperature"].mean()), "°C", f"range {ui.fmt(fc['temperature'].min())} to {ui.fmt(fc['temperature'].max())} · now {ui.fmt(now_t)}", theme.PINK),
        ("Air quality (AQI)", ui.fmt(fc["aqi"].max(), 0), "peak", f"{rules.aqi_category(fc['aqi'].max())} · mean {ui.fmt(fc['aqi'].mean(), 0)} · now {ui.fmt(cur.get('aqi'), 0)}", theme.aqi_color(fc["aqi"].max())),
        ("Precipitation", ui.fmt(fc["precipitation"].sum()), "mm", f"rain chance up to {fc['rain_probability'].max():.0%}", theme.CYAN),
        ("Humidity", ui.fmt(fc["humidity"].mean(), 0), "%", f"range {ui.fmt(fc['humidity'].min(), 0)} to {ui.fmt(fc['humidity'].max(), 0)} · now {ui.fmt(cur.get('humidity'), 0)}", "#38bdf8"),
        ("UV index", ui.fmt(fc["uv_index"].max()), "peak", f"{rules.uv_category(fc['uv_index'].max())} · now {ui.fmt(cur.get('uv_index'))}", "#fb923c"),
        ("Wind", ui.fmt(fc["wind_speed"].mean()), "m/s", f"max {ui.fmt(fc['wind_speed'].max())} · mostly from {rules.compass(_mean_dir(fc))}", theme.GREEN),
    ]
    for i, it in enumerate(items):
        with c[i % 3]:
            ui.metric_card(*it)
            st.write("")

    left, right = st.columns([3, 2])
    with left:
        import plotly.graph_objects as go
        from dashboard.components import charts
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc["t"], y=fc["temperature"], name="Temperature (°C)", line=dict(color=theme.PINK, width=3, shape="spline")))
        fig.add_trace(go.Scatter(x=fc["t"], y=fc["humidity"], name="Humidity (%)", yaxis="y2", line=dict(color=theme.CYAN, width=2, dash="dot")))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
        st.plotly_chart(charts._base(fig, "Temperature and humidity, next 24 h", 330), width="stretch", theme=None)
    with right:
        rep = ctx["report"]
        if rep:
            head = rep["text"].strip().split("\n")
            title = next((l for l in head if l.strip() and not l.startswith("DEMO DATA")), "Weather report")
            ui.card(f'<div class="m-label">Latest AI weather report · {ui.esc(rep["text_source"])}</div>'
                    f'<div style="font-size:1.08rem;font-weight:600;margin:.4rem 0">{ui.esc(title)}</div>'
                    f'<div class="small-muted">written {ui.esc(rep["ts"])} UTC · open "AI Weather Report" for the full text</div>')
        st.caption("Forecasts are 24 h-ahead predictions from the active model of each metric. "
                   f"Forecast origin (latest data used): {ctx['issued']} UTC.")


def _mean_dir(fc) -> float:
    import numpy as np
    r = np.radians(fc["wind_direction"])
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)

"""3. Air Quality Intelligence."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from agents import rules
from backend import services
from dashboard.components import charts, theme, ui

ADVICE = {
    "Good": "Air quality is satisfactory. Normal outdoor activity is fine for everyone.",
    "Moderate": "Acceptable for most people. Unusually sensitive people should consider shorter outdoor exertion.",
    "Unhealthy for sensitive groups": "Children, older adults and people with lung or heart disease should reduce prolonged outdoor exertion.",
    "Unhealthy": "Everyone may begin to feel effects. Sensitive groups should avoid outdoor exertion; others should limit it.",
    "Very unhealthy": "Health alert. Avoid outdoor exertion; keep windows closed and use an air purifier if you have one.",
    "Hazardous": "Emergency conditions. Stay indoors, avoid all outdoor activity, and wear an N95/FFP2 mask if you must go out.",
}
POLLUTANTS = [("pm2_5", "PM2.5", "µg/m³"), ("pm10", "PM10", "µg/m³"), ("ozone", "Ozone", "µg/m³"),
              ("no2", "NO₂", "µg/m³"), ("so2", "SO₂", "µg/m³"), ("co", "CO", "µg/m³")]


def render(ctx: dict) -> None:
    st.markdown("## Air Quality Intelligence")
    fc, cur = ctx["fc"], ctx["cur"]
    if fc.empty:
        ui.empty_state("No forecast yet. Open Overview to set this city up.")
        return
    peak, mean = float(fc["aqi"].max()), float(fc["aqi"].mean())
    cat = rules.aqi_category(peak)
    a, b = st.columns([2, 3])
    with a:
        st.plotly_chart(charts.aqi_gauge(peak), width="stretch", theme=None)
        ui.card(f'<div class="m-label">Forecast peak category</div><div style="font-size:1.3rem;font-weight:700;color:{theme.aqi_color(peak)}">'
                f'{ui.esc(cat)}</div><div class="small-muted" style="margin-top:.4rem">{ui.esc(ADVICE[cat])}</div>')
    with b:
        st.plotly_chart(charts.aqi_band_chart(fc), width="stretch", theme=None)
    c = st.columns(4)
    with c[0]:
        ui.metric_card("AQI now (observed)", ui.fmt(cur.get("aqi"), 0), "", rules.aqi_category(cur.get("aqi") or 0), theme.aqi_color(cur.get("aqi") or 0))
    with c[1]:
        ui.metric_card("Forecast mean", ui.fmt(mean, 0), "", rules.aqi_category(mean), theme.aqi_color(mean))
    with c[2]:
        t_peak = fc.loc[fc["aqi"].idxmax(), "t"]
        ui.metric_card("Worst hour", t_peak.strftime("%H:%M"), "", t_peak.strftime("%a %d %b"), theme.RED)
    with c[3]:
        best = fc.loc[fc["aqi"].idxmin()]
        ui.metric_card("Best hour", best["t"].strftime("%H:%M"), "", f"AQI {best['aqi']:.0f}", theme.GREEN)

    st.markdown("### Latest observed pollutants")
    cols = st.columns(6)
    for col, (k, label, unit) in zip(cols, POLLUTANTS):
        with col:
            ui.metric_card(label, ui.fmt(cur.get(k), 1), "", unit, theme.VIOLET)

    st.markdown("### AQI history")
    obs = services.observations(ctx["city"]).tail(24 * 14)
    if not obs.empty:
        obs = obs.assign(t=ui.to_tz(obs["ts"], ctx["tz"]))
        fig = go.Figure()
        for lo, hi, col, name in theme.AQI_BANDS[:5]:
            fig.add_hrect(y0=lo, y1=hi, fillcolor=charts._rgba(col, .08), line_width=0)
        fig.add_trace(go.Scatter(x=obs["t"], y=obs["aqi"], line=dict(color=theme.AMBER, width=2), name="AQI"))
        fig.add_trace(go.Scatter(x=obs["t"], y=obs["pm2_5"], line=dict(color=theme.PINK, width=1.5, dash="dot"), name="PM2.5", yaxis="y2"))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="PM2.5"))
        st.plotly_chart(charts._base(fig, "Last 14 days: AQI and PM2.5", 340), width="stretch", theme=None)
    st.markdown("### Scale")
    st.markdown("".join(f'<span class="pill" style="border-color:{c};color:{c}">{lo}-{hi if hi < 500 else "+"} {n}</span>'
                        for lo, hi, c, n in theme.AQI_BANDS), unsafe_allow_html=True)

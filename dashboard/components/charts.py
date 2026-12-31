"""Plotly chart builders (all share the dark glass theme)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.components import theme


def _base(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(**theme.PLOTLY_LAYOUT, title=dict(text=title, font=dict(size=15), x=0, xanchor="left", y=0.97), height=height)
    return fig


def forecast_line(fc: pd.DataFrame, col: str, title: str, unit: str, color: str, x: str = "t",
                  hlines: list[tuple[float, str]] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc[x], y=fc[col], mode="lines+markers", name=title, line=dict(color=color, width=3, shape="spline"),
                             marker=dict(size=6), fill="tozeroy", fillcolor=_rgba(color, .13),
                             hovertemplate="%{x|%a %H:%M}<br><b>%{y:.1f}</b> " + unit + "<extra></extra>"))
    for y, label in hlines or []:
        fig.add_hline(y=y, line=dict(color="rgba(251,191,36,.7)", dash="dot"), annotation_text=label,
                      annotation_font_color="#fbbf24", annotation_position="top left")
    fig.update_yaxes(title=unit)
    return _base(fig, title)


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def aqi_gauge(value: float) -> go.Figure:
    steps = [{"range": [lo, min(hi, 300)], "color": _rgba(c, .55)} for lo, hi, c, _ in theme.AQI_BANDS if lo < 300]
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value,
                                 number=dict(font=dict(size=44, color="#fff")),
                                 gauge=dict(axis=dict(range=[0, 300], tickcolor="#9aa0c8"),
                                            bar=dict(color="#fff", thickness=.22), steps=steps,
                                            bgcolor="rgba(0,0,0,0)", borderwidth=0)))
    return _base(fig, "", 260)


def aqi_band_chart(fc: pd.DataFrame, x: str = "t") -> go.Figure:
    fig = go.Figure()
    for lo, hi, c, name in theme.AQI_BANDS[:5]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=_rgba(c, .10), line_width=0, annotation_text=name if hi <= 300 else "",
                      annotation_position="right", annotation_font=dict(size=9, color=c))
    fig.add_trace(go.Scatter(x=fc[x], y=fc["aqi"], mode="lines+markers", line=dict(color="#fff", width=3, shape="spline"),
                             marker=dict(size=8, color=[theme.aqi_color(v) for v in fc["aqi"]], line=dict(color="#fff", width=1)),
                             name="AQI forecast", hovertemplate="%{x|%a %H:%M}<br>AQI <b>%{y:.0f}</b><extra></extra>"))
    fig.update_yaxes(range=[0, max(160, float(fc["aqi"].max()) * 1.15)], title="US AQI")
    return _base(fig, "AQI over the next 24 hours", 340)


def wind_polar(fc: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatterpolar(r=fc["wind_speed"], theta=fc["wind_direction"], mode="markers",
                                    marker=dict(size=10, color=np.arange(len(fc)), colorscale=[[0, theme.CYAN], [1, theme.PINK]],
                                                showscale=True, colorbar=dict(title="hours ahead", thickness=10)),
                                    text=[t.strftime("%a %H:%M") for t in fc["t"]],
                                    hovertemplate="%{text}<br>%{r:.1f} m/s from %{theta:.0f}°<extra></extra>"))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", angularaxis=dict(direction="clockwise", rotation=90,
                                                                              gridcolor="rgba(255,255,255,.12)"),
                                 radialaxis=dict(gridcolor="rgba(255,255,255,.12)", ticksuffix=" m/s")))
    return _base(fig, "Wind: speed and the direction it blows FROM", 360)


def history_vs_pred(df: pd.DataFrame, title: str, unit: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["ts"], y=df["actual"], name="Actual", line=dict(color=theme.CYAN, width=2.5)))
    fig.add_trace(go.Scatter(x=df["ts"], y=df["predicted"], name="Predicted (24 h ahead)",
                             line=dict(color=theme.PINK, width=2.5, dash="dot")))
    fig.update_yaxes(title=unit)
    return _base(fig, title, 340)


def model_bars(cmp: pd.DataFrame, target: str, split: str) -> go.Figure:
    d = cmp[(cmp["target"] == target) & (cmp["split"] == split)].copy()
    order = {"baseline": 0, "statistical": 1, "classical": 2, "deep_learning": 3}
    d["o"] = d["family"].map(order)
    d = d.sort_values("o")
    colors = ["#64748b" if f == "baseline" else c for f, c in zip(d["family"], [theme.VIOLET, theme.CYAN, theme.PINK, theme.AMBER])]
    fig = go.Figure(go.Bar(x=d["model"], y=d["rmse"], marker_color=colors, text=d["rmse"].round(3), textposition="outside",
                           hovertemplate="%{x}<br>RMSE %{y:.4f}<extra></extra>"))
    base = d[d["family"] == "baseline"]["rmse"]
    if not base.empty:
        fig.add_hline(y=float(base.iloc[0]), line=dict(color="#94a3b8", dash="dash"), annotation_text="naive baseline",
                      annotation_font_color="#94a3b8")
    fig.update_yaxes(title="RMSE (lower is better)")
    return _base(fig, f"{target} - {split} RMSE", 330)


def heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#22d3ee"], [.5, "#14163f"], [1, "#f472b6"]],
                               text=corr.round(2).values, texttemplate="%{text}", hoverongaps=False))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, "Correlation between metrics", 420)


def shap_bar(importance: dict, title: str) -> go.Figure:
    s = pd.Series(importance).sort_values().tail(15)
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker=dict(color=s.values, colorscale=[[0, theme.CYAN], [1, theme.PINK]])))
    fig.update_xaxes(title="mean |SHAP|")
    return _base(fig, title, 460)


def shap_beeswarm(art: dict) -> go.Figure:
    feats = art["beeswarm"]["features"][:10]
    sv, val = np.array(art["beeswarm"]["shap"]), np.array(art["beeswarm"]["values"])
    fig = go.Figure()
    rng = np.random.default_rng(0)
    for i, f in enumerate(feats):
        v = val[:, i]
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        norm = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
        fig.add_trace(go.Scatter(x=sv[:, i], y=np.full(len(v), len(feats) - i) + rng.uniform(-.28, .28, len(v)), mode="markers",
                                 marker=dict(size=5, color=norm, colorscale=[[0, theme.CYAN], [1, theme.PINK]], opacity=.8),
                                 showlegend=False, name=f, text=[f"{f}={x:.2f}" for x in v],
                                 hovertemplate="%{text}<br>SHAP %{x:.3f}<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(feats), 0, -1)), ticktext=feats)
    fig.update_xaxes(title="SHAP value (impact on the forecast)")
    return _base(fig, "Feature effects (blue = low value, pink = high value)", 460)


def drift_lines(df: pd.DataFrame, title: str, thr_label: str) -> go.Figure:
    fig = go.Figure()
    for m, g in df.groupby("metric"):
        fig.add_trace(go.Scatter(x=g["ts"], y=g["score"], mode="lines+markers", name=m))
    if not df.empty:
        fig.add_hline(y=float(df["threshold"].iloc[0]), line=dict(color=theme.RED, dash="dash"), annotation_text=thr_label,
                      annotation_font_color=theme.RED)
    return _base(fig, title, 320)

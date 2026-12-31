"""Small UI building blocks (HTML cards, banners, formatting)."""
from __future__ import annotations

import html
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard.components import theme

TIMEZONES = ["UTC", "Asia/Karachi", "Asia/Kolkata", "Asia/Dubai", "Europe/London", "America/New_York",
             "Asia/Shanghai", "Australia/Sydney"]


def inject_css() -> None:
    st.markdown(theme.CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def to_tz(series: pd.Series, tz: str) -> pd.Series:
    s = pd.to_datetime(series)
    if s.dt.tz is None:
        s = s.dt.tz_localize("UTC")
    return s.dt.tz_convert(ZoneInfo(tz)).dt.tz_localize(None)


def hero(title: str, subtitle: str, pills: list[str] | None = None) -> None:
    ps = "".join(f'<span class="pill">{esc(p)}</span>' for p in (pills or []))
    st.markdown(f'<div class="hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p><div style="margin-top:.7rem">{ps}</div></div>',
                unsafe_allow_html=True)


def metric_card(label: str, value: str, unit: str = "", sub: str = "", accent: str = theme.VIOLET) -> None:
    st.markdown(f'<div class="glass metric" style="--accent:{accent}"><div class="m-label">{esc(label)}</div>'
                f'<div class="m-value">{esc(value)}<span>{esc(unit)}</span></div><div class="m-sub">{esc(sub)}</div></div>',
                unsafe_allow_html=True)


def card(inner_html: str, extra_style: str = "", cls: str = "") -> None:
    st.markdown(f'<div class="glass {cls}" style="{extra_style}">{inner_html}</div>', unsafe_allow_html=True)


def demo_banner(status: dict) -> None:
    if status.get("is_demo"):
        st.markdown('<div class="demo-banner">DEMO MODE - every number in this dashboard comes from a SYNTHETIC data '
                    'generator, not from real weather or air-quality observations. Model scores below describe the '
                    'pipeline test only, never real-world forecasting skill.</div>', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    card(f'<div style="text-align:center;padding:1.4rem 0"><div style="font-size:1.1rem;font-weight:600">'
         f'{esc(message)}</div></div>')


def fmt(v, nd: int = 1, dash: str = "-") -> str:
    try:
        if v is None or pd.isna(v):
            return dash
        return f"{float(v):.{nd}f}"
    except Exception:
        return dash


def status_html(status: str) -> str:
    cls = {"success": "status-ok", "failed": "status-bad", "skipped": "status-skip", "fallback": "status-skip"}.get(status, "")
    return f'<span class="{cls}">{esc(status)}</span>'

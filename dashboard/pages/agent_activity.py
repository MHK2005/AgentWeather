"""6. Agent Activity - alerts, per-agent run status, LLM call statistics."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from backend import services
from dashboard.components import charts, theme, ui

AGENTS = [("forecast", "Forecast Agent", "Loads the active models and writes the 24 h forecast to the ledger"),
          ("alert", "Alert Agent", "Fixed hazard rules + LLM-written guidance (template fallback)"),
          ("drift", "Drift Agent", "Data drift (PSI/KS) and model drift (error ratio); requests retraining"),
          ("report", "Weather Report Agent", "News-style report: daily and after a new alert")]


def render(ctx: dict) -> None:
    st.markdown("## Agent Activity")
    runs = services.agent_runs(ctx["city"], 400)
    agent_runs = runs[runs["kind"].str.startswith("agent:")] if not runs.empty else runs

    cols = st.columns(4)
    for col, (key, name, desc) in zip(cols, AGENTS):
        with col:
            r = agent_runs[agent_runs["kind"] == f"agent:{key}"]
            if r.empty:
                status, when = "never run", "-"
            else:
                status, when = r.iloc[0]["status"], r.iloc[0]["finished_at"]
            ok = int((r["status"] == "success").sum()) if not r.empty else 0
            bad = int((r["status"] == "failed").sum()) if not r.empty else 0
            ui.card(f'<div class="m-label">{ui.esc(name)}</div><div style="font-size:1.2rem;margin:.3rem 0">{ui.status_html(status) if status != "never run" else "never run"}</div>'
                    f'<div class="small-muted">{ui.esc(desc)}</div><div class="small-muted" style="margin-top:.4rem">last: {ui.esc(when)}<br>runs ok {ok} · failed {bad}</div>')

    c1, c2 = st.columns(2)
    if c1.button("Run all four agents now", key="run_agents"):
        with st.spinner("Running the LangGraph workflow..."):
            try:
                out = services.action_run_agents(ctx["rec"])
                st.cache_data.clear()
                c1.success(f"Done: {out['node_status']} · alerts {out['alerts']}")
                if out["errors"]:
                    c1.error(out["errors"])
                st.rerun()
            except Exception as exc:
                c1.error(f"Agent run failed: {exc}")
    c2.caption("The Forecast Agent runs hourly after ingestion, followed by Alert and Drift. The Weather Report Agent runs daily "
               "and after any new or escalated alert.")

    st.markdown("### Active alerts")
    alerts = ctx["alerts"]
    if not alerts:
        ui.empty_state("No active alerts: nothing crosses a hazard threshold in the next 24 hours.")
    for a in sorted(alerts, key=lambda x: -{"watch": 1, "warning": 2, "severe": 3, "extreme": 4}[x["level"]]):
        col = theme.LEVEL_COLORS[a["level"]]
        ui.card(f'<h4><span class="pill" style="border-color:{col};color:{col}">{ui.esc(a["level"]).upper()}</span> {ui.esc(a["headline"])}</h4>'
                f'<div class="small-muted">{ui.esc(a["metric"])} peak {a["value"]} at {ui.esc(a["hazard_time"])} UTC · text by {ui.esc(a["text_source"])}</div>'
                f'<div class="aud"><b>General public:</b> {ui.esc(a["public"])}</div>'
                f'<div class="aud"><b>Sensitive groups:</b> {ui.esc(a["sensitive"])}</div>'
                f'<div class="aud"><b>Outdoor workers:</b> {ui.esc(a["workers"])}</div>', cls="alert-card", extra_style=f"--lvl:{col};margin-bottom:.7rem")

    st.markdown("### LLM calls")
    calls = services.agent_calls(ctx["city"], 1000)
    if calls.empty:
        st.info("No LLM calls recorded yet.")
    else:
        k = st.columns(4)
        total = len(calls)
        for c, (label, st_) in zip(k, [("Successful", "success"), ("Failed", "failed"), ("Skipped (no key)", "skipped"), ("Template fallback", "fallback")]):
            c.metric(label, int((calls["status"] == st_).sum()))
        succ = calls[calls["status"] == "success"]
        a, b = st.columns(2)
        counts = calls.groupby(["agent", "status"]).size().reset_index(name="n")
        fig = go.Figure()
        for s, g in counts.groupby("status"):
            fig.add_trace(go.Bar(x=g["agent"], y=g["n"], name=s))
        fig.update_layout(barmode="stack")
        a.plotly_chart(charts._base(fig, "Calls by agent and status", 300), width="stretch", theme=None)
        if not succ.empty:
            fig = go.Figure(go.Scatter(x=succ["ts"], y=succ["latency_ms"], mode="lines+markers", line=dict(color=theme.CYAN)))
            fig.update_yaxes(title="ms")
            b.plotly_chart(charts._base(fig, "LLM latency (successful calls)", 300), width="stretch", theme=None)
        else:
            b.info("No successful LLM call yet, so no latency to plot.")
        with st.expander("Recent calls (prompt / response)"):
            st.dataframe(calls[["ts", "agent", "provider", "status", "latency_ms", "error", "prompt", "response"]].head(100),
                         width="stretch", hide_index=True)

    st.markdown("### Run history")
    if not agent_runs.empty:
        st.dataframe(agent_runs[["finished_at", "kind", "status", "details"]].head(100), width="stretch", hide_index=True)
    with st.expander("Alert history"):
        st.dataframe(services.alert_history(ctx["city"], 200)[["ts", "metric", "level", "headline", "value", "hazard_time", "text_source"]],
                     width="stretch", hide_index=True)

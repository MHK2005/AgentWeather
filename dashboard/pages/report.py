"""5. AI Weather Report - news-style report written by the Weather Report Agent."""
from __future__ import annotations

import streamlit as st

from backend import services
from dashboard.components import ui


def render(ctx: dict) -> None:
    st.markdown("## AI Weather Report")
    rep = ctx["report"]
    if rep is None:
        ui.empty_state("No report has been written yet.")
    else:
        lines = [l for l in rep["text"].strip().split("\n")]
        ui.card(f'<div class="m-label">{ui.esc(ctx["city"])} · written {ui.esc(rep["ts"])} UTC · trigger: {ui.esc(rep["trigger"])} · '
                f'text by: {ui.esc(rep["text_source"])}</div><div class="report" style="margin-top:.7rem">{ui.esc(chr(10).join(lines))}</div>')
        if rep["text_source"] == "template":
            st.caption("This report came from the deterministic template, not an LLM (no GROQ_API_KEY, or the LLM call failed - see Agent Activity).")
    st.write("")
    if st.button("Generate a fresh report now", key="gen_report"):
        with st.spinner("Running the agent graph..."):
            try:
                out = services.action_run_agents(ctx["rec"], force_report=True)
                st.cache_data.clear()
                st.success(f"Agents finished: {out['node_status']}")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not run the agents: {exc}")
    import pandas as pd
    from database import db
    hist = db.read_sql("SELECT ts, trigger, text_source, data_source, text FROM reports WHERE city=? ORDER BY id DESC LIMIT 30", [ctx["city"]])
    if len(hist) > 1:
        st.markdown("### Earlier reports")
        for _, r in hist.iloc[1:].iterrows():
            with st.expander(f"{r['ts']} UTC · {r['trigger']} · {r['text_source']}"):
                st.text(r["text"])

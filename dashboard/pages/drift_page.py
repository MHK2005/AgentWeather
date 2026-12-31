"""9. Drift Monitoring."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from backend import services
from dashboard.components import charts, theme, ui


def render(ctx: dict) -> None:
    st.markdown("## Drift Monitoring")
    log = services.drift_log(ctx["city"], 3000)
    D = config.DRIFT
    st.caption(f"Data drift: PSI above {D['psi_threshold']} (or a KS test with p<{D['ks_pvalue']} and statistic>0.25) between the last "
               f"{D['live_window_hours']} h of features and the training distribution. Model drift: recent RMSE / validation RMSE above {D['model_error_ratio']}.")
    if log.empty:
        ui.empty_state("No drift checks recorded yet. Run the agents (Agent Activity page) to log the first check.")
        return
    log["ts"] = pd.to_datetime(log["ts"])
    drifted = log[log["drifted"] == 1]
    c = st.columns(4)
    c[0].metric("Checks logged", len(log))
    c[1].metric("Drift events", len(drifted))
    last = log["ts"].max()
    c[2].metric("Last check (UTC)", f"{last:%m-%d %H:%M}")
    latest = log[log["ts"] == last]
    c[3].metric("Drifted in last check", int(latest["drifted"].sum()))
    if int(latest["drifted"].sum()):
        acts = sorted({str(x).split(" | ")[0] for x in latest[latest["drifted"] == 1]["action_taken"].dropna()} - {"none"})
        names = sorted({f"{m}" for m in latest[latest["drifted"] == 1]["metric"]})
        ui.card('<b style="color:#fb7185">Drift detected in the latest check</b> on: ' + ui.esc(", ".join(names))
                + '.<br><span class="small-muted">Action taken: ' + ui.esc("; ".join(acts) or "none") + "</span>",
                "border-left:4px solid #fb7185")
    else:
        ui.card('<b style="color:#34d399">No drift in the latest check.</b>', "border-left:4px solid #34d399")
    st.write("")
    t1, t2, t3 = st.tabs(["Data drift (PSI)", "Model drift (error ratio)", "Event log"])
    with t1:
        d = log[log["drift_type"] == "data_psi"].sort_values("ts")
        if d.empty:
            st.info("No data-drift scores yet.")
        else:
            st.plotly_chart(charts.drift_lines(d, "PSI per monitored column", f"PSI threshold {D['psi_threshold']}"), width="stretch", theme=None)
            last_d = d[d["ts"] == d["ts"].max()].sort_values("score", ascending=False)
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(x=last_d["metric"], y=last_d["score"], marker_color=[theme.RED if x else theme.VIOLET for x in last_d["drifted"]]))
            fig.add_hline(y=D["psi_threshold"], line=dict(color=theme.RED, dash="dash"))
            st.plotly_chart(charts._base(fig, "PSI in the latest check", 300), width="stretch", theme=None)
    with t2:
        d = log[log["drift_type"] == "model_error"].sort_values("ts")
        if d.empty:
            st.info("No model-drift scores yet. They appear once forecasts have been verified against later observations "
                    f"(at least {D['min_error_rows']} rows per metric).")
        else:
            st.plotly_chart(charts.drift_lines(d, "Recent error / validation error", f"ratio threshold {D['model_error_ratio']}"), width="stretch", theme=None)
    with t3:
        only = st.checkbox("Only drift events", value=False, key="drift_only")
        show = (drifted if only else log)[["ts", "metric", "drift_type", "score", "threshold", "drifted", "action_taken"]].round(4)
        st.dataframe(show, width="stretch", hide_index=True)
    st.markdown("### Retraining")
    cooldown = D.get("retrain_cooldown_hours", 12)
    st.caption(f"Mode: DRIFT_AUTO_TRAIN = {__import__('os').getenv('DRIFT_AUTO_TRAIN', 'flag')} (flag = record only, inline = train now, dispatch = GitHub Actions). Cooldown {cooldown} h.")
    if st.button("Retrain models now", key="drift_retrain"):
        with st.spinner("Training... a few minutes"):
            try:
                services.action_train(ctx["city"], "manual_after_drift")
                st.cache_data.clear()
                st.success("Training finished. See Model Performance for what was promoted.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

"""8. SHAP Explainability."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from backend import services
from dashboard.components import charts, theme, ui
from dashboard.pages.model_performance import TARGET_LABEL


def render(ctx: dict) -> None:
    st.markdown("## SHAP Explainability")
    st.caption("SHAP shows how much each input feature pushed the XGBoost forecast up or down. It explains the XGBoost model "
               "of each target, which is one of the candidates in the classical family (not the SARIMAX or LSTM models).")
    targets = [t for t in TARGET_LABEL]
    tgt = st.selectbox("Target", targets, format_func=lambda x: TARGET_LABEL[x], key="shap_target")
    art = services.shap_artifact(ctx["city"], tgt)
    if not art:
        ui.empty_state("No SHAP artifact for this target yet. Train the models first.")
        return
    a, b = st.columns(2)
    a.plotly_chart(charts.shap_bar(art["importance"], f"Global importance - {TARGET_LABEL[tgt]}"), width="stretch", theme=None)
    b.plotly_chart(charts.shap_beeswarm(art), width="stretch", theme=None)
    st.caption(f"Computed on {art['n_rows']} sampled training rows. Base value (average output): {art['expected_value']:.3f}.")
    st.markdown("### Why this forecast? (latest data row)")
    loc = services.shap_latest(ctx["city"], tgt, 10)
    if loc.empty:
        st.info("No local explanation available (no XGBoost artifact or no features).")
    else:
        loc = loc.iloc[::-1]
        fig = go.Figure(go.Bar(x=loc["shap"], y=[f"{f} = {v:.2f}" for f, v in zip(loc["feature"], loc["value"])], orientation="h",
                               marker_color=[theme.PINK if s > 0 else theme.CYAN for s in loc["shap"]]))
        fig.update_xaxes(title="SHAP value (pink raises the forecast, blue lowers it)")
        st.plotly_chart(charts._base(fig, f"Top drivers of the newest {TARGET_LABEL[tgt]} forecast", 400), width="stretch", theme=None)

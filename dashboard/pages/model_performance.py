"""7. Model Performance - baseline vs three model families, registry and promotion history."""
from __future__ import annotations

import streamlit as st

from backend import services
from dashboard.components import charts, ui

TARGET_LABEL = {"aqi": "AQI", "temperature": "Temperature", "precipitation": "Precipitation", "humidity": "Humidity",
                "uv_index": "UV index", "wind_speed": "Wind speed", "wind_dir_sin": "Wind direction (sin)",
                "wind_dir_cos": "Wind direction (cos)", "rain_flag": "Rain (yes/no)"}


def render(ctx: dict) -> None:
    st.markdown("## Model Performance")
    summ = services.training_summary(ctx["city"])
    cmp = services.model_comparison(ctx["city"])
    if cmp.empty:
        ui.empty_state("No models trained yet. Open Overview to set this city up.")
        return
    if ctx["status"]["is_demo"]:
        st.warning("These scores come from SYNTHETIC demo data. They test the pipeline, not real forecasting skill.")
    st.caption(f"Trained {summ.get('trained_at', '?')} UTC on {summ.get('n_rows', '?')} rows · chronological split "
               "70/15/15 with a 24 h embargo between splits · baseline = the value 24 h before the target time.")
    targets = [t for t in TARGET_LABEL if t in set(cmp["target"])]
    t1, t2, t3, t4 = st.tabs(["Model vs baseline", "Metrics table", "Registry", "How a model is chosen"])
    with t1:
        split = st.radio("Split", ["test", "val"], horizontal=True, key="mp_split")
        tgt = st.selectbox("Target", targets, format_func=lambda x: TARGET_LABEL[x], key="mp_target")
        st.plotly_chart(charts.model_bars(cmp, tgt, split), width="stretch", theme=None)
        d = cmp[(cmp["target"] == tgt) & (cmp["split"] == split)][["model", "rmse", "mae", "r2"]].round(4)
        st.dataframe(d, width="stretch", hide_index=True)
        base = cmp[(cmp["target"] == tgt) & (cmp["split"] == split) & (cmp["family"] == "baseline")]["rmse"]
        if not base.empty:
            best = cmp[(cmp["target"] == tgt) & (cmp["split"] == split) & (cmp["family"] != "baseline")].sort_values("rmse").head(1)
            if not best.empty:
                gain = (1 - best["rmse"].iloc[0] / base.iloc[0]) * 100
                (st.success if gain > 0 else st.error)(
                    f"Best model: {best['model'].iloc[0]} - RMSE {gain:+.1f}% vs the naive baseline "
                    f"({'better' if gain > 0 else 'WORSE than naive, do not trust it'}).")
    with t2:
        piv = cmp[cmp["split"] == "test"].pivot_table(index="target", columns="family", values="rmse").round(4)
        st.markdown("**Test RMSE by family** (lower is better)")
        st.dataframe(piv, width="stretch")
        st.markdown("**All metrics**")
        st.dataframe(cmp.round(4), width="stretch", hide_index=True)
        st.download_button("Download metrics CSV", cmp.to_csv(index=False), f"{ctx['city']}_model_metrics.csv", "text/csv")
    with t3:
        reg = services.registry_table(ctx["city"])
        st.caption("A new model is promoted only if its validation RMSE beats the active model on the same current validation rows. "
                   "is_active = 1 means the model currently serves forecasts.")
        cols = [c for c in ["target", "family", "name", "version", "is_active", "val_rmse", "test_rmse", "baseline_val_rmse", "trained_at", "data_source", "note"] if c in reg.columns]
        st.dataframe(reg[cols], width="stretch", hide_index=True)
        c = st.columns(2)
        if c[0].button("Train all models now (manual run)", key="train_btn"):
            with st.spinner("Training SARIMAX, Ridge/XGBoost and LSTM... this takes a few minutes"):
                try:
                    r = services.action_train(ctx["city"], "manual_dashboard")
                    st.cache_data.clear()
                    st.success(f"Training finished in {r['seconds']} s. Promotions: {r.get('promotions', 'see registry')}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
    with t4:
        st.markdown("""
- **Statistical:** SARIMAX (1,0,1)x(1,1,0,24), fitted on the last 45 days of training data and then applied to the trailing 120 hours before each forecast origin.
- **Classical ML:** Ridge regression and XGBoost per target on lag, rolling and time features. The better one on validation is the family candidate. Rain probability uses an XGBoost classifier.
- **Deep learning:** one multi-output LSTM over the last 48 hours (13 channels), standardised with training statistics only.
- **Same rows for everyone:** every model and the baseline are scored on identical evaluation rows.
- **Promotion rule:** best family on validation RMSE, and only promoted if it beats the active model.
""")

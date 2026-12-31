# AgentWeather

Agentic 24-hour multi-metric weather and air-quality forecasting system for **Karachi** built for the **10Pearls SHINE Internship (Cohort 10)** on a serverless stack.

## Metrics Forecasted (24 Hours Ahead)
- Air Quality Index (AQI)
- Temperature (°C)
- Precipitation (mm and rain probability)
- Humidity (%)
- UV Index
- Wind (speed and direction)

## Architecture
- **Ingestion & Feature Pipeline (`src/pipelines/`)**: Fetches OpenWeather, AQICN, and Open-Meteo historical data, normalizes timestamps to UTC (converting to `Asia/Karachi` only for display), applies causal imputation and lag/rolling/cyclical features, and stores rows in Hopsworks Feature Store.
- **Training Pipeline (`src/pipelines/train_pipeline.py`)**: Trains SARIMAX, Random Forest, and LSTM against a 24-hour naive baseline using a time-based split, evaluates RMSE/MAE/R², generates SHAP summaries, and promotes models in Hopsworks Model Registry only when validation error improves.
- **LangGraph Agent Layer (`src/agents/`)**: Orchestrates Forecast, Alert, Weather Report, and Drift agents over shared state with Groq LLM calls, deterministic fallbacks, and Feature Store logging (`forecast_ledger`, `agent_call_log`, `drift_log`).
- **Automation (`.github/workflows/`)**: Runs hourly feature/agent execution, daily model training, and drift-triggered retraining via GitHub Actions secrets.
- **Dashboard (`src/app/dashboard.py`)**: Streamlit UI displaying 24-hour forecasts, news-style weather report, alert activity, EDA/SHAP charts, drift events, and failed LLM calls.

[![Architecture diagram of mhk2005/agentweather](https://gitdiagram.com/mhk2005/agentweather/diagram.png)](https://gitdiagram.com/mhk2005/agentweather?utm_source=readme&utm_medium=picture)

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/mhk2005/agentweather?utm_source=readme&utm_medium=badge)

## GitHub Secrets Required
Configure these in **Settings -> Secrets and variables -> Actions** (and mirror them in your Streamlit Cloud app secrets):
- `OPENWEATHER_API_KEY`
- `AQICN_API_KEY`
- `HOPSWORKS_API_KEY`
- `HOPSWORKS_PROJECT`
- `GROQ_API_KEY`
- `GH_DISPATCH_TOKEN` (fine-grained/classic token with `actions:write` on this repo for drift-triggered retraining)

## Workflows
- **Hourly Feature & Agent Pipeline**: `.github/workflows/feature_hourly.yml`
- **Daily Training Pipeline**: `.github/workflows/train_daily.yml`
- **Drift-Triggered Training**: `.github/workflows/train_on_drift.yml`

## Initial Runbook (GitHub Actions)
1. Push the repo and confirm all secrets above are set.
2. Run **Daily Training Pipeline** (`workflow_dispatch`) or run a one-time backfill via `workflow_dispatch` if your `weather_features` group is empty.
3. Verify `feature_hourly.yml` populates `weather_features`, `forecast_ledger`, `agent_call_log`, and `drift_log` in Hopsworks.
4. Deploy `src/app/dashboard.py` on Streamlit Community Cloud.

## Project Report Notes
Document your final submission report covering:
- Data sources and fusion/alignment rules
- Causal imputation strategy and leakage controls
- Model selection, naive baseline comparisons, and promotion gates
- Issues encountered and fixes (including Python 3.12 dependency pinning and local DNS/Hopsworks checks)
- Agent performance (alert quality, drift thresholds, and LLM fallback/failure rates)
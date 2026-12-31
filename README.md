# AgentWeather

Agentic multi-metric weather and air-quality forecasting. For a chosen city it predicts the next 24 hours of AQI, temperature, precipitation (mm and rain probability), humidity, UV index and wind (speed and direction). Four LangGraph agents (Forecast, Alert, Weather Report, Drift) share one persisted state. A Streamlit dashboard shows forecasts, models, SHAP, drift and every log.

Built for the 10Pearls SHINE Internship (Cohort 10) brief.

## What was tested and what was not

Read this first. It is the honest status.

| Part | Status |
|---|---|
| Data pipeline, imputation, features, targets | Tested (unit tests, demo data) |
| 3 model families + naive baseline, registry promotion rule, SHAP, drift reference | Tested end to end on **synthetic demo data** |
| 4 agents, LangGraph flow, state persistence, logging, failure handling | Tested (demo data, fake LLM client, injected failures) |
| FastAPI backend | Tested (TestClient) |
| Streamlit dashboard, all 10 sections | Smoke-tested with Streamlit AppTest and looked at in a real browser |
| CLI jobs used by CI (`automation/`) | Tested in demo mode |
| **Open-Meteo live calls** | **Only tested against mocked HTTP responses.** The build sandbox could not reach open-meteo.com. Run once on your machine and check the "API failures" tab. |
| **Groq LLM calls** | **Success path tested only with a fake client.** Failure and fallback paths are tested. |
| **GitHub Actions workflows** | **Written, YAML-validated, never run.** Use "Run workflow" once per file. The data-branch script was tested against a local bare repo only. |
| Hopsworks feature-store mirror | Optional adapter, **untested**. SQLite is the real store. |
| Prophet | Not used. SARIMAX is the statistical model. |

Every model score produced while building came from synthetic data. They prove the pipeline runs, not that the forecasts are good. Real scores appear only after you run in `live` mode.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GROQ_API_KEY if you have one (optional)
```

Real data (needs internet access to open-meteo.com):

```bash
python -m automation.ingestion_pipeline --city Karachi        # backfills 180 days, trains once, runs the agents
streamlit run app.py
```

Demo data (no internet, clearly labelled DEMO everywhere):

```bash
AGENTWEATHER_MODE=demo python -m automation.ingestion_pipeline --city Karachi
AGENTWEATHER_MODE=demo streamlit run app.py
```

Or open the dashboard first. A city with no data shows "Set up this city", which runs the same backfill, training and agents from the browser.

Other commands:

```bash
python -m automation.train_pipeline --city Karachi --trigger daily     # retrain (promotes only if better)
uvicorn backend.main:app --reload                                      # REST API, docs at /docs
python -m pytest -q                                                    # 48 tests, about 4 minutes, demo data only
```

Demo and live data never mix. If a city already holds demo rows, a live run refuses to add real rows to it (and the other way round). Use another city name or delete `storage/agentweather.db`.

## Data

Source: [Open-Meteo](https://open-meteo.com), free, no key. Weather archive (ERA5 reanalysis, about 5 days of lag), forecast API with `past_days` for the newest hours, air-quality API (US AQI, PM2.5, PM10, ozone, NO2, SO2, CO, UV) and geocoding for city search.

Important: these "observations" are reanalysis and model values, not station readings. Future hours returned by the forecast API are cut at "now". If an API call fails it is written to `api_failure_log` and the run fails. There is no silent switch to demo data.

### Imputation (documented strategy)

1. Values outside physical limits are set to missing.
2. Everything is put on a continuous hourly grid.
3. Gaps of up to 3 hours: linear interpolation (0 for precipitation, circular interpolation for wind direction).
4. Gaps of 4 to 24 hours: mean of the same hour over the previous 7 days.
5. Longer gaps stay missing and those rows are not used for training.
6. Column `imputed_cols` records which cells were filled, so imputed values can be told apart from observed ones.

### Features and targets

Time features (hour, day of week, day of year as sin/cos), lags (1, 3, 6, 12, 24, 48 h), rolling mean and std (6, 24, 72 h), rate of change, rolling precipitation sums. Targets are the value 24 hours ahead. Wind direction is predicted as sin and cos and turned back into degrees. Rain probability is an XGBoost classifier on "precipitation at t+24 h is at least 0.1 mm".

## Models

| Family | Model |
|---|---|
| Statistical | SARIMAX (1,0,1)x(1,1,0,24), fitted on the last 45 days of training data, parameters frozen, then applied to the trailing 120 h window before each forecast origin |
| Classical ML | Ridge and XGBoost per target; the better on validation is the family candidate |
| Deep learning | One multi-output LSTM, 48 h input window, 13 channels, standardised with training statistics only |
| Baseline | Persistence: the value 24 h before the target time |

Split: chronological 70/15/15 with a 24 h embargo after train and validation so labels cannot leak. Every model and the baseline are scored on identical rows. Metrics: RMSE, MAE, R². Registry: a candidate becomes active only if its validation RMSE beats the active model re-scored on the same current validation rows.

## Agents

One LangGraph graph: `forecast -> alert -> drift -> (report if due) -> end`. The shared state is saved in the `agent_state` table so the next run continues from it. Each node is wrapped, so a failing agent is logged and the others still run.

| Agent | Job | Fallback |
|---|---|---|
| Forecast | Loads active models, writes the next-24 h forecast to an append-only ledger | Logs the failure, other agents continue |
| Alert | Fixed threshold rules (editable in `config.py`) decide *whether* to alert; the LLM only writes the wording for public, sensitive groups and outdoor workers | Template text |
| Weather Report | News-style report: daily, on a new alert, or on demand | Template text |
| Drift | Data drift (PSI above 0.2, or KS p below 0.001 with statistic above 0.25) and model drift (recent RMSE over validation RMSE above 1.5); requests retraining | Every check is logged |

Logs: Forecast Ledger, Agent Call Log (prompt, response, latency, status, including failed and skipped LLM calls), Drift Log. All are tabs on the System Logs page.

## Dashboard sections

Overview, 24-Hour Forecast, Air Quality Intelligence, Weather Analytics (EDA), AI Weather Report, Agent Activity, Model Performance, SHAP Explainability, Drift Monitoring, System Logs. City search, timezone selector. Buttons run real actions (fetch data, train, run agents). A permanent banner appears whenever the data is synthetic.

## Automation (GitHub Actions)

| Workflow | When | What |
|---|---|---|
| `hourly_ingestion.yml` | every hour | ingest, run the 4 agents |
| `daily_training.yml` | daily 02:41 UTC | refresh, retrain, promote if better |
| `train_on_drift.yml` | `repository_dispatch` `drift-detected` | extra training |
| `tests.yml` | push / PR | pytest in demo mode |

State between runs (SQLite DB, models) lives on an orphan branch `agentweather-data`, rewritten as a single commit each time, via `automation/data_branch.sh`.

Setup: repository Settings, Secrets and variables, Actions. Add secret `GROQ_API_KEY` (optional). Add variable `AGENTWEATHER_CITY`. For drift-triggered training add a secret `DISPATCH_TOKEN` (a personal access token that may create repository dispatch events) and set variable `DRIFT_AUTO_TRAIN=dispatch`. Without it the Drift Agent only records the request. No key is stored in the code.

## Deployment

Streamlit Community Cloud, Hugging Face Spaces or Render all work: entry point `app.py`, install `requirements.txt`.

The dashboard reads the SQLite store directly, so it needs the stored data next to it. Easiest options:

1. Let the app build its own store: open the app, use "Set up this city" (takes minutes; free hosts may sleep and lose local files).
2. Pull the data branch at start-up: `git clone --depth 1 -b agentweather-data <repo> storage` before `streamlit run app.py`. The hourly workflow keeps that branch fresh.

Set `GROQ_API_KEY` as a host secret. Never commit `.env`.

## Project layout

```
app.py              Streamlit entry point
backend/            FastAPI app + shared service layer
data/               Open-Meteo clients, imputation, backfill, EDA, demo generator
features/           feature engineering + feature store (SQLite, optional Hopsworks mirror)
models/             SARIMAX, Ridge/XGBoost, LSTM, evaluation, registry, training, predictor
explainability/     SHAP
agents/             rules, LLM wrapper, 4 agents, LangGraph graph
database/           schema and helpers
dashboard/          pages and UI components
automation/         CI entry points + data-branch script
.github/workflows/  CI
tests/              pytest suite
docs/               project report
```

## REST API

`uvicorn backend.main:app` then open `/docs`. GET: `/health`, `/status`, `/cities`, `/cities/search`, `/forecast`, `/alerts`, `/report`, `/models`, `/shap`, drift and log endpoints. POST (`/ingest`, `/train`, `/agents/run`) require header `X-API-Key` when `AGENTWEATHER_API_KEY` is set.

## Known limits

- Reanalysis is not a station network. Forecast skill against real station readings was not measured.
- The first live run is the first time the Open-Meteo parsing meets real responses. Check the API failures tab.
- SARIMAX is evaluated every 6th hour to keep evaluation time bounded.
- Hopsworks has no model-registry backend here; the registry is local.
- The dashboard imports the service layer directly. FastAPI is an extra interface, not a dependency of the dashboard.

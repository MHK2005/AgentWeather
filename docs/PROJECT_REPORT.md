# AgentWeather: project report

## 1. Data sources
Open-Meteo archive (ERA5), forecast (`past_days`), air-quality and geocoding APIs. Free, no key. Wind in m/s, times in UTC. These are reanalysis and model values. A deterministic synthetic generator exists for tests and offline demos; its rows carry `data_source = demo_synthetic` and the dashboard shows a banner.

## 2. Imputation
Physical-limit clipping, hourly grid, interpolation up to 3 h, same-hour 7-day mean for 4 to 24 h, longer gaps left missing and excluded. An `imputed_cols` column keeps an audit trail. See README for details.

## 3. Model choices
SARIMAX for the daily seasonal structure, Ridge and XGBoost on lag/rolling features for non-linear effects, one multi-output LSTM on a 48 h window. The baseline is persistence. Promotion is strictly validation-RMSE based and re-scores the incumbent on the same rows, so a model is never replaced by a worse one.

## 4. Issues found and fixes (during the build)
| Issue | Fix |
|---|---|
| Dynamic DB columns were created as TEXT because dtypes were read after casting to object | Capture dtypes first |
| LSTM input array was read-only under pandas 3 copy-on-write | Explicit writable copy |
| SARIMAX evaluation took 267 s for 8 targets | Evaluate every 6th hour, 120 h window: about 122 s |
| NaN in JSON API responses (R² of constant targets) | `clean()` before serialising |
| 404 for an unknown city surfaced as 502 | Resolve the city outside the try block |
| Dashboard charts and widgets unreadable on the dark theme | Fixed chart theme override, select boxes, tabs, alerts |
| Template alert text repeated "Outdoor workers:" and "WATCH: Watch:" | Removed the duplicated prefixes |

## 5. Agent performance (demo data, 200 days, Karachi)
All four agents succeeded in the full run. Training took 104 s. Alerts raised: one UV watch. LLM calls: none succeeded because no key was configured; 2 skipped with template fallback (this is the designed fallback, not a Groq result). The Drift Agent flagged 10 of 12 checks right after training because the synthetic series has a strong trend (temperature falls from 29 to 11 °C over the sample), so the last week lies outside the training distribution. This is correct detection on exaggerated data, not a tuning result. Retraining was suppressed by the 12 h cooldown.

Model scores (test RMSE, AQI): naive 26.1, SARIMAX 23.1, XGBoost 45.8, LSTM 24.8. XGBoost is worse than the baseline on this synthetic trending series because tree models cannot extrapolate beyond the training range. The registry keeps the best candidate per target. These numbers say nothing about real weather.

## 6. Not verified
Live Open-Meteo parsing against real responses, Groq calls, GitHub Actions runs, Hopsworks mirror. See README status table.

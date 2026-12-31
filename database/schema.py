"""SQLite schema. This is the local development feature store AND the log store.

Tables
------
observations      raw fused observations (one row per city+timestamp)   [raw store]
features          engineered features + 24h-ahead targets               [feature store]
forecast_ledger   every forecast ever made (time, metric, value)        [Forecast Ledger]
agent_call_log    prompt/response/latency/status of every LLM call      [Agent call log]
drift_log         every drift event (time, metric, type, score, ...)    [Drift log]
alerts            alerts written by the Alert Agent
reports           weather reports written by the Weather Report Agent
agent_state       shared LangGraph state persisted between runs
api_failure_log   failed weather / AQI API calls
model_registry    model versions, scores and which one is active
pipeline_runs     ingestion / training / agent runs
"""

TABLES = {
    "observations": """
        CREATE TABLE IF NOT EXISTS observations (
            city TEXT NOT NULL, ts TEXT NOT NULL, data_source TEXT NOT NULL,
            temperature REAL, humidity REAL, precipitation REAL, wind_speed REAL,
            wind_direction REAL, uv_index REAL, aqi REAL, pm2_5 REAL, pm10 REAL,
            ozone REAL, no2 REAL, so2 REAL, co REAL, imputed_cols TEXT,
            PRIMARY KEY (city, ts))""",
    # feature columns are added dynamically by db.upsert_df (schema evolves with feature set)
    "features": """
        CREATE TABLE IF NOT EXISTS features (
            city TEXT NOT NULL, ts TEXT NOT NULL, data_source TEXT NOT NULL,
            PRIMARY KEY (city, ts))""",
    "forecast_ledger": """
        CREATE TABLE IF NOT EXISTS forecast_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, city TEXT NOT NULL,
            issued_at TEXT NOT NULL, target_time TEXT NOT NULL, metric TEXT NOT NULL,
            predicted_value REAL, model_name TEXT, data_source TEXT,
            generated_at TEXT, backfilled INTEGER DEFAULT 0,
            UNIQUE (city, issued_at, target_time, metric))""",
    "agent_call_log": """
        CREATE TABLE IF NOT EXISTS agent_call_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, run_id TEXT, city TEXT,
            agent TEXT NOT NULL, provider TEXT, prompt TEXT, response TEXT,
            latency_ms REAL, status TEXT NOT NULL, error TEXT)""",
    "drift_log": """
        CREATE TABLE IF NOT EXISTS drift_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, run_id TEXT, city TEXT,
            metric TEXT NOT NULL, drift_type TEXT NOT NULL, score REAL, threshold REAL,
            drifted INTEGER NOT NULL, action_taken TEXT)""",
    "alerts": """
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, run_id TEXT, city TEXT,
            metric TEXT NOT NULL, level TEXT NOT NULL, headline TEXT, hazard_time TEXT,
            value REAL, public_text TEXT, sensitive_text TEXT, workers_text TEXT,
            text_source TEXT, data_source TEXT)""",
    "reports": """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, run_id TEXT, city TEXT,
            trigger TEXT, text TEXT, text_source TEXT, data_source TEXT)""",
    "agent_state": """
        CREATE TABLE IF NOT EXISTS agent_state (
            city TEXT NOT NULL, key TEXT NOT NULL, value TEXT, updated_at TEXT,
            PRIMARY KEY (city, key))""",
    "api_failure_log": """
        CREATE TABLE IF NOT EXISTS api_failure_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, city TEXT, api TEXT,
            url TEXT, error TEXT)""",
    "model_registry": """
        CREATE TABLE IF NOT EXISTS model_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT, city TEXT NOT NULL, target TEXT NOT NULL,
            family TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
            path TEXT NOT NULL, val_rmse REAL, val_mae REAL, val_r2 REAL,
            test_rmse REAL, test_mae REAL, test_r2 REAL, baseline_val_rmse REAL,
            baseline_test_rmse REAL, data_source TEXT, trained_at TEXT, n_train INTEGER,
            is_active INTEGER NOT NULL DEFAULT 0, note TEXT)""",
    "pipeline_runs": """
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, kind TEXT NOT NULL, city TEXT,
            started_at TEXT, finished_at TEXT, status TEXT, details TEXT)""",
}

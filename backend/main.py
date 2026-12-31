"""FastAPI backend.   Run:  uvicorn backend.main:app --reload   (docs at /docs)"""
from __future__ import annotations

import config
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import drift, forecast, logs, model_info, pipeline
from database import db

config.setup_logging()
db.init_db()

app = FastAPI(title="AgentWeather API", version="1.0.0",
              description="24 h forecasts for AQI, temperature, precipitation, humidity, UV and wind, "
                          "plus agent alerts, reports, drift and logs.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
for r in (forecast.router, model_info.router, drift.router, logs.router, pipeline.router):
    app.include_router(r)


@app.get("/health")
def health():
    return {"status": "ok", "mode": config.DATA_MODE, "groq_configured": bool(config.GROQ_API_KEY)}

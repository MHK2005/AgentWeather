"""Shared helpers for the API routes."""
from __future__ import annotations

import json
import os

import pandas as pd
from fastapi import Header, HTTPException

from backend import services


def clean(obj):
    """Recursively replace NaN/inf with None so responses are valid JSON."""
    import math
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def df_json(df: pd.DataFrame):
    return json.loads(df.to_json(orient="records", date_format="iso")) if df is not None else []


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """Write endpoints need X-API-Key when AGENTWEATHER_API_KEY is set (always set it when deploying)."""
    expected = os.getenv("AGENTWEATHER_API_KEY", "")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def resolve_city(name: str) -> dict:
    try:
        return services.city_record(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

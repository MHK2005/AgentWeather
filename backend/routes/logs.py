from __future__ import annotations

from fastapi import APIRouter

from backend import services
from backend.routes.common import df_json

router = APIRouter(prefix="/logs", tags=["logs"])


@router.get("/ledger/{city}")
def ledger(city: str, limit: int = 500):
    return df_json(services.ledger(city, limit))


@router.get("/agent-calls/{city}")
def calls(city: str, limit: int = 500, status: str | None = None):
    df = services.agent_calls(city, limit)
    if status:
        df = df[df["status"] == status]
    return df_json(df)


@router.get("/api-failures")
def api_failures(city: str | None = None):
    return df_json(services.api_failures(city))


@router.get("/runs/{city}")
def runs(city: str):
    return df_json(services.agent_runs(city))

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend import services
from backend.routes.common import require_key, resolve_city

router = APIRouter(tags=["pipeline"], dependencies=[Depends(require_key)])


@router.post("/pipeline/ingest/{city}")
def ingest(city: str, hours_back: int = 168):
    rec = resolve_city(city)          # 404 if unknown (kept outside the try so it is not turned into a 502)
    try:
        return services.action_ingest(rec, hours_back)
    except Exception as exc:
        raise HTTPException(502, f"ingestion failed: {exc}")


@router.post("/pipeline/train/{city}")
def train(city: str):
    try:
        s = services.action_train(city, trigger="api")
        return {"seconds": s["seconds"], "promotions": s["promotions"]}
    except Exception as exc:
        raise HTTPException(500, f"training failed: {exc}")


@router.post("/agents/run/{city}")
def run_agents(city: str, force_report: bool = False):
    return services.action_run_agents(resolve_city(city), force_report)

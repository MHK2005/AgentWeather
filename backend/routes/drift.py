from __future__ import annotations

from fastapi import APIRouter

from backend import services
from backend.routes.common import df_json

router = APIRouter(tags=["drift"])


@router.get("/drift/{city}")
def drift(city: str, limit: int = 500):
    return {"events": df_json(services.drift_log(city, limit)), "team_alerts": services.team_alerts(city)}

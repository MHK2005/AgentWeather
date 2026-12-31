from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend import services
from backend.routes.common import clean, df_json

router = APIRouter(tags=["forecast"])


@router.get("/status/{city}")
def status(city: str):
    return services.data_status(city)


@router.get("/cities/search")
def search(q: str = Query("", description="city name")):
    return services.search_city(q)


@router.get("/cities")
def cities():
    return services.known_cities()


@router.get("/forecast/{city}")
def forecast(city: str):
    tbl = services.latest_forecast(city)
    if tbl.empty:
        raise HTTPException(404, "no forecast yet: run the agents (POST /agents/run) after training")
    return {"city": city, "current": clean(services.current_observation(city)), "forecast": df_json(tbl),
            "data_source": services.data_status(city)["data_sources"]}


@router.get("/alerts/{city}")
def alerts(city: str):
    return {"active": clean(services.active_alerts(city)), "history": df_json(services.alert_history(city, 100))}


@router.get("/report/{city}")
def report(city: str):
    r = services.latest_report(city)
    if r is None:
        raise HTTPException(404, "no report yet")
    return clean(r)

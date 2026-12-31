from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend import services
from backend.routes.common import clean, df_json

router = APIRouter(tags=["models"])


@router.get("/models/{city}")
def models(city: str):
    return {"comparison": df_json(services.model_comparison(city)),
            "registry": df_json(services.registry_table(city)),
            "summary": clean(services.training_summary(city))}


@router.get("/shap/{city}/{target}")
def shap(city: str, target: str):
    art = services.shap_artifact(city, target)
    if art is None:
        raise HTTPException(404, "no SHAP artifact: train the models first")
    return clean(art)

"""Fixed hazard rules + plain-language helpers shared by the Alert and Weather Report agents.

The Alert Agent's *detection* is deterministic (these rules). The LLM only writes the wording; if the
LLM is unavailable the template texts below are used, so an alert is never lost.
"""
from __future__ import annotations

import pandas as pd

LEVEL_ORDER = {"watch": 1, "warning": 2, "severe": 3, "extreme": 4}

# metric column in the forecast table -> (threshold key, direction)
RULES = [
    ("aqi", "aqi", "max"),
    ("temperature", "temperature_high", "max"),
    ("temperature", "temperature_low", "min"),
    ("precipitation", "precipitation", "max"),
    ("rain_probability", "rain_probability", "max"),
    ("humidity", "humidity_high", "max"),
    ("humidity", "humidity_low", "min"),
    ("uv_index", "uv_index", "max"),
    ("wind_speed", "wind_speed", "max"),
]
UNITS = {"aqi": "", "temperature": "°C", "precipitation": " mm/h", "rain_probability": "",
         "humidity": "%", "uv_index": "", "wind_speed": " m/s"}


def aqi_category(v: float) -> str:
    for hi, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                     (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= hi:
            return name
    return "Hazardous"


def uv_category(v: float) -> str:
    for hi, name in [(2, "Low"), (5, "Moderate"), (7, "High"), (10, "Very high")]:
        if v <= hi:
            return name
    return "Extreme"


def compass(deg: float) -> str:
    pts = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pts[int((deg % 360) / 22.5 + 0.5) % 16]


def evaluate_rules(table: pd.DataFrame, thresholds: dict) -> list[dict]:
    """table: one row per forecast hour, columns = metric names (aqi, temperature, ...).
    Returns one hazard dict per triggered rule (the highest level reached, at its peak hour)."""
    hazards = []
    for col, key, direction in RULES:
        if col not in table.columns or key not in thresholds or table[col].dropna().empty:
            continue
        s = table[col].astype(float)
        peak_idx = s.idxmax() if direction == "max" else s.idxmin()
        peak = float(s.loc[peak_idx])
        hit = None
        for rule in thresholds[key]:
            if "min" in rule and peak >= rule["min"]:
                hit = rule
            if "max" in rule and peak <= rule["max"]:
                hit = rule
        if hit:
            value = round(peak, 2) if col == "rain_probability" else round(peak, 1)
            hazards.append({"metric": col, "rule": key, "level": hit["level"], "text": hit["text"],
                            "value": value, "hazard_time": str(table.loc[peak_idx, "target_time"])})
    return hazards


def highest_level(hazards: list[dict]) -> str | None:
    if not hazards:
        return None
    return max((h["level"] for h in hazards), key=lambda x: LEVEL_ORDER[x])


# ------------------------------------------------------------------------------ fallback wording
_ADVICE = {
    "aqi": ("Air quality is expected to reach {value:.0f} ({text}). Limit long or strenuous outdoor activity; keep windows closed if you can.",
            "Children, older adults and people with asthma, heart or lung disease should stay indoors and keep rescue medication at hand.",
            "Outdoor workers should take frequent breaks, avoid heavy exertion and wear an N95/FFP2 mask if work outside cannot be moved."),
    "temperature_high": ("Temperatures may reach {value:.0f}°C ({text}). Drink water regularly and avoid the hottest hours of the afternoon.",
                         "Infants, older adults and people with chronic illness are at higher risk of heat illness; check on them often and keep them cool.",
                         "Schedule hard work for early morning or evening, take shade breaks every hour, and drink water before you feel thirsty."),
    "temperature_low": ("Temperatures may fall to {value:.0f}°C ({text}). Dress in warm layers and protect pipes and plants.",
                        "Older adults, infants and people without heating are most at risk; check on neighbours and keep rooms warm.",
                        "Wear insulated, waterproof layers and warm up regularly."),
    "precipitation": ("Rainfall of up to {value:.1f} mm per hour is expected ({text}). Expect slippery roads and possible waterlogging; allow extra travel time.",
                      "People with limited mobility should avoid travelling in the heaviest rain and stay away from flooded areas.",
                      "Outdoor and construction workers: secure equipment, avoid low-lying areas and electrical work in the wet."),
    "rain_probability": ("There is a {value:.0%} chance of rain. Carry an umbrella.",
                         "Plan indoor options for people who are sensitive to damp or cold.",
                         "Keep rain gear available and plan covered tasks."),
    "humidity_high": ("Humidity may reach {value:.0f}% ({text}). It will feel muggy; stay hydrated.",
                      "People with breathing difficulties may find the damp air harder; keep medication nearby.",
                      "heat feels worse in humid air, so rest and drink more often."),
    "humidity_low": ("Humidity may drop to {value:.0f}% ({text}). Use moisturiser and drink more water.",
                     "People with asthma or dry skin conditions may feel irritation; consider a humidifier indoors.",
                     "stay hydrated and protect eyes and skin from dust."),
    "uv_index": ("UV index is expected to reach {value:.0f} ({text}). Use SPF 30+ sunscreen, a hat and sunglasses between late morning and mid-afternoon.",
                 "Children, fair-skinned people and anyone on photosensitising medication should stay in the shade during peak UV.",
                 "wear long sleeves and a wide-brim hat, reapply sunscreen every 2 hours."),
    "wind_speed": ("Winds may reach {value:.0f} m/s ({text}). Secure loose objects outdoors and take care when driving high-sided vehicles.",
                   "People with respiratory conditions should avoid dusty exposed areas; older adults should take care walking.",
                   "avoid work at height, cranes and scaffolding while gusts last."),
}


def fallback_texts(hazard: dict) -> dict:
    pub, sens, work = _ADVICE[hazard["rule"]]
    fmt = {"value": hazard["value"], "text": hazard["text"].lower()}
    return {"public": pub.format(**fmt), "sensitive": sens, "workers": work[:1].upper() + work[1:],
            "headline": f"{hazard['level'].title()}: {hazard['text']}"}

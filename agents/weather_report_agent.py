"""Agent 3 - Weather Report Agent.

Writes ONE news-style report from the 24 h forecast table plus the active alerts. It runs once a day
and whenever the Alert Agent raised a new/escalated alert. The LLM only phrases numbers that we compute
here (`summarise`), so it cannot invent values; a deterministic template is the fallback.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from agents import llm, rules
from database import db

log = logging.getLogger(__name__)
SYSTEM = ("You are a friendly TV weather presenter writing a short news-style report for ordinary people. "
          "Use ONLY the numbers provided. No jargon, no emojis. Plain text, no markdown.")


def summarise(table: pd.DataFrame, alerts: list[dict]) -> dict:
    t = table.copy()
    dirs = np.radians(t["wind_direction"])
    mean_dir = np.degrees(np.arctan2(np.sin(dirs).mean(), np.cos(dirs).mean())) % 360
    peak_uv_row = t.loc[t["uv_index"].idxmax()]
    return {
        "temp_min": round(t["temperature"].min(), 1), "temp_max": round(t["temperature"].max(), 1),
        "humidity_mean": round(t["humidity"].mean()), "rain_total_mm": round(t["precipitation"].sum(), 1),
        "rain_prob_max": round(float(t["rain_probability"].max()), 2),
        "aqi_max": round(t["aqi"].max()), "aqi_mean": round(t["aqi"].mean()),
        "aqi_category": rules.aqi_category(t["aqi"].max()),
        "uv_peak": round(peak_uv_row["uv_index"], 1), "uv_category": rules.uv_category(peak_uv_row["uv_index"]),
        "uv_peak_time_utc": str(peak_uv_row["target_time"]),
        "wind_max": round(t["wind_speed"].max(), 1), "wind_mean": round(t["wind_speed"].mean(), 1),
        "wind_from": rules.compass(mean_dir),
        "window_utc": [str(t["target_time"].iloc[0]), str(t["target_time"].iloc[-1])],
        "alerts": [f"{a['headline']}" for a in alerts],
    }


def template_report(city: str, s: dict, data_source: str) -> str:
    demo = "DEMO DATA (synthetic) - not a real forecast.\n\n" if data_source == "demo_synthetic" else ""
    rain = (f"Rain is likely, with a chance of up to {s['rain_prob_max']:.0%} and about {s['rain_total_mm']} mm in total."
            if s["rain_prob_max"] >= 0.5 else
            f"Rain looks unlikely (highest chance {s['rain_prob_max']:.0%}); about {s['rain_total_mm']} mm in total.")
    alerts = ("Active alerts: " + "; ".join(s["alerts"]) + ".") if s["alerts"] else "No weather or air-quality alerts are active."
    return (f"{demo}{city} weather: {s['temp_min']}°C to {s['temp_max']}°C over the next 24 hours\n\n"
            f"Temperatures will range from {s['temp_min']}°C to {s['temp_max']}°C with average humidity near {s['humidity_mean']}%. {rain}\n\n"
            f"Air quality is expected to peak at {s['aqi_max']} on the US AQI scale ({s['aqi_category'].lower()}), "
            f"averaging {s['aqi_mean']}. The UV index will peak at {s['uv_peak']} ({s['uv_category'].lower()}). "
            f"Winds from the {s['wind_from']} will average {s['wind_mean']} m/s, gusting to around {s['wind_max']} m/s.\n\n{alerts}")


def run(state: dict, trigger: str = "daily") -> dict:
    city = state["city"]["name"]
    table = pd.DataFrame(state.get("forecast_table") or [])
    if table.empty:
        return {}
    alerts = state.get("alerts", [])
    s = summarise(table, alerts)
    data_source = state.get("data_source", "unknown")
    prompt = (f"City: {city}. Write a news-style weather report (headline on the first line, then 3 short "
              f"paragraphs, about 150 words) covering temperature, rain, air quality, UV, wind and any alerts. "
              f"Forecast facts (JSON): {json.dumps(s)}")
    text = llm.call_llm("weather_report_agent", SYSTEM, prompt, city, state.get("run_id", ""), max_tokens=500,
                        temperature=0.5)
    source = "llm"
    if not text:
        text, source = template_report(city, s, data_source), "template"
        llm.mark_fallback("weather_report_agent", city, state.get("run_id", ""), "LLM unavailable")
    elif data_source == "demo_synthetic":
        text = "DEMO DATA (synthetic) - not a real forecast.\n\n" + text
    db.insert_row("reports", {"ts": db.ts_str(db.utcnow()), "run_id": state.get("run_id"), "city": city,
                              "trigger": trigger, "text": text, "text_source": source, "data_source": data_source})
    log.info("Weather Report Agent: report written via %s (trigger=%s)", source, trigger)
    return {"report": {"text": text, "source": source, "trigger": trigger, "summary": s}}

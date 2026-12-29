from src.config import SETTINGS
from src.utils.llm import call_llm


def report_node(state: dict) -> dict:
    if not state.get("run_report", False):
        return state

    forecasts = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    fallback = (
        f"24-Hour {SETTINGS.city_name} Outlook: "
        + ", ".join(f"{k}={v}" for k, v in forecasts.items())
        + (f" | Active alerts: {len(alerts)}." if alerts else " | No active hazard alerts.")
    )
    prompt = (
        f"Write a brief, engaging news-style 24-hour weather and air-quality report for {SETTINGS.city_name}.\n"
        f"Forecasts: {forecasts}\n"
        f"Alerts: {[a['level'] + ' (' + a['metric'] + ')' for a in alerts]}\n"
        "Keep it under 150 words."
    )
    report_text = call_llm("weather_report_agent", prompt, fallback)
    return {**state, "weather_report": report_text}
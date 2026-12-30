from src.config import HAZARD_THRESHOLDS, SETTINGS
from src.utils.llm import call_llm


def alert_node(state: dict) -> dict:
    forecasts = state.get("forecasts", {})
    alerts = []

    for metric, rules in HAZARD_THRESHOLDS.items():
        val = forecasts.get(metric)
        if val is None:
            continue
        for op, threshold, label in rules:
            triggered = (val >= threshold) if op == ">=" else (val <= threshold)
            if triggered:
                fallback = (
                    f"{label} alert for {SETTINGS.city_name}: forecast {metric}={val}. "
                    "General public: limit prolonged exposure. Sensitive groups: stay indoors. "
                    "Outdoor workers: take frequent shaded breaks and hydrate."
                )
                prompt = (
                    f"Write a concise 3-bullet hazard alert for {SETTINGS.city_name} covering "
                    f"(1) general public, (2) sensitive groups, and (3) outdoor workers. "
                    f"Condition: {label} ({metric} forecast = {val}, rule: {op} {threshold})."
                )
                message = call_llm("alert_agent", prompt, fallback)
                alerts.append({
                    "metric": metric,
                    "level": label,
                    "value": val,
                    "threshold": threshold,
                    "message": message,
                })
                break

    return {
        **state,
        "alerts": alerts,
        "run_report": bool(alerts) or state.get("run_report", False),
    }
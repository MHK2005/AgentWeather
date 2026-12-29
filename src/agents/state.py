from typing import TypedDict, Any


class AgentState(TypedDict):
    timestamp_utc: str
    forecasts: dict[str, float]
    alerts: list[dict[str, Any]]
    weather_report: str
    drift_events: list[dict[str, Any]]
    retrain_triggered: bool
    run_report: bool
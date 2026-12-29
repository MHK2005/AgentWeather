from datetime import datetime, timezone
from langgraph.graph import END, StateGraph
from src.agents.alert_agent import alert_node
from src.agents.drift_agent import drift_node
from src.agents.forecast_agent import forecast_node
from src.agents.report_agent import report_node
from src.agents.state import AgentState


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_node)
    graph.add_node("alert", alert_node)
    graph.add_node("drift", drift_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "drift")
    graph.add_edge("drift", "report")
    graph.add_edge("report", END)
    return graph.compile()


def run_agents(daily_report: bool = False) -> AgentState:
    app = build_agent_graph()
    is_daily_hour = datetime.now(timezone.utc).hour == 0
    initial: AgentState = {
        "timestamp_utc": "",
        "forecasts": {},
        "alerts": [],
        "weather_report": "",
        "drift_events": [],
        "retrain_triggered": False,
        "run_report": daily_report or is_daily_hour,
    }
    return app.invoke(initial)


if __name__ == "__main__":
    result = run_agents()
    print(f"Agent run complete. Forecasts: {len(result['forecasts'])}, Alerts: {len(result['alerts'])}")
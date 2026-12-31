"""Agent 2 - Alert Agent.

1. FIXED RULES (agents/rules.py + configurable thresholds) detect hazards in all six metrics.
2. For each hazard an LLM (Groq) writes three short messages: general public, sensitive groups,
   outdoor workers. If the LLM is unavailable, unparsable or returns nonsense, the template text
   from rules.fallback_texts is used - the alert is never dropped.
3. A hazard is "new" if its (metric, rule) was not active in the previous run or its level escalated.
"""
from __future__ import annotations

import json
import logging
import re

import pandas as pd

import config
from agents import llm, rules
from database import db

log = logging.getLogger(__name__)
SYSTEM = ("You write public weather safety alerts. Be calm, specific and brief. "
          "Never invent numbers: use only the values given. Reply with JSON only.")


def _prompt(city: str, hazards: list[dict]) -> str:
    items = [{"id": i, "hazard": h["text"], "metric": h["metric"], "level": h["level"],
              "peak_value": h["value"], "peak_time_utc": h["hazard_time"]} for i, h in enumerate(hazards)]
    return (f"City: {city}. Write one alert per hazard below. For each give: "
            '"headline" (max 10 words), "public" (2 sentences), "sensitive" (1-2 sentences for children, '
            'older adults, pregnant people and people with heart/lung conditions), "workers" (1-2 sentences '
            "for outdoor workers). Output a JSON list of objects with keys id, headline, public, sensitive, "
            f"workers.\nHazards: {json.dumps(items)}")


def _parse(text: str, n: int) -> dict[int, dict] | None:
    try:
        m = re.search(r"\[.*\]", text, re.S)
        data = json.loads(m.group(0) if m else text)
        out = {}
        for d in data:
            if all(isinstance(d.get(k), str) and d[k].strip() for k in ("headline", "public", "sensitive", "workers")):
                out[int(d["id"])] = d
        return out if out else None
    except Exception:
        return None


def run(state: dict) -> dict:
    city = state["city"]["name"]
    table = pd.DataFrame(state.get("forecast_table") or [])
    if table.empty:
        return {"alerts": [], "new_alerts": []}
    hazards = rules.evaluate_rules(table, config.load_thresholds())
    previous = {(a["metric"], a["rule"]): a["level"] for a in state.get("active_alerts", [])}
    texts: dict[int, dict] = {}
    source = "template"
    if hazards:
        reply = llm.call_llm("alert_agent", SYSTEM, _prompt(city, hazards), city, state.get("run_id", ""),
                             max_tokens=900)
        parsed = _parse(reply, len(hazards)) if reply else None
        if parsed:
            texts, source = parsed, "llm"
        elif reply:
            llm.mark_fallback("alert_agent", city, state.get("run_id", ""), "LLM reply was not valid JSON")
        else:
            llm.mark_fallback("alert_agent", city, state.get("run_id", ""), "LLM unavailable")
    alerts, new = [], []
    for i, h in enumerate(hazards):
        t = texts.get(i) or rules.fallback_texts(h)
        a = {**h, "headline": t["headline"], "public": t.get("public"), "sensitive": t.get("sensitive"),
             "workers": t.get("workers"), "text_source": "llm" if i in texts else "template"}
        alerts.append(a)
        old = previous.get((h["metric"], h["rule"]))
        if old is None or rules.LEVEL_ORDER[h["level"]] > rules.LEVEL_ORDER[old]:
            new.append(a)
            db.insert_row("alerts", {
                "ts": db.ts_str(db.utcnow()), "run_id": state.get("run_id"), "city": city,
                "metric": h["metric"], "level": h["level"], "headline": a["headline"],
                "hazard_time": h["hazard_time"], "value": h["value"], "public_text": a["public"],
                "sensitive_text": a["sensitive"], "workers_text": a["workers"],
                "text_source": a["text_source"], "data_source": state.get("data_source")})
    log.info("Alert Agent: %d active hazards (%d new) via %s", len(alerts), len(new), source)
    return {"alerts": alerts, "new_alerts": new}

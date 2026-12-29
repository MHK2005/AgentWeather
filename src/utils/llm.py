import time
import uuid
import pandas as pd
from groq import Groq
from src.config import SETTINGS
from src.utils.time_utils import utc_now_hour
from src.utils.hopsworks_io import upsert_fg


def call_llm(agent_name: str, prompt: str, fallback_text: str) -> str:
    start = time.perf_counter()
    status = "success"
    response_text = fallback_text
    error_msg = ""

    if not SETTINGS.groq_api_key:
        status = "fallback_no_key"
        error_msg = "GROQ_API_KEY not configured"
    else:
        try:
            client = Groq(api_key=SETTINGS.groq_api_key)
            completion = client.chat.completions.create(
                model=SETTINGS.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500,
            )
            response_text = completion.choices[0].message.content.strip()
        except Exception as exc:
            status = "failed"
            error_msg = str(exc)
            response_text = fallback_text

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_row = pd.DataFrame([{
        "call_id": str(uuid.uuid4()),
        "timestamp_utc": utc_now_hour(),
        "agent_name": agent_name,
        "prompt": prompt[:2000],
        "response": response_text[:2000],
        "latency_ms": float(latency_ms),
        "status": status,
        "error": error_msg[:500],
    }])
    try:
        upsert_fg("agent_call_log", log_row, primary_key=["call_id"], event_time="timestamp_utc")
    except Exception:
        pass
    return response_text
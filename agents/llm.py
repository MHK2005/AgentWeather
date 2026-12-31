"""LLM access (Groq) with retries, a fallback signal, and mandatory logging.

EVERY attempt - success, failure, or skipped because no key is configured - is written to
`agent_call_log` (prompt, response, latency, status). Failed calls therefore form the failure log.
Callers must provide their own deterministic fallback when `call_llm` returns None.
"""
from __future__ import annotations

import logging
import os
import time

import config
from database import db

log = logging.getLogger(__name__)
MAX_STORE = 8000


def _client():
    from groq import Groq  # imported lazily so the app still runs if the package is missing
    return Groq(api_key=config.GROQ_API_KEY, timeout=config.HTTP_TIMEOUT)


def _log(agent, city, run_id, provider, prompt, response, latency, status, error=None):
    try:
        db.insert_row("agent_call_log", {
            "ts": db.ts_str(db.utcnow()), "run_id": run_id, "city": city, "agent": agent,
            "provider": provider, "prompt": (prompt or "")[:MAX_STORE],
            "response": (response or "")[:MAX_STORE], "latency_ms": round(latency, 1),
            "status": status, "error": (str(error)[:500] if error else None)})
    except Exception as exc:  # logging must never take the agent down
        log.error("Could not write agent_call_log: %s", exc)


def call_llm(agent: str, system: str, prompt: str, city: str = "", run_id: str = "",
             max_tokens: int = 700, temperature: float = 0.3, client=None, attempts: int = 2) -> str | None:
    """Return the model text, or None (caller then uses its fallback)."""
    full_prompt = f"[system] {system}\n[user] {prompt}"
    if client is None:
        if not config.GROQ_API_KEY:
            _log(agent, city, run_id, "none", full_prompt, "", 0.0, "skipped",
                 "GROQ_API_KEY not set - using template fallback")
            return None
        try:
            client = _client()
        except Exception as exc:
            _log(agent, city, run_id, "groq", full_prompt, "", 0.0, "failed", f"client init: {exc!r}")
            return None
    last_err = None
    for attempt in range(attempts):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=config.GROQ_MODEL, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
            text = (resp.choices[0].message.content or "").strip()
            lat = (time.perf_counter() - t0) * 1000
            if not text:
                raise ValueError("empty LLM response")
            _log(agent, city, run_id, "groq", full_prompt, text, lat, "success")
            return text
        except Exception as exc:
            lat = (time.perf_counter() - t0) * 1000
            last_err = exc
            _log(agent, city, run_id, "groq", full_prompt, "", lat, "failed", repr(exc))
            log.warning("LLM call failed (%s, attempt %d/%d): %s", agent, attempt + 1, attempts, exc)
            time.sleep(0 if os.getenv("AGENTWEATHER_NO_SLEEP") else 0.5 * (attempt + 1))
    return None


def mark_fallback(agent: str, city: str, run_id: str, reason: str) -> None:
    """Record that a template fallback was used instead of the LLM."""
    _log(agent, city, run_id, "fallback", "", "template used", 0.0, "fallback", reason)

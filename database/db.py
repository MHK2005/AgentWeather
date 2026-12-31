"""Thin SQLite helpers: connection, schema creation, DataFrame upserts, JSON state."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd

import config
from database.schema import TABLES

TS_FMT = "%Y-%m-%d %H:%M:%S"


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def ts_str(value) -> str:
    """Normalise anything timestamp-like to 'YYYY-MM-DD HH:MM:SS' (UTC, naive)."""
    return pd.Timestamp(value).strftime(TS_FMT)


def get_conn(path=None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path or config.DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def connect(path=None):
    conn = get_conn(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path=None) -> None:
    with connect(path) as conn:
        for ddl in TABLES.values():
            conn.execute(ddl)


def _sql_type(dtype) -> str:
    return "REAL" if pd.api.types.is_numeric_dtype(dtype) else "TEXT"


def ensure_columns(conn, table: str, dtypes: dict) -> None:
    have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    for col, dtype in dtypes.items():
        if col not in have:
            conn.execute(f'ALTER TABLE {table} ADD COLUMN "{col}" {_sql_type(dtype)}')


def upsert_df(table: str, df: pd.DataFrame, keys: Iterable[str], path=None) -> int:
    """INSERT .. ON CONFLICT DO UPDATE. Creates missing columns so the feature set can evolve."""
    if df is None or df.empty:
        return 0
    keys = list(keys)
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime(TS_FMT)
    dtypes = df.dtypes.to_dict()          # remember real types BEFORE converting to object
    df = df.astype(object).where(pd.notna(df), None)
    cols = list(df.columns)
    with connect(path) as conn:
        for ddl in TABLES.values():
            conn.execute(ddl)
        ensure_columns(conn, table, dtypes)
        col_sql = ", ".join(f'"{c}"' for c in cols)
        ph = ", ".join("?" for _ in cols)
        updates = ", ".join(f'"{c}"=excluded."{c}"' for c in cols if c not in keys)
        key_sql = ", ".join(f'"{k}"' for k in keys)
        sql = f"INSERT INTO {table} ({col_sql}) VALUES ({ph}) ON CONFLICT({key_sql}) DO UPDATE SET {updates}"
        conn.executemany(sql, df.values.tolist())
    return len(df)


def insert_row(table: str, row: dict, path=None) -> int:
    with connect(path) as conn:
        for ddl in TABLES.values():
            conn.execute(ddl)
        cols = ", ".join(f'"{c}"' for c in row)
        ph = ", ".join("?" for _ in row)
        cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({ph})", list(row.values()))
        return cur.lastrowid


def read_sql(sql: str, params: Iterable[Any] = (), path=None) -> pd.DataFrame:
    init_db(path)
    with connect(path) as conn:
        return pd.read_sql_query(sql, conn, params=list(params))


def execute(sql: str, params: Iterable[Any] = (), path=None) -> None:
    init_db(path)
    with connect(path) as conn:
        conn.execute(sql, list(params))


# ---- tiny key/value store used for the shared agent state ("Forecast Ledger" state) -------
def set_state(city: str, key: str, value: Any, path=None) -> None:
    init_db(path)
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO agent_state (city, key, value, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(city, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (city, key, json.dumps(value, default=str), ts_str(utcnow())),
        )


def get_state(city: str, key: str, default=None, path=None):
    init_db(path)
    with connect(path) as conn:
        row = conn.execute("SELECT value FROM agent_state WHERE city=? AND key=?", (city, key)).fetchone()
    return json.loads(row["value"]) if row and row["value"] is not None else default


def log_api_failure(city: str, api: str, url: str, error: str, path=None) -> None:
    # URL is stored without query-string secrets
    insert_row("api_failure_log", {"ts": ts_str(utcnow()), "city": city, "api": api,
                                   "url": url.split("?")[0], "error": str(error)[:500]}, path)

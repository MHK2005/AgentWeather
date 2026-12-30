import json
import time
from pathlib import Path
from typing import Any
import hopsworks
import pandas as pd
from src.config import SETTINGS


def get_project():
    kwargs: dict[str, Any] = {
        "api_key_value": SETTINGS.hopsworks_api_key,
        "project": SETTINGS.hopsworks_project,
    }
    if SETTINGS.hopsworks_host:
        kwargs["host"] = SETTINGS.hopsworks_host
    return hopsworks.login(**kwargs)


def get_fs():
    return get_project().get_feature_store()


def get_mr():
    return get_project().get_model_registry()


DEFAULT_FG_VERSION = 3


def upsert_fg(
    name: str,
    df: pd.DataFrame,
    primary_key: list[str],
    event_time: str = "timestamp_utc",
    version: int = DEFAULT_FG_VERSION,
    retries: int = 3,
):
    fs = get_fs()
    out = df.copy()
    if event_time in out.columns:
        ts = pd.to_datetime(out[event_time], utc=True)
        out[event_time] = ts.dt.as_unit("us") if hasattr(ts.dt, "as_unit") else ts.astype("datetime64[us, UTC]")

    # Avoid Arrow/Delta serialization surprises on all-null object columns
    for col in out.select_dtypes(include=["object"]).columns:
        if col != event_time:
            non_null = out[col].dropna()
            if non_null.empty:
                out[col] = pd.Series([pd.NA] * len(out), index=out.index, dtype="string")
            else:
                converted = pd.to_numeric(out[col], errors="coerce")
                if converted.notna().sum() == non_null.shape[0]:
                    out[col] = converted

    fg = fs.get_or_create_feature_group(
        name=name,
        version=version,
        primary_key=primary_key,
        event_time=event_time,
        description=f"AgentWeather {name} store",
        online_enabled=True,
        stream=True,
    )

    # Align pandas numeric dtypes with existing Hopsworks schema (e.g. int64 -> double)
    if getattr(fg, "features", None):
        for feat in fg.features:
            if feat.name in out.columns and feat.name != event_time:
                ftype = str(getattr(feat, "type", "")).lower()
                if ftype in {"double", "float"} and pd.api.types.is_numeric_dtype(out[feat.name]):
                    out[feat.name] = out[feat.name].astype("float64")

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            fg.insert(
                out,
                write_options={"wait_for_job": False, "start_offline_materialization": True},
            )
            return fg
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(5 * attempt)
    raise last_err


def read_fg(name: str, version: int = DEFAULT_FG_VERSION) -> pd.DataFrame:
    fs = get_fs()
    try:
        fg = fs.get_feature_group(name=name, version=version)
        if fg is None:
            return pd.DataFrame()
        return fg.read()
    except Exception as exc:
        msg = str(exc).lower()
        if (
            "no delta logs" in msg
            or "does not exist" in msg
            or "not found" in msg
            or "flightservererror" in type(exc).__name__.lower()
        ):
            return pd.DataFrame()
        raise


def get_best_model_record(metric: str) -> tuple[Any, dict] | tuple[None, None]:
    mr = get_mr()
    model_name = f"agentweather_{metric}"
    try:
        models = mr.get_models(name=model_name)
        if not models:
            return None, None
        best = min(models, key=lambda m: m.training_metrics.get("val_rmse", float("inf")))
        return best, best.training_metrics
    except Exception:
        return None, None


def register_model(metric: str, local_dir: Path, metrics: dict[str, float]):
    mr = get_mr()
    model = mr.python.create_model(
        name=f"agentweather_{metric}",
        metrics=metrics,
        description=f"Best 24h-ahead model for {metric}",
    )
    model.save(str(local_dir))
    return model


def save_json_artifact(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
"""Shared helpers for the CI entry points (hourly ingestion, training)."""
from __future__ import annotations

import argparse
import json
import os
import sys

import config
from backend import services


def add_city_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--city", default=os.getenv("AGENTWEATHER_CITY", config.DEFAULT_CITY["name"]),
                   help="City name (default: env AGENTWEATHER_CITY or the configured default)")
    p.add_argument("--lat", type=float, default=None, help="Latitude, for a city that is not in the built-in list")
    p.add_argument("--lon", type=float, default=None, help="Longitude, for a city that is not in the built-in list")
    p.add_argument("--country", default="", help="Country label, optional")


def resolve_city(args) -> dict:
    """City record from --lat/--lon, the saved record, or the built-in list. Persists it for later runs."""
    if args.lat is not None and args.lon is not None:
        rec = {"name": args.city, "country": args.country, "latitude": args.lat, "longitude": args.lon}
    else:
        try:
            rec = services.city_record(args.city)
        except KeyError:
            hits = services.search_city(args.city)
            if not hits:
                sys.exit(f"Unknown city {args.city!r}. Pass --lat and --lon.")
            rec = hits[0]
    services.remember_city(rec)
    return rec


def emit(result: dict, path: str | None = None) -> None:
    text = json.dumps(result, indent=2, default=str)
    print(text)
    if path:
        with open(path, "w") as f:
            f.write(text)
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            for k, v in result.items():
                if isinstance(v, (str, int, float, bool)):
                    f.write(f"{k}={v}\n")

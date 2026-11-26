"""Download raw inputs: NYC TLC trip records, taxi zone shapes and hourly weather.

Every download is idempotent: an existing file is never fetched twice.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

TLC_BASE = "https://d37ci6vzurychx.cloudfront.net"
TRIP_URL = TLC_BASE + "/trip-data/{dataset}_tripdata_{month}.parquet"
ZONES_URL = TLC_BASE + "/misc/taxi_zones.zip"
ZONE_LOOKUP_URL = TLC_BASE + "/misc/taxi+_zone_lookup.csv"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ("temperature_2m", "precipitation", "wind_speed_10m")


def _fetch(url: str, dest: Path, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cached %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.rename(dest)
    return dest


def trip_file(raw_dir: Path, dataset: str, month: str) -> Path:
    return raw_dir / f"{dataset}_tripdata_{month}.parquet"


def download_trips(raw_dir: Path, dataset: str, months: list[str]) -> list[Path]:
    return [_fetch(TRIP_URL.format(dataset=dataset, month=m), trip_file(raw_dir, dataset, m)) for m in months]


def download_zones(raw_dir: Path) -> Path:
    archive = _fetch(ZONES_URL, raw_dir / "taxi_zones.zip")
    _fetch(ZONE_LOOKUP_URL, raw_dir / "taxi_zone_lookup.csv")
    out = raw_dir / "taxi_zones"
    if not (out / "taxi_zones.shp").exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)
    return out / "taxi_zones.shp"


def download_weather(raw_dir: Path, start: str, end: str, lat: float, lon: float) -> Path:
    """Hourly weather in local New York time (the same clock TLC timestamps use)."""
    dest = raw_dir / f"weather_{start}_{end}.parquet"
    if dest.exists():
        return dest
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "America/New_York",
    }
    resp = requests.get(WEATHER_URL, params=params, timeout=120)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly).rename(
        columns={
            "time": "ts",
            "temperature_2m": "temp_c",
            "precipitation": "precip_mm",
            "wind_speed_10m": "wind_kmh",
        }
    )
    df["ts"] = pd.to_datetime(df["ts"])
    # DST fall-back repeats one local hour; spring-forward skips one. Keep a regular hourly index.
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full).ffill().rename_axis("ts").reset_index()
    df.to_parquet(dest, index=False)
    return dest


def month_bounds(months: list[str]) -> tuple[str, str]:
    start = pd.Period(min(months), freq="M").start_time
    end = pd.Period(max(months), freq="M").end_time
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

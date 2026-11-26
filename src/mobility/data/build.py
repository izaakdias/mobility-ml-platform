"""Raw TLC files -> validated `trips.parquet`, `zones.parquet`, `weather.parquet`."""

from __future__ import annotations

import json
import logging

import pandas as pd

from mobility.config import Config
from mobility.data import download
from mobility.data.geo import build_zone_table
from mobility.data.validate import clean_trips

log = logging.getLogger(__name__)


def build_dataset(cfg: Config) -> dict:
    dcfg = cfg["data"]
    raw_dir = cfg.raw_dir
    months: list[str] = dcfg["months"]

    download.download_trips(raw_dir, dcfg["dataset"], months)
    shp = download.download_zones(raw_dir)
    start, end = download.month_bounds(months)
    weather_path = download.download_weather(raw_dir, start, end, dcfg["weather_lat"], dcfg["weather_lon"])

    zones = build_zone_table(shp, dcfg["h3_resolution"])
    zones.to_parquet(cfg.processed_dir / "zones.parquet", index=False)

    weather = pd.read_parquet(weather_path)
    weather.to_parquet(cfg.processed_dir / "weather.parquet", index=False)

    parts, reports = [], []
    for month in months:
        path = download.trip_file(raw_dir, dcfg["dataset"], month)
        raw = pd.read_parquet(path)
        clean, report = clean_trips(raw, source=path.name, month=month)
        log.info("%s: kept %s of %s rows", path.name, f"{report.rows_out:,}", f"{report.rows_in:,}")
        parts.append(clean)
        reports.append(report.to_dict())
        del raw

    trips = pd.concat(parts, ignore_index=True).sort_values("pickup_ts").reset_index(drop=True)
    trips.to_parquet(cfg.processed_dir / "trips.parquet", index=False)

    summary = {
        "months": months,
        "rows_in": sum(r["rows_in"] for r in reports),
        "rows_out": len(trips),
        "dropped_by_rule": {
            rule: sum(r["dropped"].get(rule, 0) for r in reports) for rule in reports[0]["dropped"]
        },
        "per_file": reports,
        "zones": len(zones),
        "weather_hours": len(weather),
    }
    summary["kept_pct"] = round(100 * summary["rows_out"] / summary["rows_in"], 2)
    (cfg.processed_dir / "validation_report.json").write_text(json.dumps(summary, indent=2))
    return summary

"""Loading processed tables and building time-based splits."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd

from mobility.config import Config
from mobility.features.common import Calendar, WeatherTable, ZoneTable


@dataclass
class Context:
    zones_frame: pd.DataFrame
    weather_frame: pd.DataFrame
    zones: ZoneTable
    weather: WeatherTable
    calendar: Calendar
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    test_end: pd.Timestamp
    start: pd.Timestamp


def load_context(cfg: Config) -> Context:
    zones = pd.read_parquet(cfg.processed_dir / "zones.parquet")
    weather = pd.read_parquet(cfg.processed_dir / "weather.parquet")
    split = cfg["split"]
    start = pd.Period(min(cfg["data"]["months"]), freq="M").start_time
    years = list(range(start.year - 1, pd.Timestamp(split["test_end"]).year + 2))
    return Context(
        zones_frame=zones,
        weather_frame=weather,
        zones=ZoneTable.from_frame(zones),
        weather=WeatherTable(weather),
        calendar=Calendar(years),
        train_end=pd.Timestamp(split["train_end"]),
        val_end=pd.Timestamp(split["val_end"]),
        test_end=pd.Timestamp(split["test_end"]),
        start=start,
    )


def load_trips(cfg: Config, columns: list[str] | None = None, where: str | None = None) -> pd.DataFrame:
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"  # "do" is an SQL keyword
    path = (cfg.processed_dir / "trips.parquet").as_posix()
    sql = f"SELECT {cols} FROM read_parquet('{path}')"
    if where:
        sql += f" WHERE {where}"
    return duckdb.sql(sql).df()


def split_name(ts: pd.Series, ctx: Context) -> pd.Series:
    return pd.Series(
        pd.cut(
            ts,
            bins=[pd.Timestamp.min, ctx.train_end, ctx.val_end, ctx.test_end],
            labels=["train", "val", "test"],
            right=False,
        ),
        index=ts.index,
    )

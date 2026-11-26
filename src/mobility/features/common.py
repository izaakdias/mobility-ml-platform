"""Lookups shared by every feature set: zones, calendar and weather.

These objects are serialised into each model bundle so the serving process
uses exactly the tables the model was trained with.
"""

from __future__ import annotations

from dataclasses import dataclass

import holidays
import numpy as np
import pandas as pd

AIRPORT_ZONES = (1, 132, 138)  # Newark, JFK, LaGuardia
N_ZONE_IDS = 264  # zone ids are 1..263; index 0 is padding


@dataclass
class ZoneTable:
    borough: np.ndarray  # int, indexed by zone id
    lat: np.ndarray
    lon: np.ndarray
    borough_names: list[str]

    @classmethod
    def from_frame(cls, zones: pd.DataFrame) -> ZoneTable:
        names = sorted(zones["borough"].unique())
        borough = np.zeros(N_ZONE_IDS, dtype=np.int16)
        lat = np.full(N_ZONE_IDS, np.nan)
        lon = np.full(N_ZONE_IDS, np.nan)
        ids = zones["zone_id"].to_numpy()
        borough[ids] = zones["borough"].map({n: i + 1 for i, n in enumerate(names)}).to_numpy()
        lat[ids] = zones["lat"].to_numpy()
        lon[ids] = zones["lon"].to_numpy()
        return cls(borough=borough, lat=lat, lon=lon, borough_names=names)


class Calendar:
    def __init__(self, years: list[int]):
        self._holidays = holidays.country_holidays("US", subdiv="NY", years=years)

    def is_holiday(self, ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        dates = pd.DatetimeIndex(ts).normalize().date
        return np.fromiter((d in self._holidays for d in dates), dtype=np.int8, count=len(dates))


class WeatherTable:
    """Hourly observed weather. In production this would be a weather-API client."""

    COLUMNS = ("temp_c", "precip_mm", "wind_kmh")

    def __init__(self, weather: pd.DataFrame):
        w = weather.set_index("ts").sort_index()
        self._frame = w[list(self.COLUMNS)].astype("float32")
        self._fallback = self._frame.median()

    def at(self, ts: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
        hours = pd.DatetimeIndex(ts).floor("h")
        out = self._frame.reindex(hours)
        return out.fillna(self._fallback).reset_index(drop=True)

    def to_frame(self) -> pd.DataFrame:
        return self._frame.rename_axis("ts").reset_index()


def cyclical(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * values / period
    return np.sin(angle).astype("float32"), np.cos(angle).astype("float32")

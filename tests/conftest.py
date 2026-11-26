"""Small synthetic fixtures shaped like the real tables, so CI never downloads TLC data."""

from __future__ import annotations

import h3

# LightGBM must load before torch; torch then runs single-threaded (mobility/runtime.py).
import lightgbm  # noqa: F401, I001
import numpy as np
import pandas as pd
import pytest

from mobility.features.common import Calendar, WeatherTable, ZoneTable

START = pd.Timestamp("2024-11-01")
DAYS = 14
ZONE_IDS = [1, 4, 132, 161, 230, 236]


@pytest.fixture(scope="session")
def zones_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "zone_id": ZONE_IDS,
            "zone": [
                "Newark Airport",
                "Alphabet City",
                "JFK Airport",
                "Midtown Center",
                "Times Sq",
                "UES North",
            ],
            "borough": ["EWR", "Manhattan", "Queens", "Manhattan", "Manhattan", "Manhattan"],
            "lat": [40.69, 40.72, 40.64, 40.758, 40.759, 40.78],
            "lon": [-74.17, -73.98, -73.78, -73.978, -73.985, -73.95],
            "h3": [
                h3.latlng_to_cell(la, lo, 8)
                for la, lo in (
                    (40.69, -74.17),
                    (40.72, -73.98),
                    (40.64, -73.78),
                    (40.758, -73.978),
                    (40.759, -73.985),
                    (40.78, -73.95),
                )
            ],
        }
    )


@pytest.fixture(scope="session")
def weather_frame() -> pd.DataFrame:
    ts = pd.date_range(START - pd.Timedelta(days=1), periods=(DAYS + 3) * 24, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "ts": ts,
            "temp_c": 10 + 5 * np.sin(np.arange(len(ts)) / 24 * 2 * np.pi),
            "precip_mm": np.clip(rng.normal(0, 1, len(ts)), 0, None),
            "wind_kmh": rng.uniform(0, 20, len(ts)),
        }
    )


@pytest.fixture(scope="session")
def ctx(zones_frame, weather_frame):
    return {
        "zones": ZoneTable.from_frame(zones_frame),
        "weather": WeatherTable(weather_frame),
        "calendar": Calendar([2023, 2024, 2025]),
    }


@pytest.fixture(scope="session")
def trips() -> pd.DataFrame:
    """Clean trips with a daily demand cycle and distance-dependent durations."""
    rng = np.random.default_rng(42)
    hours = pd.date_range(START, periods=DAYS * 24, freq="h")
    rows = []
    for h in hours:
        for z in ZONE_IDS:
            lam = (3 if z in (161, 230) else 1) * (1 + np.sin((h.hour - 6) / 24 * 2 * np.pi)) + 0.2
            n = rng.poisson(lam)
            for _ in range(n):
                do = int(rng.choice(ZONE_IDS))
                pickup = h + pd.Timedelta(seconds=int(rng.integers(0, 3600)))
                dist = float(abs(rng.normal(3 if do != z else 0.8, 1)) + 0.1)
                dur = float(np.clip(dist * 4 + rng.normal(0, 2) + (5 if h.hour in (8, 17) else 0), 1.5, 120))
                rows.append((pickup, z, do, dist, dur))
    df = pd.DataFrame(rows, columns=["pickup_ts", "pu", "do", "trip_distance", "duration_min"])
    df["pickup_ts"] = df["pickup_ts"].astype("datetime64[us]")
    df["dropoff_ts"] = df["pickup_ts"] + pd.to_timedelta(df["duration_min"], unit="min")
    return df.sort_values("pickup_ts").reset_index(drop=True)

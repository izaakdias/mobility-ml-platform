"""ETA features: trip duration from what is known when the trip is requested.

Deliberately excluded: the metered `trip_distance` (only known after the trip).
Instead we use the straight-line distance between zone centroids and the
median metered distance for the origin/destination pair, learned on train only
(a stand-in for a routing engine's distance estimate).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mobility.data.geo import haversine_km
from mobility.features.common import AIRPORT_ZONES, Calendar, WeatherTable, ZoneTable, cyclical

CATEGORICAL = ["pu", "do", "pu_borough", "do_borough"]
CONTINUOUS = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "minute_of_day",
    "is_weekend",
    "is_holiday",
    "is_airport",
    "same_zone",
    "centroid_km",
    "od_median_mi",
    "temp_c",
    "precip_mm",
    "wind_kmh",
]
WEATHER = ["temp_c", "precip_mm", "wind_kmh"]
# Integer time tokens used by the Transformer (embedded, not one-hot).
TIME_TOKENS = ["hour", "dow"]
FEATURES = CATEGORICAL + TIME_TOKENS + CONTINUOUS


@dataclass
class ODStats:
    """Median metered distance per (pu, do) pair, with a borough-pair and global fallback."""

    pair: dict[tuple[int, int], float]
    borough_pair: dict[tuple[int, int], float]
    global_median: float

    @classmethod
    def fit(cls, trips: pd.DataFrame, zones: ZoneTable, min_trips: int = 20) -> ODStats:
        g = trips.groupby(["pu", "do"])["trip_distance"].agg(["median", "size"])
        g = g[g["size"] >= min_trips]
        pair = {(int(a), int(b)): float(m) for (a, b), m in g["median"].items()}
        bp = trips.assign(pb=zones.borough[trips["pu"].to_numpy()], db=zones.borough[trips["do"].to_numpy()])
        bpm = bp.groupby(["pb", "db"])["trip_distance"].median()
        borough_pair = {(int(a), int(b)): float(m) for (a, b), m in bpm.items()}
        return cls(pair=pair, borough_pair=borough_pair, global_median=float(trips["trip_distance"].median()))

    def lookup(self, pu: np.ndarray, do: np.ndarray, pb: np.ndarray, db: np.ndarray) -> np.ndarray:
        out = np.empty(len(pu), dtype=np.float32)
        for i, (a, b, c, d) in enumerate(
            zip(pu.tolist(), do.tolist(), pb.tolist(), db.tolist(), strict=True)
        ):
            v = self.pair.get((a, b))
            if v is None:
                v = self.borough_pair.get((c, d), self.global_median)
            out[i] = v
        return out


def eta_features(
    requests: pd.DataFrame,
    zones: ZoneTable,
    calendar: Calendar,
    weather: WeatherTable,
    od: ODStats,
) -> pd.DataFrame:
    """`requests` needs columns pu, do, pickup_ts. Returns FEATURES (index aligned with input)."""
    pu = requests["pu"].to_numpy().astype(np.int16)
    do = requests["do"].to_numpy().astype(np.int16)
    ts = pd.DatetimeIndex(requests["pickup_ts"])
    hour = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()
    h_sin, h_cos = cyclical(hour + ts.minute.to_numpy() / 60.0, 24)
    d_sin, d_cos = cyclical(dow, 7)
    pb = zones.borough[pu]
    db = zones.borough[do]
    w = weather.at(ts)
    centroid = haversine_km(zones.lat[pu], zones.lon[pu], zones.lat[do], zones.lon[do])

    frame = pd.DataFrame(
        {
            "pu": pu,
            "do": do,
            "pu_borough": pb,
            "do_borough": db,
            "hour": hour.astype(np.int16),
            "dow": dow.astype(np.int16),
            "hour_sin": h_sin,
            "hour_cos": h_cos,
            "dow_sin": d_sin,
            "dow_cos": d_cos,
            "minute_of_day": ((hour * 60 + ts.minute.to_numpy()) / 1440.0).astype("float32"),
            "is_weekend": (dow >= 5).astype("float32"),
            "is_holiday": calendar.is_holiday(ts).astype("float32"),
            "is_airport": (np.isin(pu, AIRPORT_ZONES) | np.isin(do, AIRPORT_ZONES)).astype("float32"),
            "same_zone": (pu == do).astype("float32"),
            "centroid_km": np.nan_to_num(centroid).astype("float32"),
            "od_median_mi": od.lookup(pu, do, pb, db),
            "temp_c": w["temp_c"].to_numpy(),
            "precip_mm": w["precip_mm"].to_numpy(),
            "wind_kmh": w["wind_kmh"].to_numpy(),
        },
        index=requests.index,
    )
    return frame[FEATURES]

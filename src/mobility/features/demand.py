"""Demand features: predict pickups in zone z during hour t+1, using what is known at the end of hour t.

`demand_features` is the ONLY place these features are defined. Training calls
it on the full hourly panel; serving calls it on the last `HISTORY_HOURS` hours
held in Redis. Same function, same code path -> no training/serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mobility.features.common import Calendar, WeatherTable, ZoneTable, cyclical

HISTORY_HOURS = 168  # one week of hourly counts, ending at hour t (inclusive)

FEATURES = [
    "zone_id",
    "borough",
    "count_t",
    "lag_1",
    "lag_2",
    "lag_23",
    "lag_167",
    "mean_3h",
    "mean_24h",
    "mean_168h",
    "std_24h",
    "hour_next",
    "hour_sin",
    "hour_cos",
    "dow_next",
    "dow_sin",
    "dow_cos",
    "is_holiday_next",
    "temp_c",
    "precip_mm",
    "wind_kmh",
]
CATEGORICAL = ["zone_id", "borough"]
# Seasonal-naive forecast for hour t+1 = count at the same hour one week earlier.
SEASONAL_NAIVE = "lag_167"


def hourly_counts(trips: pd.DataFrame, zone_ids: np.ndarray, start: str, end: str) -> pd.DataFrame:
    """Dense hour x zone matrix of pickups (zero-filled)."""
    index = pd.date_range(start, end, freq="h", inclusive="left")
    hours = trips["pickup_ts"].dt.floor("h")
    counts = (
        pd.DataFrame({"ts": hours, "zone_id": trips["pu"]})
        .loc[lambda d: d["zone_id"].isin(zone_ids)]
        .groupby(["ts", "zone_id"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=index, columns=zone_ids, fill_value=0)
    )
    counts.index.name = "ts"
    return counts.astype("float32")


def demand_features(
    counts: pd.DataFrame,
    zones: ZoneTable,
    calendar: Calendar,
    weather: WeatherTable,
    only_last: bool = False,
) -> pd.DataFrame:
    """Features for every (t, zone) with a full week of history.

    `counts`: hour x zone matrix, hourly-regular DatetimeIndex, columns = zone ids.
    Returns a long frame with `ts` (= hour t), FEATURES, and `target` (count at t+1, NaN when unknown).
    """
    if len(counts) < HISTORY_HOURS:
        raise ValueError(f"need at least {HISTORY_HOURS} hours of history, got {len(counts)}")
    values = counts.to_numpy(dtype=np.float64)
    T, Z = values.shape
    first = HISTORY_HOURS - 1
    rows = np.arange(T - 1, T) if only_last else np.arange(first, T)

    csum = np.vstack([np.zeros((1, Z)), np.cumsum(values, axis=0)])
    csum2 = np.vstack([np.zeros((1, Z)), np.cumsum(values**2, axis=0)])

    def window_mean(w: int) -> np.ndarray:
        return (csum[rows + 1] - csum[rows + 1 - w]) / w

    mean_24 = window_mean(24)
    var_24 = (csum2[rows + 1] - csum2[rows + 1 - 24]) / 24 - mean_24**2

    feats: dict[str, np.ndarray] = {
        "count_t": values[rows],
        "lag_1": values[rows - 1],
        "lag_2": values[rows - 2],
        "lag_23": values[rows - 23],
        "lag_167": values[rows - 167],
        "mean_3h": window_mean(3),
        "mean_24h": mean_24,
        "mean_168h": window_mean(168),
        "std_24h": np.sqrt(np.clip(var_24, 0, None)),
    }
    target = np.full((len(rows), Z), np.nan)
    has_next = rows + 1 < T
    target[has_next] = values[rows[has_next] + 1]

    ts = counts.index[rows]
    ts_next = ts + pd.Timedelta(hours=1)
    hour = ts_next.hour.to_numpy()
    dow = ts_next.dayofweek.to_numpy()
    h_sin, h_cos = cyclical(hour, 24)
    d_sin, d_cos = cyclical(dow, 7)
    w = weather.at(ts)  # observed weather at hour t (known at prediction time)
    per_time = {
        "hour_next": hour,
        "hour_sin": h_sin,
        "hour_cos": h_cos,
        "dow_next": dow,
        "dow_sin": d_sin,
        "dow_cos": d_cos,
        "is_holiday_next": calendar.is_holiday(ts_next),
        "temp_c": w["temp_c"].to_numpy(),
        "precip_mm": w["precip_mm"].to_numpy(),
        "wind_kmh": w["wind_kmh"].to_numpy(),
    }

    zone_ids = counts.columns.to_numpy().astype(np.int16)
    n = len(rows)
    out = {
        "ts": np.repeat(ts.to_numpy(), Z),
        "zone_id": np.tile(zone_ids, n),
        "borough": np.tile(zones.borough[zone_ids], n),
    }
    for k, v in feats.items():
        out[k] = v.reshape(-1).astype("float32")
    for k, v in per_time.items():
        out[k] = np.repeat(v, Z)
    out["target"] = target.reshape(-1).astype("float32")
    frame = pd.DataFrame(out)
    return frame[["ts", *FEATURES, "target"]]

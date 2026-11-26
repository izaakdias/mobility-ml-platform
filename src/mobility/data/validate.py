"""Cleaning rules and the data contract for trip records.

Rules run in order and each one records how many rows it removed, so the
validation report explains exactly where the raw data went.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa

MAX_ZONE_ID = 263  # 264 = "Unknown", 265 = "Outside of NYC"
MIN_DURATION_MIN = 1.0
MAX_DURATION_MIN = 180.0
MAX_DISTANCE_MI = 100.0
MAX_SPEED_MPH = 80.0

RAW_COLUMNS = {
    "tpep_pickup_datetime": "pickup_ts",
    "tpep_dropoff_datetime": "dropoff_ts",
    "PULocationID": "pu",
    "DOLocationID": "do",
    "trip_distance": "trip_distance",
}


@dataclass
class ValidationReport:
    source: str
    rows_in: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def rows_out(self) -> int:
        return self.rows_in - sum(self.dropped.values())

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "kept_pct": round(100 * self.rows_out / max(self.rows_in, 1), 2),
            "dropped": self.dropped,
        }


def _rules(month: str | None) -> list[tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    rules: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        (
            "missing_values",
            lambda d: d[["pickup_ts", "dropoff_ts", "pu", "do", "trip_distance"]].notna().all(axis=1),
        ),
    ]
    if month is not None:
        period = pd.Period(month, freq="M")
        rules.append(
            (
                "pickup_outside_file_month",
                lambda d: (d["pickup_ts"] >= period.start_time) & (d["pickup_ts"] <= period.end_time),
            )
        )
    rules += [
        ("unknown_zone", lambda d: d["pu"].between(1, MAX_ZONE_ID) & d["do"].between(1, MAX_ZONE_ID)),
        ("duration_out_of_range", lambda d: d["duration_min"].between(MIN_DURATION_MIN, MAX_DURATION_MIN)),
        (
            "distance_out_of_range",
            lambda d: (d["trip_distance"] > 0) & (d["trip_distance"] < MAX_DISTANCE_MI),
        ),
        ("implausible_speed", lambda d: d["trip_distance"] / (d["duration_min"] / 60) <= MAX_SPEED_MPH),
    ]
    return rules


TRIPS_SCHEMA = pa.DataFrameSchema(
    {
        "pickup_ts": pa.Column("datetime64[us]"),
        "dropoff_ts": pa.Column("datetime64[us]"),
        "pu": pa.Column("int16", pa.Check.in_range(1, MAX_ZONE_ID)),
        "do": pa.Column("int16", pa.Check.in_range(1, MAX_ZONE_ID)),
        "trip_distance": pa.Column("float32", pa.Check.in_range(0, MAX_DISTANCE_MI, include_min=False)),
        "duration_min": pa.Column("float32", pa.Check.in_range(MIN_DURATION_MIN, MAX_DURATION_MIN)),
    },
    checks=[pa.Check(lambda d: d["dropoff_ts"] > d["pickup_ts"], name="dropoff_after_pickup")],
    strict=True,
    coerce=False,
)


def clean_trips(
    raw: pd.DataFrame, source: str, month: str | None = None
) -> tuple[pd.DataFrame, ValidationReport]:
    df = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    for col in ("pickup_ts", "dropoff_ts"):
        df[col] = pd.to_datetime(df[col]).astype("datetime64[us]")
    df["duration_min"] = (df["dropoff_ts"] - df["pickup_ts"]).dt.total_seconds() / 60.0

    report = ValidationReport(source=source, rows_in=len(df))
    for name, rule in _rules(month):
        keep = rule(df).fillna(False).astype(bool)
        report.dropped[name] = int((~keep).sum())
        df = df[keep]

    df = df.astype(
        {"pu": "int16", "do": "int16", "trip_distance": "float32", "duration_min": "float32"}
    ).reset_index(drop=True)
    TRIPS_SCHEMA.validate(df, lazy=True)
    return df, report

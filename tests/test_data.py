import numpy as np
import pandas as pd
import pytest

from mobility.data.geo import haversine_km
from mobility.data.validate import clean_trips


def _raw(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "trip_distance",
        ],
    ).astype({"tpep_pickup_datetime": "datetime64[us]", "tpep_dropoff_datetime": "datetime64[us]"})


def test_cleaning_rules_and_report():
    t = pd.Timestamp("2024-12-10 08:00")
    raw = _raw(
        [
            (t, t + pd.Timedelta(minutes=12), 161, 230, 1.8),  # ok
            (t, t + pd.Timedelta(minutes=12), 264, 230, 1.8),  # unknown zone
            (t, t + pd.Timedelta(seconds=20), 161, 230, 0.1),  # too short
            (t, t + pd.Timedelta(minutes=10), 161, 230, 0.0),  # zero distance
            (t, t + pd.Timedelta(minutes=2), 161, 132, 15.0),  # 450 mph
            (pd.Timestamp("2009-01-01"), pd.Timestamp("2009-01-01 00:10"), 161, 230, 1.0),  # wrong month
        ]
    )
    clean, report = clean_trips(raw, source="test", month="2024-12")
    assert len(clean) == 1
    assert report.rows_in == 6 and report.rows_out == 1
    assert report.dropped == {
        "missing_values": 0,
        "pickup_outside_file_month": 1,
        "unknown_zone": 1,
        "duration_out_of_range": 1,
        "distance_out_of_range": 1,
        "implausible_speed": 1,
    }
    assert clean["duration_min"].iloc[0] == pytest.approx(12.0)
    assert str(clean["pu"].dtype) == "int16"


def test_haversine_known_distance():
    # Times Square -> JFK is roughly 21 km in a straight line
    d = haversine_km(np.array([40.758]), np.array([-73.9855]), np.array([40.6413]), np.array([-73.7781]))
    assert 20 < d[0] < 23

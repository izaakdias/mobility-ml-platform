"""Online feature store on Redis.

Layout
  demand:counts:<zone>   hash   field = hour index (hours since epoch), value = pickups in that hour
  sim:clock              string ISO timestamp of the replay clock (absent in a live system -> wall clock)
  predictions            stream one entry per served demand forecast, read by the monitoring job

Only raw counts live here. Features are computed at request time by the same
`demand_features` function used in training.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")
RETENTION_HOURS = 24 * 10
PREDICTION_STREAM = "predictions"
PREDICTION_STREAM_MAXLEN = 200_000


def hour_index(ts: pd.Timestamp) -> int:
    return int((pd.Timestamp(ts).floor("h") - EPOCH) // pd.Timedelta(hours=1))


def hour_ts(idx: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(hours=idx)


class OnlineStore:
    def __init__(self, redis_client):
        self.r = redis_client

    # ---- writes --------------------------------------------------------------------
    def add_pickups(self, events: Iterable[tuple[int, pd.Timestamp]], weight: int = 1) -> int:
        """Increment hourly counters for (zone, pickup_ts) events in one round trip."""
        agg: dict[tuple[int, int], int] = {}
        for zone, ts in events:
            key = (int(zone), hour_index(ts))
            agg[key] = agg.get(key, 0) + weight
        pipe = self.r.pipeline(transaction=False)
        for (zone, h), n in agg.items():
            pipe.hincrby(f"demand:counts:{zone}", str(h), n)
        pipe.execute()
        return len(agg)

    def load_counts(self, counts: pd.DataFrame) -> None:
        """Bulk-load an hour x zone matrix (used to backfill a week of history)."""
        pipe = self.r.pipeline(transaction=False)
        hours = [str(hour_index(t)) for t in counts.index]
        for zone in counts.columns:
            vals = counts[zone].to_numpy()
            mapping = {h: int(v) for h, v in zip(hours, vals, strict=True) if v}
            if mapping:
                pipe.hset(f"demand:counts:{int(zone)}", mapping=mapping)
        pipe.execute()

    def prune(self, now: pd.Timestamp, zones: Iterable[int]) -> None:
        cutoff = hour_index(now) - RETENTION_HOURS
        pipe = self.r.pipeline(transaction=False)
        for zone in zones:
            key = f"demand:counts:{int(zone)}"
            old = [f for f in self.r.hkeys(key) if int(f) < cutoff]
            if old:
                pipe.hdel(key, *old)
        pipe.execute()

    def set_clock(self, ts: pd.Timestamp) -> None:
        self.r.set("sim:clock", pd.Timestamp(ts).isoformat())

    def clear(self) -> None:
        for key in self.r.scan_iter("demand:counts:*"):
            self.r.delete(key)
        self.r.delete("sim:clock", PREDICTION_STREAM)

    # ---- reads -----------------------------------------------------------------------
    def clock(self) -> pd.Timestamp:
        raw = self.r.get("sim:clock")
        if raw is None:
            return pd.Timestamp.now().floor("s")
        return pd.Timestamp(raw.decode() if isinstance(raw, bytes) else raw)

    def window(self, zone_ids: list[int], end_hour: pd.Timestamp, hours: int) -> pd.DataFrame:
        """Hour x zone counts for the `hours` hours ending at `end_hour` (inclusive)."""
        end = hour_index(end_hour)
        fields = [str(h) for h in range(end - hours + 1, end + 1)]
        pipe = self.r.pipeline(transaction=False)
        for zone in zone_ids:
            pipe.hmget(f"demand:counts:{int(zone)}", fields)
        raw = pipe.execute()
        mat = np.array([[float(v) if v is not None else 0.0 for v in row] for row in raw], dtype=np.float32).T
        index = pd.DatetimeIndex([hour_ts(int(h)) for h in fields], name="ts")
        return pd.DataFrame(mat, index=index, columns=zone_ids)

    def count(self, zone: int, hour: pd.Timestamp) -> float:
        v = self.r.hget(f"demand:counts:{int(zone)}", str(hour_index(hour)))
        return float(v) if v is not None else 0.0

    # ---- prediction log ------------------------------------------------------------
    def log_predictions(self, records: list[dict]) -> None:
        pipe = self.r.pipeline(transaction=False)
        for rec in records:
            pipe.xadd(
                PREDICTION_STREAM, {"data": json.dumps(rec, default=str)}, maxlen=PREDICTION_STREAM_MAXLEN
            )
        pipe.execute()

    def read_predictions(self, last_id: str = "0-0", count: int = 50_000) -> tuple[list[dict], str]:
        entries = self.r.xrange(
            PREDICTION_STREAM, min=f"({last_id}" if last_id != "0-0" else "-", count=count
        )
        out = []
        for entry_id, fields in entries:
            data = fields.get(b"data") or fields.get("data")
            out.append(json.loads(data))
            last_id = entry_id.decode() if isinstance(entry_id, bytes) else entry_id
        return out, last_id

"""Replay real test-period trips as a live event stream.

1. Backfill the week before `start` into Redis (the online store needs 168h of history).
2. Walk through the trips minute by minute at `speed` x real time, incrementing counters.
3. At every hour boundary, move the store clock and (optionally) ask the API for the
   next-hour forecast of every zone, so predictions get logged for monitoring.

`--inject surge` doubles every pickup from the middle of the replay on: a synthetic
demand shock that the monitoring job should flag as drift and degraded accuracy.
"""

from __future__ import annotations

import logging
import os
import random
import time

import pandas as pd
import requests

from mobility.config import Config
from mobility.features.demand import HISTORY_HOURS, hourly_counts
from mobility.serving.online_store import OnlineStore
from mobility.training.data import load_trips

log = logging.getLogger(__name__)


def _redis():
    import redis

    return redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))


def run_simulation(
    cfg: Config,
    start: str | None,
    hours: int,
    speed: float,
    inject: str = "none",
    api: str | None = None,
    store: OnlineStore | None = None,
) -> dict:
    store = store or OnlineStore(_redis())
    start_ts = pd.Timestamp(start or cfg["split"]["val_end"]).floor("h")
    end_ts = start_ts + pd.Timedelta(hours=hours)
    backfill_start = start_ts - pd.Timedelta(hours=HISTORY_HOURS)

    trips = load_trips(
        cfg, ["pickup_ts", "pu", "do"], where=f"pickup_ts >= '{backfill_start}' AND pickup_ts < '{end_ts}'"
    )
    zone_ids = sorted(trips["pu"].unique().astype(int).tolist())

    store.clear()
    history = trips[trips["pickup_ts"] < start_ts]
    store.load_counts(hourly_counts(history, zone_ids, backfill_start, start_ts))
    log.info("backfilled %s trips over %dh for %d zones", f"{len(history):,}", HISTORY_HOURS, len(zone_ids))

    live = trips[trips["pickup_ts"] >= start_ts].sort_values("pickup_ts")
    surge_from = start_ts + pd.Timedelta(hours=hours // 2) if inject == "surge" else None
    minutes = live.groupby(live["pickup_ts"].dt.floor("min"))
    t_wall = time.time()
    current_hour = None
    sent = 0
    for minute, batch in minutes:
        hour = minute.floor("h")
        if hour != current_hour:
            store.set_clock(hour)
            if api and current_hour is not None:
                _poll_api(api, batch)
            current_hour = hour
            log.info("clock %s  events so far %s", hour, f"{sent:,}")
        weight = 2 if surge_from is not None and minute >= surge_from else 1
        store.add_pickups(zip(batch["pu"].to_numpy(), batch["pickup_ts"], strict=True), weight=weight)
        sent += len(batch)
        # pace: simulated seconds elapsed / speed = wall seconds that should have elapsed
        target = (minute - start_ts).total_seconds() / speed
        lag = target - (time.time() - t_wall)
        if lag > 0:
            time.sleep(lag)
    store.set_clock(end_ts)
    if api:
        _poll_api(api, live.tail(50))
    log.info("replay done: %s events, %dh, inject=%s", f"{sent:,}", hours, inject)
    return {"events": sent, "zones": len(zone_ids), "start": str(start_ts), "end": str(end_ts)}


def _poll_api(api: str, recent: pd.DataFrame) -> None:
    try:
        requests.get(f"{api}/v1/demand", params={"top": 300}, timeout=10).raise_for_status()
        for _, row in recent.sample(n=min(5, len(recent)), random_state=random.randint(0, 10_000)).iterrows():
            requests.post(
                f"{api}/v1/eta",
                json={"pickup_zone": int(row["pu"]), "dropoff_zone": int(row["do"])},
                timeout=10,
            )
    except requests.RequestException as exc:
        log.warning("API call failed: %s", exc)

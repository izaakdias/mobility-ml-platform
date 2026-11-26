"""ETA datasets (no model imports here, so torch-only processes never load LightGBM)."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from mobility.config import Config
from mobility.features.eta import ODStats, eta_features
from mobility.training.data import Context, load_context, load_trips

log = logging.getLogger(__name__)
Splits = dict[str, tuple[pd.DataFrame, np.ndarray]]


def prepare_eta_data(cfg: Config) -> tuple[Context, ODStats, Splits]:
    ctx = load_context(cfg)
    trips = load_trips(cfg, ["pickup_ts", "pu", "do", "trip_distance", "duration_min"])
    train = trips[trips["pickup_ts"] < ctx.train_end]
    od = ODStats.fit(train, ctx.zones)  # priors from the full training window, never from val/test

    ecfg = cfg["eta"]
    windows = {
        "train": (train, ecfg["train_sample"]),
        "val": (
            trips[(trips["pickup_ts"] >= ctx.train_end) & (trips["pickup_ts"] < ctx.val_end)],
            ecfg["eval_sample"],
        ),
        "test": (
            trips[(trips["pickup_ts"] >= ctx.val_end) & (trips["pickup_ts"] < ctx.test_end)],
            ecfg["eval_sample"],
        ),
    }
    data: Splits = {}
    for name, (frame, n) in windows.items():
        sample = frame.sample(n=min(n, len(frame)), random_state=7).sort_values("pickup_ts")
        X = eta_features(sample, ctx.zones, ctx.calendar, ctx.weather, od)
        data[name] = (X.reset_index(drop=True), sample["duration_min"].to_numpy(dtype=np.float64))
        log.info("%s: %s trips (from %s)", name, f"{len(sample):,}", f"{len(frame):,}")
    return ctx, od, data


def single_request_latency_ms(model, X: pd.DataFrame, reps: int = 200) -> float:
    model.predict(X.iloc[[0]])  # warm-up
    times = []
    for i in range(reps):
        row = X.iloc[[i % len(X)]]
        t = time.perf_counter()
        model.predict(row)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))

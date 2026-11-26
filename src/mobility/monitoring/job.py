"""Monitoring job: reads the prediction log, computes drift and live accuracy, exports Prometheus metrics.

* Feature drift - PSI/KS of served demand features vs. the validation-window reference
  stored in the model bundle.
* Live accuracy - once an hour has fully passed on the store clock, its actual pickups
  are known, so logged forecasts can be scored (model and seasonal-naive side by side).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from prometheus_client import Gauge, start_http_server

from mobility.config import Config
from mobility.models.bundle import Bundle
from mobility.monitoring.drift import drift_report
from mobility.serving.online_store import OnlineStore
from mobility.training.tracking import resolve_bundle

log = logging.getLogger(__name__)

# Continuous features worth watching (ids and calendar fields are excluded: they shift by design).
MONITORED = [
    "count_t",
    "lag_1",
    "lag_23",
    "lag_167",
    "mean_3h",
    "mean_24h",
    "mean_168h",
    "std_24h",
    "temp_c",
    "precip_mm",
]

PSI = Gauge("mobility_feature_psi", "Population stability index vs. reference", ["model", "feature"])
LIVE_MAE = Gauge("mobility_demand_live_mae", "MAE of scored live forecasts", ["predictor"])
LIVE_WAPE = Gauge("mobility_demand_live_wape", "WAPE of scored live forecasts", ["predictor"])
VAL_MAE = Gauge("mobility_demand_validation_mae", "Validation MAE recorded at training time")
SCORED = Gauge("mobility_demand_scored_predictions", "Live forecasts with known outcome")
WINDOW = Gauge("mobility_monitoring_window_predictions", "Predictions in the current drift window")


class Monitor:
    def __init__(self, store: OnlineStore, bundle: Bundle, window_hours: int = 24):
        self.store = store
        self.bundle = bundle
        # A full day per window: shorter windows see only part of the daily cycle and
        # would flag "drift" every night simply because night-time counts are low.
        self.window = window_hours * len(bundle.meta["zone_ids"])
        self.buffer: list[dict] = []
        self.last_id = "0-0"
        self.val_mae = bundle.meta["metrics"]["val/lightgbm"]["mae"]
        VAL_MAE.set(self.val_mae)

    def step(self) -> dict:
        new, self.last_id = self.store.read_predictions(self.last_id)
        self.buffer.extend(r for r in new if r.get("model") == "demand-forecaster")
        self.buffer = self.buffer[-50_000:]
        report: dict = {"clock": str(self.store.clock()), "n_logged": len(self.buffer)}
        if not self.buffer:
            return report

        # ---- drift on the most recent window ----
        recent = pd.DataFrame([r["features"] for r in self.buffer[-self.window :]])
        WINDOW.set(len(recent))
        drift = drift_report(self.bundle.reference, recent, MONITORED)
        for row in drift.itertuples():
            PSI.labels("demand-forecaster", row.feature).set(row.psi)
        report["drift"] = drift.round(4).to_dict(orient="records")

        # ---- live accuracy for hours that are complete ----
        clock_hour = self.store.clock().floor("h")
        done = [r for r in self.buffer if pd.Timestamp(r["target_hour"]) < clock_hour]
        if done:
            df = pd.DataFrame(
                {
                    "zone_id": [r["zone_id"] for r in done],
                    "hour": [r["target_hour"] for r in done],
                    "pred": [r["prediction"] for r in done],
                    "naive": [r["seasonal_naive"] for r in done],
                }
            ).drop_duplicates(["zone_id", "hour"], keep="last")
            df["actual"] = [
                self.store.count(z, pd.Timestamp(h)) for z, h in zip(df["zone_id"], df["hour"], strict=True)
            ]
            df = df.tail(self.window)
            perf = {}
            for name in ("pred", "naive"):
                err = np.abs(df[name] - df["actual"])
                mae = float(err.mean())
                wape = float(err.sum() / max(df["actual"].sum(), 1))
                label = "model" if name == "pred" else "seasonal_naive"
                LIVE_MAE.labels(label).set(mae)
                LIVE_WAPE.labels(label).set(wape)
                perf[label] = {"mae": round(mae, 3), "wape": round(wape, 4)}
            SCORED.set(len(df))
            report["live"] = perf | {"scored": len(df), "validation_mae": round(self.val_mae, 3)}
            report["live"]["degraded"] = perf["model"]["mae"] > 1.5 * self.val_mae
        return report


def run_monitor(cfg: Config, once: bool, interval: int, port: int) -> None:
    import redis

    store = OnlineStore(redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0")))
    path, _ = resolve_bundle(
        "demand-forecaster",
        os.environ.get("MLFLOW_TRACKING_URI"),
        cfg.artifacts_dir / "bundles",
        Path(tempfile.mkdtemp()),
    )
    monitor = Monitor(store, Bundle.load(path))
    out = cfg.logs_dir / "monitoring_report.json"
    if not once:
        start_http_server(port)
        log.info("monitoring metrics on :%d", port)
    while True:
        report = monitor.step()
        out.write_text(json.dumps(report, indent=2, default=str))
        if "drift" in report:
            top = report["drift"][0]
            log.info(
                "clock %s | top drift %s PSI=%.3f (%s) | live %s",
                report["clock"],
                top["feature"],
                top["psi"],
                top["status"],
                report.get("live"),
            )
        if once:
            print(json.dumps(report, indent=2, default=str))
            return
        time.sleep(interval)

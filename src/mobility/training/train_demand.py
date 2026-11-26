"""Train and evaluate next-hour demand models; register the LightGBM bundle."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from mobility.config import Config
from mobility.features.demand import FEATURES, HISTORY_HOURS, demand_features, hourly_counts
from mobility.models.bundle import Bundle
from mobility.models.demand import LGBMDemand, SeasonalNaive
from mobility.training.data import load_context, load_trips, split_name
from mobility.training.metrics import demand_metrics, interval_metrics
from mobility.training.tracking import log_and_register, write_metrics

log = logging.getLogger(__name__)
MODEL_NAME = "demand-forecaster"


def build_panel(cfg: Config):
    ctx = load_context(cfg)
    trips = load_trips(cfg, ["pickup_ts", "pu"])
    train_mask = trips["pickup_ts"] < ctx.train_end
    per_zone = trips.loc[train_mask, "pu"].value_counts()
    zone_ids = np.sort(per_zone[per_zone >= cfg["demand"]["min_zone_trips"]].index.to_numpy().astype(int))
    counts = hourly_counts(trips, zone_ids, ctx.start, ctx.test_end)
    del trips
    feats = demand_features(counts, ctx.zones, ctx.calendar, ctx.weather)
    feats = feats.dropna(subset=["target"])
    # a row "belongs" to the split of the hour it forecasts (t+1)
    feats["split"] = split_name(feats["ts"] + pd.Timedelta(hours=1), ctx).to_numpy()
    return ctx, counts, zone_ids, feats


def _per_zone_wape(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    g = df.assign(err=np.abs(pred - df["target"].to_numpy())).groupby("zone_id")[["err", "target"]].sum()
    w = (g["err"] / g["target"].clip(lower=1)).to_numpy()
    return {"zone_wape_p50": float(np.median(w)), "zone_wape_p90": float(np.percentile(w, 90))}


def train_demand(cfg: Config) -> dict:
    t0 = time.time()
    ctx, counts, zone_ids, feats = build_panel(cfg)
    parts = {s: feats[feats["split"] == s] for s in ("train", "val", "test")}
    log.info(
        "panel: %d zones, rows train/val/test = %s",
        len(zone_ids),
        {k: len(v) for k, v in parts.items()},
    )

    naive = SeasonalNaive()
    model = LGBMDemand(cfg["demand"]["lgbm"], tuple(cfg["demand"]["quantiles"]))
    model.fit(
        parts["train"], parts["train"]["target"].to_numpy(), parts["val"], parts["val"]["target"].to_numpy()
    )

    metrics: dict[str, float] = {}
    results: dict[str, dict] = {}
    for split in ("val", "test"):
        df = parts[split]
        y = df["target"].to_numpy()
        for m in (naive, model):
            pred = m.predict(df)
            r = demand_metrics(y, pred) | _per_zone_wape(df, pred)
            if m is model:
                lo, hi = model.predict_interval(df)
                r |= interval_metrics(y, lo, hi)
            results[f"{split}/{m.name}"] = r
            for k, v in r.items():
                metrics[f"{split}_{m.name}_{k}"] = v

    # Feature sample from the validation window = reference distribution for drift monitoring.
    reference = parts["val"][FEATURES].sample(n=min(20000, len(parts["val"])), random_state=7)
    meta = {
        "name": MODEL_NAME,
        "kind": "lightgbm_demand",
        "features": FEATURES,
        "history_hours": HISTORY_HOURS,
        "zone_ids": zone_ids.tolist(),
        "best_iteration": model.best_iteration,
        "train_window": [str(ctx.start), str(ctx.train_end)],
        "val_window": [str(ctx.train_end), str(ctx.val_end)],
        "test_window": [str(ctx.val_end), str(ctx.test_end)],
        "metrics": results,
        "feature_importance": model.feature_importance(),
        "config": cfg["name"],
    }
    bundle = Bundle(
        meta=meta,
        model=model,
        zones_frame=ctx.zones_frame,
        weather_frame=ctx.weather_frame,
        reference=reference,
    )
    bundle_dir = bundle.save(cfg.artifacts_dir / "staging" / MODEL_NAME)

    # Per-zone, per-hour test predictions for the README chart.
    test = parts["test"]
    lo, hi = model.predict_interval(test)
    test_pred = test[["ts", "zone_id", "target"]].assign(
        pred=model.predict(test), naive=naive.predict(test), p10=lo, p90=hi
    )
    test_pred.to_parquet(cfg.artifacts_dir / "demand_test_predictions.parquet", index=False)

    reg = log_and_register(
        cfg,
        MODEL_NAME,
        run_name=f"demand-lgbm-{cfg['name']}",
        bundle_dir=bundle_dir,
        params={"demand": cfg["demand"], "n_zones": len(zone_ids), "data": cfg["data"]},
        metrics=metrics,
        gate_metric="val_lightgbm_mae",
        baseline_metric="val_seasonal_naive_mae",
    )
    summary = {
        "results": results,
        "registry": reg,
        "n_zones": len(zone_ids),
        "seconds": round(time.time() - t0, 1),
    }
    write_metrics(cfg, "demand", summary | {"feature_importance": meta["feature_importance"]})
    return summary

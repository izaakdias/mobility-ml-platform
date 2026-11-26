"""Train and compare ETA models; register the best one behind the promotion gate.

The Transformer is trained by `torch_worker` in a child process (see mobility/runtime.py
for why LightGBM and multi-threaded torch cannot share a process).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from mobility.config import Config
from mobility.features.eta import FEATURES
from mobility.models.bundle import Bundle
from mobility.models.eta_baseline import GlobalMedian, HistoricalMedian
from mobility.models.eta_lgbm import LGBMETA
from mobility.training.eta_data import prepare_eta_data, single_request_latency_ms
from mobility.training.metrics import eta_metrics
from mobility.training.tracking import log_and_register, write_metrics

log = logging.getLogger(__name__)
MODEL_NAME = "eta-model"


def _train_transformer_subprocess(cfg: Config, data, n_boroughs: int):
    job = cfg.artifacts_dir / "tmp" / "eta_transformer_job"
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True)
    for split, (X, y) in data.items():
        X.to_parquet(job / f"X_{split}.parquet", index=False)
        np.save(job / f"y_{split}.npy", y)
    (job / "config.json").write_text(
        json.dumps({"transformer": cfg["eta"]["transformer"], "n_boroughs": n_boroughs})
    )
    subprocess.run([sys.executable, "-m", "mobility.training.torch_worker", str(job)], check=True)
    result = json.loads((job / "result.json").read_text())
    return job, result, np.load(job / "pred_val.npy"), np.load(job / "pred_test.npy")


def train_eta(cfg: Config) -> dict:
    t0 = time.time()
    ctx, od, data = prepare_eta_data(cfg)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data["train"], data["val"], data["test"]

    models = {
        "global_median": GlobalMedian().fit(X_tr, y_tr),
        "historical_od_median": HistoricalMedian().fit(X_tr, y_tr),
    }
    t = time.time()
    models["lightgbm"] = LGBMETA(cfg["eta"]["lgbm"]).fit(X_tr, y_tr, X_va, y_va)
    fit_seconds = {"lightgbm": time.time() - t}
    latency = {"lightgbm": single_request_latency_ms(models["lightgbm"], X_te)}

    preds = {name: (m.predict(X_va), m.predict(X_te)) for name, m in models.items()}

    job, tr_result, tr_val, tr_test = _train_transformer_subprocess(cfg, data, len(ctx.zones.borough_names))
    preds["transformer"] = (tr_val, tr_test)
    fit_seconds["transformer"] = tr_result["fit_seconds"]
    latency["transformer"] = tr_result["latency_p50_ms"]

    results, metrics = {}, {}
    for name, (pv, pt) in preds.items():
        for split, y, p in (("val", y_va, pv), ("test", y_te, pt)):
            r = eta_metrics(y, p)
            results[f"{split}/{name}"] = r
            metrics.update({f"{split}_{name}_{k}": v for k, v in r.items()})
    for name in ("lightgbm", "transformer"):
        metrics[f"latency_p50_ms_{name}"] = latency[name]
        metrics[f"fit_seconds_{name}"] = fit_seconds[name]

    best = min(("lightgbm", "transformer"), key=lambda n: results[f"val/{n}"]["mae"])
    metrics["val_candidate_mae"] = results[f"val/{best}"]["mae"]
    log.info("best on validation: %s", best)

    if best == "transformer":
        import torch  # LightGBM is already loaded -> runtime.configure_torch() keeps torch single-threaded

        from mobility.models.eta_transformer import TransformerETA

        served = TransformerETA.from_state(torch.load(job / "model.pt", weights_only=False))
    else:
        served = models["lightgbm"]

    meta = {
        "name": MODEL_NAME,
        "kind": best,
        "features": FEATURES,
        "train_window": [str(ctx.start), str(ctx.train_end)],
        "val_window": [str(ctx.train_end), str(ctx.val_end)],
        "test_window": [str(ctx.val_end), str(ctx.test_end)],
        "metrics": results,
        "latency_p50_ms": latency,
        "fit_seconds": fit_seconds,
        "transformer_params": tr_result["n_parameters"],
        "transformer_history": tr_result["history"],
        "config": cfg["name"],
    }
    bundle = Bundle(
        meta=meta,
        model=served,
        zones_frame=ctx.zones_frame,
        weather_frame=ctx.weather_frame,
        reference=X_va.sample(n=min(20000, len(X_va)), random_state=7),
        od_stats=od,
    )
    bundle_dir = bundle.save(cfg.artifacts_dir / "staging" / MODEL_NAME)

    buckets = pd.cut(y_te, [0, 5, 10, 20, 40, 180], labels=["<5", "5-10", "10-20", "20-40", "40+"])
    by_bucket = {}
    for name in ("historical_od_median", "lightgbm", "transformer"):
        err = pd.Series(np.abs(preds[name][1] - y_te))
        by_bucket[name] = {
            str(b): round(float(v), 3) for b, v in err.groupby(buckets, observed=True).mean().items()
        }

    reg = log_and_register(
        cfg,
        MODEL_NAME,
        run_name=f"eta-{best}-{cfg['name']}",
        bundle_dir=bundle_dir,
        params={"eta": cfg["eta"], "selected": best, "data": cfg["data"]},
        metrics=metrics,
        gate_metric="val_candidate_mae",
        baseline_metric="val_historical_od_median_mae",
    )
    shutil.rmtree(job, ignore_errors=True)
    summary = {
        "selected": best,
        "results": results,
        "latency_p50_ms": latency,
        "fit_seconds": fit_seconds,
        "test_mae_by_duration_bucket": by_bucket,
        "transformer_params": tr_result["n_parameters"],
        "transformer_history": tr_result["history"],
        "registry": reg,
        "seconds": round(time.time() - t0, 1),
    }
    write_metrics(cfg, "eta", summary)
    return summary

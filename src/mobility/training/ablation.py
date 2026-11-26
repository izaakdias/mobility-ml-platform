"""Ablation study for the ETA Transformer: which parts actually earn their keep?"""

from __future__ import annotations

import dataclasses
import logging
import time

import mlflow

from mobility.config import Config
from mobility.models.eta_transformer import TransformerConfig, TransformerETA
from mobility.training.eta_data import prepare_eta_data  # no LightGBM in this process: torch gets all threads
from mobility.training.metrics import eta_metrics
from mobility.training.tracking import write_metrics

log = logging.getLogger(__name__)

VARIANTS = {
    "full": {},
    "no_zone_embeddings": {"use_zone_embeddings": False},
    "no_weather": {"use_weather": False},
    "one_layer": {"n_layers": 1},
    "no_attention_mlp": {"use_attention": False},
}


def run_ablation(cfg: Config, epochs: int | None = None, train_sample: int | None = None) -> dict:
    _, _, data = prepare_eta_data(cfg)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = data["train"], data["val"], data["test"]
    if train_sample and train_sample < len(X_tr):
        # Same subsample for every variant, so differences come from the architecture only.
        idx = X_tr.sample(n=train_sample, random_state=11).index
        X_tr, y_tr = X_tr.loc[idx].reset_index(drop=True), y_tr[idx]
    base = TransformerConfig(**cfg["eta"]["transformer"])
    if epochs:
        base = dataclasses.replace(base, epochs=epochs)

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment"] + "-ablation")
    results = {}
    for name, overrides in VARIANTS.items():
        tcfg = dataclasses.replace(base, **overrides)
        t = time.time()
        model = TransformerETA(tcfg, n_boroughs=int(X_tr["pu_borough"].max())).fit(X_tr, y_tr, X_va, y_va)
        seconds = time.time() - t
        r = {
            "val_mae": eta_metrics(y_va, model.predict(X_va))["mae"],
            "test_mae": eta_metrics(y_te, model.predict(X_te))["mae"],
            "test_p90_abs_err": eta_metrics(y_te, model.predict(X_te))["p90_abs_err"],
            "params": model.n_parameters(),
            "fit_seconds": round(seconds, 1),
        }
        results[name] = r
        with mlflow.start_run(run_name=f"ablation-{name}"):
            mlflow.log_params({k: str(v) for k, v in dataclasses.asdict(tcfg).items()})
            mlflow.log_metrics({k: float(v) for k, v in r.items()})
        log.info("%s: %s", name, r)

    full = results["full"]["test_mae"]
    for r in results.values():
        r["delta_vs_full_pct"] = round(100 * (r["test_mae"] - full) / full, 2)
    write_metrics(cfg, "ablation", {"epochs": base.epochs, "train_rows": len(X_tr), "results": results})
    return results

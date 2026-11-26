"""Train the ETA Transformer in a process that never loads LightGBM (full OpenMP threads).

    python -m mobility.training.torch_worker <job_dir>

job_dir in:  X_train.parquet y_train.npy X_val.parquet y_val.npy X_test.parquet y_test.npy config.json
job_dir out: model.pt pred_val.npy pred_test.npy result.json
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def run(job: Path) -> None:
    import torch

    from mobility.models.eta_transformer import TransformerConfig, TransformerETA
    from mobility.training.eta_data import single_request_latency_ms

    spec = json.loads((job / "config.json").read_text())
    X = {s: pd.read_parquet(job / f"X_{s}.parquet") for s in ("train", "val", "test")}
    y = {s: np.load(job / f"y_{s}.npy") for s in ("train", "val", "test")}

    t = time.time()
    model = TransformerETA(TransformerConfig(**spec["transformer"]), n_boroughs=spec["n_boroughs"])
    model.fit(X["train"], y["train"], X["val"], y["val"])
    fit_seconds = time.time() - t

    np.save(job / "pred_val.npy", model.predict(X["val"]))
    np.save(job / "pred_test.npy", model.predict(X["test"]))
    torch.save(model.state(), job / "model.pt")
    torch.set_num_threads(1)  # measure latency the way the API serves it
    latency = single_request_latency_ms(model, X["test"])
    (job / "result.json").write_text(
        json.dumps(
            {
                "fit_seconds": fit_seconds,
                "latency_p50_ms": latency,
                "n_parameters": model.n_parameters(),
                "history": model.history,
            }
        )
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(Path(sys.argv[1]))

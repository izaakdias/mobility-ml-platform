"""Evaluation metrics, named the same way in MLflow, reports and dashboards."""

from __future__ import annotations

import numpy as np


def demand_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        # weighted absolute percentage error: robust to the many zero-demand hours
        "wape": float(np.sum(np.abs(err)) / max(np.sum(np.abs(y)), 1e-9)),
        "bias": float(np.mean(err)),
    }


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    return {
        "coverage_80": float(np.mean((y >= lo) & (y <= hi))),
        "mean_width_80": float(np.mean(hi - lo)),
    }


def eta_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(pred - y)
    return {
        "mae": float(abs_err.mean()),
        "mape": float(np.mean(abs_err / np.maximum(y, 1.0))),
        "p50_abs_err": float(np.percentile(abs_err, 50)),
        "p90_abs_err": float(np.percentile(abs_err, 90)),
        "bias": float(np.mean(pred - y)),
    }

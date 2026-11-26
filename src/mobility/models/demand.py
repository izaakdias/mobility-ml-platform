"""Demand models: seasonal-naive baseline and LightGBM with a calibrated prediction band."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from mobility.features.demand import CATEGORICAL, FEATURES, SEASONAL_NAIVE


class SeasonalNaive:
    name = "seasonal_naive"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[SEASONAL_NAIVE].to_numpy(dtype=np.float64)


class LGBMDemand:
    """Poisson point forecast + an 80% band from binned conformal calibration.

    Band: pred + r_q * sqrt(pred + 1), where r_q are empirical quantiles of the Pearson-style
    residual (y - pred) / sqrt(pred + 1) on the validation window, computed separately for each
    decile of the predicted value. (Separate LightGBM quantile models were tried first: their
    gradients carry no magnitude, so the upper band saturated at busy hours. See ADR 0001.)
    """

    name = "lightgbm"
    N_BINS = 10

    def __init__(self, params: dict, quantiles: tuple[float, float] = (0.1, 0.9)):
        self.params = dict(params)
        self.quantiles = tuple(quantiles)
        self.point: lgb.Booster | None = None
        self.best_iteration: int | None = None
        self.bin_edges: np.ndarray | None = None
        self.residual_q: np.ndarray | None = None  # shape (n_bins, 2)

    def _ds(self, X: pd.DataFrame, y: np.ndarray, ref: lgb.Dataset | None = None) -> lgb.Dataset:
        return lgb.Dataset(
            X[FEATURES], label=y, categorical_feature=CATEGORICAL, reference=ref, free_raw_data=False
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> LGBMDemand:
        p = dict(self.params)
        n_estimators = p.pop("n_estimators")
        early = p.pop("early_stopping_rounds")
        base = {**p, "verbosity": -1, "seed": 7, "num_threads": 0}
        train = self._ds(X, y)
        val = self._ds(X_val, y_val, ref=train)
        self.point = lgb.train(
            base,
            train,
            num_boost_round=n_estimators,
            valid_sets=[val],
            callbacks=[lgb.early_stopping(early, verbose=False)],
        )
        self.best_iteration = self.point.best_iteration
        self.calibrate(X_val, y_val)
        return self

    def calibrate(self, X: pd.DataFrame, y: np.ndarray) -> None:
        pred = self.predict(X)
        resid = (np.asarray(y) - pred) / np.sqrt(pred + 1.0)
        edges = np.unique(np.quantile(pred, np.linspace(0, 1, self.N_BINS + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        bins = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, len(edges) - 2)
        q = np.zeros((len(edges) - 1, 2))
        for b in range(len(edges) - 1):
            r = resid[bins == b]
            q[b] = np.quantile(r, self.quantiles) if len(r) else np.quantile(resid, self.quantiles)
        self.bin_edges, self.residual_q = edges, q

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.point.predict(X[FEATURES], num_iteration=self.best_iteration)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        pred = self.predict(X)
        bins = np.clip(np.searchsorted(self.bin_edges, pred, side="right") - 1, 0, len(self.residual_q) - 1)
        scale = np.sqrt(pred + 1.0)
        lo = pred + self.residual_q[bins, 0] * scale
        hi = pred + self.residual_q[bins, 1] * scale
        return np.clip(np.minimum(lo, pred), 0, None), np.maximum(hi, pred)

    def feature_importance(self) -> dict[str, float]:
        gain = self.point.feature_importance("gain")
        total = gain.sum() or 1.0
        return {f: float(g / total) for f, g in sorted(zip(FEATURES, gain, strict=True), key=lambda t: -t[1])}

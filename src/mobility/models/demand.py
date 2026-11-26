"""Demand models: seasonal-naive baseline and LightGBM with quantile bands."""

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
    """Poisson point forecast + two quantile models for an 80% prediction band."""

    name = "lightgbm"

    def __init__(self, params: dict, quantiles: tuple[float, float] = (0.1, 0.9)):
        self.params = dict(params)
        self.quantiles = tuple(quantiles)
        self.point: lgb.Booster | None = None
        self.bands: dict[float, lgb.Booster] = {}
        self.best_iteration: int | None = None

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
        for q in self.quantiles:
            qp = {**base, "objective": "quantile", "alpha": q}
            self.bands[q] = lgb.train(qp, train, num_boost_round=max(self.best_iteration, 50))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.point.predict(X[FEATURES], num_iteration=self.best_iteration)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = (self.bands[q].predict(X[FEATURES]) for q in self.quantiles)
        mean = self.predict(X)
        lo, hi = np.minimum(lo, mean), np.maximum(hi, mean)  # quantile models can cross the mean
        return np.clip(lo, 0, None), hi

    def feature_importance(self) -> dict[str, float]:
        gain = self.point.feature_importance("gain")
        total = gain.sum() or 1.0
        return {f: float(g / total) for f, g in sorted(zip(FEATURES, gain, strict=True), key=lambda t: -t[1])}

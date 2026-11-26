"""Gradient-boosted ETA model: the strong tabular baseline the Transformer has to beat."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from mobility.features.eta import CATEGORICAL, FEATURES


class LGBMETA:
    name = "lightgbm"

    def __init__(self, params: dict):
        self.params = dict(params)
        self.booster: lgb.Booster | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray) -> LGBMETA:
        p = dict(self.params)
        n_estimators = p.pop("n_estimators")
        early = p.pop("early_stopping_rounds")
        train = lgb.Dataset(X[FEATURES], label=y, categorical_feature=CATEGORICAL, free_raw_data=False)
        val = lgb.Dataset(X_val[FEATURES], label=y_val, categorical_feature=CATEGORICAL, reference=train)
        self.booster = lgb.train(
            {**p, "verbosity": -1, "seed": 7, "num_threads": 0, "max_cat_to_onehot": 4, "cat_smooth": 10},
            train,
            num_boost_round=n_estimators,
            valid_sets=[val],
            callbacks=[lgb.early_stopping(early, verbose=False)],
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(
            self.booster.predict(X[FEATURES], num_iteration=self.booster.best_iteration), 1.0, None
        )

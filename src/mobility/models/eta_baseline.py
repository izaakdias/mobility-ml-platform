"""ETA baselines: global median and historical median by origin/destination/time bucket."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOUR_BUCKETS = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5])
# night | morning peak | midday | afternoon peak | evening | late evening


class GlobalMedian:
    name = "global_median"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> GlobalMedian:
        self.value = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value)


class HistoricalMedian:
    """Median duration per (pu, do, weekday/weekend, hour bucket), backing off to coarser keys."""

    name = "historical_od_median"

    def __init__(self, min_trips: int = 10):
        self.min_trips = min_trips

    @staticmethod
    def _keys(X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "pu": X["pu"].to_numpy(),
                "do": X["do"].to_numpy(),
                "pb": X["pu_borough"].to_numpy(),
                "db": X["do_borough"].to_numpy(),
                "wk": (X["dow"].to_numpy() >= 5).astype(np.int8),
                "hb": HOUR_BUCKETS[X["hour"].to_numpy()],
            }
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> HistoricalMedian:
        k = self._keys(X).assign(y=y)
        self.levels = []
        for cols in (["pu", "do", "wk", "hb"], ["pu", "do"], ["pb", "db", "hb"], ["pb", "db"]):
            g = k.groupby(cols)["y"].agg(["median", "size"])
            g = g[g["size"] >= self.min_trips]["median"].rename("pred")
            self.levels.append((cols, g))
        self.global_value = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        k = self._keys(X)
        pred = np.full(len(k), np.nan)
        for cols, table in self.levels:
            missing = np.isnan(pred)
            if not missing.any():
                break
            joined = k.loc[missing, cols].merge(table, left_on=cols, right_index=True, how="left")["pred"]
            pred[missing] = joined.to_numpy()
        pred[np.isnan(pred)] = self.global_value
        return pred

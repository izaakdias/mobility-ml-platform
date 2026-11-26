"""Distribution-shift statistics: PSI with reference-quantile bins, plus a KS test.

PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PSI_WARN = 0.10
PSI_ALERT = 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant feature
        return 0.0 if np.allclose(current, reference[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct, cur_pct = np.clip(ref_pct, eps, None), np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for f in features:
        r = reference[f].to_numpy(dtype=float)
        c = current[f].to_numpy(dtype=float)
        ks = stats.ks_2samp(r, c)
        value = psi(r, c)
        rows.append(
            {
                "feature": f,
                "psi": value,
                "ks_stat": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "ref_mean": float(np.nanmean(r)),
                "cur_mean": float(np.nanmean(c)),
                "status": "alert" if value > PSI_ALERT else "warn" if value > PSI_WARN else "ok",
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

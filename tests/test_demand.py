import numpy as np
import pandas as pd

from mobility.features.demand import FEATURES, HISTORY_HOURS, demand_features, hourly_counts
from mobility.models.demand import LGBMDemand, SeasonalNaive
from tests.conftest import DAYS, START, ZONE_IDS


def _counts(trips):
    return hourly_counts(trips, np.array(ZONE_IDS), START, START + pd.Timedelta(days=DAYS))


def test_hourly_counts_is_dense_and_complete(trips):
    counts = _counts(trips)
    assert counts.shape == (DAYS * 24, len(ZONE_IDS))
    assert counts.to_numpy().sum() == len(trips)


def test_target_and_lags_are_aligned(trips, ctx):
    counts = _counts(trips)
    f = demand_features(counts, ctx["zones"], ctx["calendar"], ctx["weather"])
    row = f[(f["ts"] == counts.index[200]) & (f["zone_id"] == 161)].iloc[0]
    col = counts[161]
    assert row["count_t"] == col.iloc[200]
    assert row["target"] == col.iloc[201]  # target is the NEXT hour
    assert row["lag_167"] == col.iloc[201 - 168]  # same hour one week before the target
    assert row["mean_24h"] == np.float32(col.iloc[177:201].mean())
    assert row["hour_next"] == counts.index[201].hour


def test_offline_online_parity(trips, ctx):
    """Serving computes features from the last week only; they must equal the training features."""
    counts = _counts(trips)
    offline = demand_features(counts, ctx["zones"], ctx["calendar"], ctx["weather"])
    end = 250
    window = counts.iloc[end - HISTORY_HOURS + 1 : end + 1]
    online = demand_features(window, ctx["zones"], ctx["calendar"], ctx["weather"], only_last=True)
    expected = offline[offline["ts"] == counts.index[end]].reset_index(drop=True)
    pd.testing.assert_frame_equal(online[FEATURES], expected[FEATURES], check_dtype=False, atol=1e-5)


def test_lgbm_beats_seasonal_naive_on_synthetic_cycle(trips, ctx):
    f = demand_features(_counts(trips), ctx["zones"], ctx["calendar"], ctx["weather"]).dropna(
        subset=["target"]
    )
    cut = f["ts"].quantile(0.7)
    tr, va = f[f["ts"] < cut], f[f["ts"] >= cut]
    params = {
        "objective": "poisson",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "n_estimators": 200,
        "early_stopping_rounds": 20,
    }
    m = LGBMDemand(params).fit(tr, tr["target"].to_numpy(), va, va["target"].to_numpy())
    mae = np.mean(np.abs(m.predict(va) - va["target"]))
    naive = np.mean(np.abs(SeasonalNaive().predict(va) - va["target"]))
    assert mae < naive
    lo, hi = m.predict_interval(va)
    assert np.all(lo <= hi)

import numpy as np

from mobility.features.eta import FEATURES, ODStats, eta_features
from mobility.models.bundle import Bundle
from mobility.models.eta_baseline import HistoricalMedian
from mobility.models.eta_transformer import TransformerConfig, TransformerETA


def _xy(trips, ctx):
    od = ODStats.fit(trips, ctx["zones"], min_trips=5)
    X = eta_features(trips, ctx["zones"], ctx["calendar"], ctx["weather"], od)
    return X, trips["duration_min"].to_numpy(dtype=float), od


def test_eta_features_shape_and_no_leakage(trips, ctx):
    X, _, _ = _xy(trips, ctx)
    assert list(X.columns) == FEATURES
    assert "trip_distance" not in X.columns and "duration_min" not in X.columns
    assert not X.isna().any().any()


def test_od_stats_backoff(trips, ctx):
    od = ODStats.fit(trips, ctx["zones"], min_trips=10**9)  # no pair qualifies -> borough-pair fallback
    z = ctx["zones"]
    out = od.lookup(np.array([161]), np.array([132]), z.borough[[161]], z.borough[[132]])
    assert out[0] == od.borough_pair[(int(z.borough[161]), int(z.borough[132]))]


def test_historical_median_falls_back_for_unseen_pairs(trips, ctx):
    X, y, _ = _xy(trips, ctx)
    m = HistoricalMedian(min_trips=3).fit(X, y)
    unseen = X.iloc[:1].copy()
    unseen[["pu", "do"]] = [7, 8]
    assert np.isfinite(m.predict(unseen)).all()


def test_transformer_learns_and_roundtrips(tmp_path, trips, ctx, zones_frame, weather_frame):
    X, y, od = _xy(trips, ctx)
    cut = int(len(X) * 0.8)
    cfg = TransformerConfig(d_model=16, n_heads=2, n_layers=1, epochs=6, batch_size=256, lr=3e-3)
    m = TransformerETA(cfg, n_boroughs=len(ctx["zones"].borough_names)).fit(
        X[:cut], y[:cut], X[cut:], y[cut:]
    )
    mae = np.mean(np.abs(m.predict(X[cut:]) - y[cut:]))
    assert mae < np.mean(np.abs(np.median(y[:cut]) - y[cut:]))  # beats a constant

    meta = {"name": "eta-model", "kind": "transformer"}
    path = Bundle(meta, m, zones_frame, weather_frame, od_stats=od).save(tmp_path / "b")
    loaded = Bundle.load(path)
    np.testing.assert_allclose(loaded.model.predict(X[cut:]), m.predict(X[cut:]), rtol=1e-5)


def test_ablation_variants_build(trips, ctx):
    X, y, _ = _xy(trips, ctx)
    for flags in ({"use_zone_embeddings": False}, {"use_weather": False}, {"use_attention": False}):
        cfg = TransformerConfig(d_model=8, n_heads=2, n_layers=1, epochs=1, batch_size=512, **flags)
        m = TransformerETA(cfg, n_boroughs=4).fit(X[:500], y[:500], X[500:700], y[500:700])
        assert m.predict(X[:10]).shape == (10,)

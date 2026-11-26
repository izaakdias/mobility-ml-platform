"""API + online store + monitoring, end to end on fakeredis with tiny models."""

import fakeredis
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mobility.features.demand import FEATURES as DEMAND_FEATURES
from mobility.features.demand import demand_features, hourly_counts
from mobility.features.eta import ODStats, eta_features
from mobility.models.bundle import Bundle
from mobility.models.demand import LGBMDemand
from mobility.models.eta_lgbm import LGBMETA
from mobility.monitoring.drift import psi
from mobility.monitoring.job import Monitor
from mobility.serving.app import Services, create_app
from mobility.serving.online_store import OnlineStore
from tests.conftest import DAYS, START, ZONE_IDS


@pytest.fixture(scope="module")
def services(trips, ctx, zones_frame, weather_frame):
    counts = hourly_counts(trips, np.array(ZONE_IDS), START, START + pd.Timedelta(days=DAYS))
    f = demand_features(counts, ctx["zones"], ctx["calendar"], ctx["weather"]).dropna(subset=["target"])
    p = {
        "objective": "poisson",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "n_estimators": 50,
        "early_stopping_rounds": 10,
    }
    dm = LGBMDemand(p).fit(f, f["target"].to_numpy(), f, f["target"].to_numpy())
    demand = Bundle(
        {
            "name": "demand-forecaster",
            "kind": "lightgbm_demand",
            "zone_ids": ZONE_IDS,
            "metrics": {"val/lightgbm": {"mae": 1.0}},
        },
        dm,
        zones_frame,
        weather_frame,
        reference=f[DEMAND_FEATURES].sample(500, random_state=0),
    )
    od = ODStats.fit(trips, ctx["zones"], min_trips=5)
    X = eta_features(trips, ctx["zones"], ctx["calendar"], ctx["weather"], od)
    y = trips["duration_min"].to_numpy()
    em = LGBMETA({"objective": "l1", "num_leaves": 15, "n_estimators": 50, "early_stopping_rounds": 10}).fit(
        X, y, X, y
    )
    eta = Bundle({"name": "eta-model", "kind": "lightgbm"}, em, zones_frame, weather_frame, od_stats=od)

    store = OnlineStore(fakeredis.FakeRedis())
    history = trips[trips["pickup_ts"] < START + pd.Timedelta(days=8)]
    store.load_counts(hourly_counts(history, np.array(ZONE_IDS), START, START + pd.Timedelta(days=8)))
    store.set_clock(START + pd.Timedelta(days=8))
    return Services(eta=eta, demand=demand, store=store, eta_version="v1", demand_version="v1")


@pytest.fixture(scope="module")
def client(services):
    with TestClient(create_app(services)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["store"] == "ok"
    assert body["models"]["eta-model"]["kind"] == "lightgbm"


def test_eta_endpoint(client):
    r = client.post(
        "/v1/eta", json={"pickup_zone": 161, "dropoff_zone": 132, "pickup_time": "2024-11-09T08:30:00"}
    )
    assert r.status_code == 200
    assert r.json()["eta_minutes"] > 1
    assert client.post("/v1/eta", json={"pickup_zone": 0, "dropoff_zone": 132}).status_code == 422


def test_demand_reads_online_store_and_logs(client, services):
    one = client.get("/v1/demand/161").json()
    assert one["p10"] <= one["forecast"] <= one["p90"]
    assert one["hour"].startswith("2024-11-09T00:00")
    allz = client.get("/v1/demand", params={"top": 3}).json()
    assert len(allz) == 3 and allz[0]["forecast"] >= allz[-1]["forecast"]
    logged, _ = services.store.read_predictions()
    assert len(logged) == 1 + len(ZONE_IDS)
    assert set(logged[0]["features"]) == set(DEMAND_FEATURES)
    assert client.get("/v1/demand/999").status_code == 404


def test_hotspots_roll_up_to_h3(client):
    cells = client.get("/v1/hotspots", params={"resolution": 6, "top": 5}).json()
    assert cells and all(len(c["h3"]) == 15 for c in cells)
    assert sum(len(c["zones"]) for c in cells) <= 6
    assert cells[0]["forecast"] >= cells[-1]["forecast"]


def test_ingest_moves_counts(client, services):
    hour = pd.Timestamp("2024-11-09 00:00")
    before = services.store.count(161, hour)
    r = client.post("/v1/trips", json=[{"pickup_zone": 161, "pickup_time": "2024-11-09T00:15:00"}] * 3)
    assert r.json()["accepted"] == 3
    assert services.store.count(161, hour) == before + 3


def test_metrics_exposed(client):
    text = client.get("/metrics").text
    assert "mobility_predictions_total" in text and "mobility_request_seconds" in text


def test_monitor_scores_and_detects_drift(client, services):
    services.store.set_clock(pd.Timestamp("2024-11-09 02:00"))  # hour 00 is now complete
    mon = Monitor(services.store, services.demand, window_hours=1)
    report = mon.step()
    assert report["live"]["scored"] >= 1
    assert {d["feature"] for d in report["drift"]} >= {"count_t", "mean_24h"}


def test_psi_behaviour():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.25

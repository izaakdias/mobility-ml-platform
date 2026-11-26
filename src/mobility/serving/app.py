"""Inference API.

    GET  /health                    model versions + store status
    POST /v1/eta                    trip duration for a pickup/dropoff zone pair
    GET  /v1/demand/{zone_id}       next-hour pickups for one zone, with an 80% band
    GET  /v1/demand                 next-hour pickups for every served zone (hotspots first)
    GET  /v1/hotspots               the same forecast rolled up to H3 hexagons
    POST /v1/trips                  ingest pickup events into the online store
    GET  /metrics                   Prometheus

Environment
    MLFLOW_TRACKING_URI   registry to load `@production` bundles from (falls back to artifacts/bundles)
    REDIS_URL             online store (default redis://localhost:6379/0)
    MOBILITY_ROOT         project root for the local bundle mirror
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Must be the first heavy import: LightGBM before torch, torch single-threaded (mobility/runtime.py).
import lightgbm  # noqa: F401, I001
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from mobility.features.demand import FEATURES as DEMAND_FEATURES
from mobility.features.demand import HISTORY_HOURS, demand_features
from mobility.features.eta import eta_features
from mobility.models.bundle import Bundle
from mobility.serving.online_store import OnlineStore
from mobility.training.tracking import resolve_bundle

log = logging.getLogger(__name__)

LATENCY = Histogram(
    "mobility_request_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1),
)
PREDICTIONS = Counter("mobility_predictions_total", "Predictions served", ["model"])
EVENTS = Counter("mobility_trip_events_total", "Pickup events ingested")
MODEL_INFO = Gauge("mobility_model_version", "Model version in production", ["model", "kind"])
DEMAND_FORECAST = Gauge("mobility_demand_forecast", "Latest next-hour forecast", ["zone_id"])


@dataclass
class Services:
    eta: Bundle
    demand: Bundle
    store: OnlineStore
    eta_version: str
    demand_version: str


class ETARequest(BaseModel):
    pickup_zone: int = Field(ge=1, le=263, examples=[132])
    dropoff_zone: int = Field(ge=1, le=263, examples=[230])
    pickup_time: datetime | None = Field(
        default=None, description="local NYC time; defaults to the store clock"
    )


class ETAResponse(BaseModel):
    eta_minutes: float
    pickup_zone: int
    dropoff_zone: int
    pickup_time: datetime
    model: str
    version: str


class DemandResponse(BaseModel):
    zone_id: int
    zone: str
    borough: str
    h3: str
    hour: datetime
    forecast: float
    p10: float
    p90: float
    observed_last_hour: float
    model_version: str


class TripEvent(BaseModel):
    pickup_zone: int = Field(ge=1, le=263)
    pickup_time: datetime


def _version_label(path: Path) -> str:
    name = path.name
    return name if name.startswith("v") else path.parent.name


def load_services(redis_client=None) -> Services:
    root = Path(os.environ.get("MOBILITY_ROOT", Path.cwd()))
    tracking = os.environ.get("MLFLOW_TRACKING_URI")
    local = root / "artifacts" / "bundles"
    tmp = Path(tempfile.mkdtemp(prefix="bundles-"))
    eta_path = resolve_bundle("eta-model", tracking, local, tmp)
    demand_path = resolve_bundle("demand-forecaster", tracking, local, tmp)
    if redis_client is None:
        import redis

        redis_client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    svc = Services(
        eta=Bundle.load(eta_path),
        demand=Bundle.load(demand_path),
        store=OnlineStore(redis_client),
        eta_version=_version_label(eta_path),
        demand_version=_version_label(demand_path),
    )
    MODEL_INFO.labels("eta-model", svc.eta.meta["kind"]).set(float(svc.eta_version.lstrip("v") or 0))
    MODEL_INFO.labels("demand-forecaster", svc.demand.meta["kind"]).set(
        float(svc.demand_version.lstrip("v") or 0)
    )
    return svc


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.svc = services or load_services()
        yield

    app = FastAPI(title="mobility-ml-platform", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        LATENCY.labels(getattr(route, "path", "unmatched")).observe(time.perf_counter() - t)
        return response

    def svc(request: Request) -> Services:
        return request.app.state.svc

    @app.get("/health")
    def health(request: Request) -> dict:
        s = svc(request)
        try:
            s.store.r.ping()
            store = "ok"
        except Exception as exc:  # pragma: no cover - depends on infra
            store = f"error: {exc}"
        return {
            "status": "ok",
            "store": store,
            "clock": str(s.store.clock()),
            "models": {
                "eta-model": {"version": s.eta_version, "kind": s.eta.meta["kind"]},
                "demand-forecaster": {"version": s.demand_version, "kind": s.demand.meta["kind"]},
            },
        }

    @app.post("/v1/eta", response_model=ETAResponse)
    def eta(req: ETARequest, request: Request) -> ETAResponse:
        s = svc(request)
        b = s.eta
        ts = pd.Timestamp(req.pickup_time) if req.pickup_time else s.store.clock()
        ts = ts.tz_localize(None) if ts.tzinfo else ts
        frame = pd.DataFrame({"pu": [req.pickup_zone], "do": [req.dropoff_zone], "pickup_ts": [ts]})
        X = eta_features(frame, b.zones, b.calendar, b.weather, b.od_stats)
        minutes = float(b.model.predict(X)[0])
        PREDICTIONS.labels("eta-model").inc()
        return ETAResponse(
            eta_minutes=round(minutes, 2),
            pickup_zone=req.pickup_zone,
            dropoff_zone=req.dropoff_zone,
            pickup_time=ts.to_pydatetime(),
            model=b.meta["kind"],
            version=s.eta_version,
        )

    def _forecast(s: Services, zone_ids: list[int], at: pd.Timestamp | None) -> list[DemandResponse]:
        b = s.demand
        clock = at if at is not None else s.store.clock()
        target_hour = pd.Timestamp(clock).floor("h")
        last_full_hour = target_hour - pd.Timedelta(hours=1)
        counts = s.store.window(zone_ids, last_full_hour, HISTORY_HOURS)
        feats = demand_features(counts, b.zones, b.calendar, b.weather, only_last=True)
        mean = np.clip(b.model.predict(feats), 0, None)
        lo, hi = b.model.predict_interval(feats)
        zf = b.zones_frame.set_index("zone_id")
        out, records = [], []
        for i, z in enumerate(zone_ids):
            DEMAND_FORECAST.labels(str(z)).set(float(mean[i]))
            out.append(
                DemandResponse(
                    zone_id=z,
                    zone=str(zf.at[z, "zone"]),
                    borough=str(zf.at[z, "borough"]),
                    h3=str(zf.at[z, "h3"]),
                    hour=target_hour.to_pydatetime(),
                    forecast=round(float(mean[i]), 2),
                    p10=round(float(lo[i]), 2),
                    p90=round(float(hi[i]), 2),
                    observed_last_hour=float(feats["count_t"].iloc[i]),
                    model_version=s.demand_version,
                )
            )
            row = feats.iloc[i]
            records.append(
                {
                    "model": "demand-forecaster",
                    "version": s.demand_version,
                    "zone_id": z,
                    "target_hour": str(target_hour),
                    "prediction": float(mean[i]),
                    "seasonal_naive": float(row["lag_167"]),
                    "features": {f: float(row[f]) for f in DEMAND_FEATURES},
                }
            )
        s.store.log_predictions(records)
        PREDICTIONS.labels("demand-forecaster").inc(len(zone_ids))
        return out

    served_zones = lambda s: [int(z) for z in s.demand.meta["zone_ids"]]  # noqa: E731

    @app.get("/v1/demand/{zone_id}", response_model=DemandResponse)
    def demand_one(
        zone_id: int, request: Request, at: datetime | None = Query(default=None)
    ) -> DemandResponse:
        s = svc(request)
        if zone_id not in served_zones(s):
            raise HTTPException(404, f"zone {zone_id} is not served by the demand model (too few trips)")
        return _forecast(s, [zone_id], pd.Timestamp(at) if at else None)[0]

    @app.get("/v1/demand", response_model=list[DemandResponse])
    def demand_all(
        request: Request,
        at: datetime | None = Query(default=None),
        top: int = Query(default=20, ge=1, le=300),
    ) -> list[DemandResponse]:
        s = svc(request)
        res = _forecast(s, served_zones(s), pd.Timestamp(at) if at else None)
        return sorted(res, key=lambda r: -r.forecast)[:top]

    @app.get("/v1/hotspots")
    def hotspots(
        request: Request,
        at: datetime | None = Query(default=None),
        resolution: int = Query(default=7, ge=4, le=8),
        top: int = Query(default=10, ge=1, le=100),
    ) -> list[dict]:
        """Next-hour demand rolled up to coarser H3 hexagons (e.g. for driver repositioning)."""
        import h3

        s = svc(request)
        res = _forecast(s, served_zones(s), pd.Timestamp(at) if at else None)
        cells: dict[str, dict] = {}
        for r in res:
            cell = h3.cell_to_parent(r.h3, resolution)
            c = cells.setdefault(cell, {"h3": cell, "forecast": 0.0, "p10": 0.0, "p90": 0.0, "zones": []})
            c["forecast"] += r.forecast
            c["p10"] += r.p10
            c["p90"] += r.p90
            c["zones"].append(r.zone)
        ranked = sorted(cells.values(), key=lambda c: -c["forecast"])[:top]
        for c in ranked:
            lat, lon = h3.cell_to_latlng(c["h3"])
            c.update(lat=round(lat, 5), lon=round(lon, 5), forecast=round(c["forecast"], 1))
            # summing quantiles is a conservative band, not an exact p10/p90 of the sum
            c["p10"], c["p90"] = round(c["p10"], 1), round(c["p90"], 1)
        return ranked

    @app.post("/v1/trips")
    def ingest(events: list[TripEvent], request: Request) -> dict:
        s = svc(request)
        n = s.store.add_pickups((e.pickup_zone, pd.Timestamp(e.pickup_time)) for e in events)
        EVENTS.inc(len(events))
        return {"accepted": len(events), "counters_updated": n}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def factory() -> FastAPI:
    """uvicorn entry point: `uvicorn mobility.serving.app:factory --factory`."""
    logging.basicConfig(level=logging.INFO)
    return create_app()

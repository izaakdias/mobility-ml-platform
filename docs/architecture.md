# Architecture

```text
                       ┌──────────────────────── offline ────────────────────────┐
 TLC Parquet ─┐        │                                                         │
 zone shapes ─┼─► ingest + validation ─► trips / zones / weather (Parquet, DuckDB)│
 Open-Meteo ──┘        │        │                                                │
                       │        ├─► demand features ─► LightGBM (Poisson + q10/q90)
                       │        └─► ETA features ────► baselines · LightGBM · Transformer
                       │                                     │                   │
                       │                      MLflow runs + registry + gate      │
                       └──────────────────────────────┬──────────────────────────┘
                                                      │ bundle @production
                       ┌──────────────────────── online ─────────────────────────┐
 trip events ─► simulator ─► Redis (hourly counters) ─┤                          │
                       │                     FastAPI ─┴─► /v1/eta  /v1/demand  /v1/hotspots
                       │                        │ prediction log (Redis stream)  │
                       │                        ▼                                │
                       │            monitor job: PSI/KS drift + live MAE         │
                       │                        │                                │
                       │          Prometheus ◄──┴── /metrics ──► Grafana + alerts │
                       └─────────────────────────────────────────────────────────┘
```

## Components

| Path | Responsibility |
|---|---|
| `src/mobility/data/` | Download (idempotent), cleaning rules with a per-rule report, Pandera contract, zone → centroid → H3 |
| `src/mobility/features/` | The **only** feature definitions. `demand_features` runs on the full panel in training and on the last 168 h from Redis in serving |
| `src/mobility/models/` | Baselines, LightGBM models, the ETA Transformer, and the bundle format |
| `src/mobility/training/` | Training entry points, metrics, MLflow logging, promotion gate, ablation, report |
| `src/mobility/serving/` | FastAPI app and the Redis online store |
| `src/mobility/streaming/` | Replays real trips as a live stream; can inject a demand surge |
| `src/mobility/monitoring/` | Drift statistics and the monitoring job that exports Prometheus metrics |
| `ops/` | Prometheus scrape config + alert rules, Grafana datasource + dashboard |

## Model bundle

A bundle is a directory with the model, the zone table, the weather table, OD priors (ETA) and a
reference feature sample (for drift). It is logged to MLflow and registered; the `production`
alias points to the version that passed the gate. The API resolves `models:/<name>@production`
and falls back to a local mirror in `artifacts/bundles/<name>/` when MLflow is unreachable.

## Time and leakage

* All splits are chronological. A demand row belongs to the split of the hour it **forecasts**.
* Demand features at hour *t* use counts up to and including *t* and the weather observed at *t*.
* ETA features never use the metered distance or anything recorded after pickup. The OD
  distance prior is fitted on the training window only.
* TLC timestamps are naive New York local time; weather is requested in the same time zone.

## What is simplified

* Weather in serving comes from the archived table in the bundle. A live system would call a
  forecast API, and the demand model would then be trained on archived *forecasts*, not observations.
* Zone centroids stand in for GPS points (TLC stopped publishing coordinates in 2016).
* Redis is both the online store and the prediction log. At scale the log would go to Kafka or
  a warehouse table.

# mobility-ml-platform

**End-to-end ML platform for urban mobility: next-hour demand forecasting and Transformer-based ETA,
trained on 14 million real NYC taxi trips, served in real time, monitored for drift, reproducible with
one command.**

![demand forecast](reports/figures/demand_forecast.png)

## Results

Held-out test month (December 2024), never used for training or model selection.
Full tables: [`reports/results.md`](reports/results.md).

**Demand: pickups per zone in the next hour (175 zones)**

| Model | MAE | WAPE | 80% band coverage |
|---|---:|---:|---:|
| Seasonal naive (same hour last week) | 9.47 | 34.8% | – |
| **LightGBM, Poisson + conformal band** | **4.94** | **18.2%** | 80.4% |

**ETA: trip duration in minutes**

| Model | MAE | MAPE | p90 abs error | Train time (CPU) |
|---|---:|---:|---:|---:|
| Historical median by OD pair + time bucket | 5.11 | 33.3% | 11.65 | seconds |
| **LightGBM (served)** | **4.56** | 31.0% | **10.21** | 2 min |
| Transformer, DeepETA-style (130k params) | 4.64 | **30.6%** | 10.38 | 22 min |

**The Transformer did not win, and the platform serves LightGBM.** Both beat the historical
baseline by ~10%. The Transformer is better on short trips (< 5 min: 2.37 vs 2.70 MAE) and on
relative error, but loses slightly on long airport runs, trains 10x slower and adds latency.
The promotion gate picked LightGBM on the validation window; the test numbers above agree.

**Ablation** (500k trips, 4 epochs per variant, test MAE vs. the full Transformer):

| Remove… | Δ MAE | Reading |
|---|---:|---|
| zone embeddings (keep only borough tokens) | **+12.8%** | where the trip starts and ends is the signal |
| one of the two attention layers | +1.9% | depth helps a little |
| weather tokens | +0.4% | weather barely matters at hourly resolution |
| attention altogether (MLP over the same embeddings) | **−2.6%** | attention does not pay off at this scale, and the MLP trains 30x faster |

So the gain over the baseline comes from learned zone embeddings, not from self-attention. The
next experiment is an embedding MLP trained on the full two years, blended with LightGBM.

![eta by bucket](reports/figures/eta_by_bucket.png)

## Architecture

```text
 TLC Parquet ─► validation ─► features ─► LightGBM / Transformer ─► MLflow registry + promotion gate
                                  │                                        │  @production
 replayed trips ─► Redis counters ┴──────────────► FastAPI  /v1/eta  /v1/demand  /v1/hotspots
                                                      │ prediction log
                                     monitor: PSI drift + live MAE ─► Prometheus ─► Grafana + alerts
```

* **Data.** Four months of NYC TLC Yellow Taxi trips (two years with `configs/full.yaml`), hourly
  weather from Open-Meteo, US/NY holidays. Six cleaning rules, each one reporting how many rows it
  removed, then a Pandera contract. 96.6% of rows survive.
* **One feature function for training and serving.** The API computes demand features from the
  last 168 hours of counters in Redis with the same code that built the training set, and a test
  asserts both paths give identical numbers ([ADR 0003](docs/decisions/0003-one-feature-function-for-training-and-serving.md)).
* **Promotion gate.** Every run is registered in MLflow; the `production` alias only moves if the
  model beats its baseline and the current production version on validation ([ADR 0005](docs/decisions/0005-promotion-gate.md)).
* **Streaming replay.** A simulator replays real December trips into Redis at up to 3600x speed and
  can inject a demand surge to rehearse an incident.
* **Monitoring.** PSI/KS drift against a validation-window reference, live MAE against the
  seasonal-naive baseline, Prometheus alert rules and a Grafana dashboard ([runbook](docs/runbook.md)).

More in [docs/architecture.md](docs/architecture.md) and the model cards for
[demand](docs/demand_model_card.md) and [ETA](docs/eta_model_card.md).

## Quickstart

Requires Python 3.11+, about 1.5 GB of disk for the four dev months, and Redis or Docker.

```bash
make install        # .venv with CPU-only PyTorch
make data           # download + validate (~250 MB of Parquet)
make train          # demand + ETA, logged to MLflow (sqlite:///mlflow.db), report regenerated
make test
```

Serve and replay locally:

```bash
redis-server --port 6379 &
make serve                                  # http://localhost:8000/docs
make simulate                               # replays 48 h of December trips through the API
make monitor                                # drift + live accuracy, metrics on :9108
```

Or the whole stack, including MLflow, Prometheus and Grafana:

```bash
make up             # api :8000, mlflow :5001, prometheus :9090, grafana :3000
make demo           # replay with an injected demand surge -> watch the drift alerts fire
```

### API

```bash
curl -s localhost:8000/v1/eta -H 'content-type: application/json' \
  -d '{"pickup_zone": 132, "dropoff_zone": 230, "pickup_time": "2024-12-12T17:30:00"}'
# {"eta_minutes": ..., "model": "...", "version": "v1", ...}

curl -s 'localhost:8000/v1/demand?top=5'          # busiest zones next hour, with p10/p90
curl -s 'localhost:8000/v1/hotspots?resolution=7' # the same forecast rolled up to H3 hexagons
```

## Repository

```text
src/mobility/
  data/         download, cleaning rules, Pandera contract, zones -> H3
  features/     the only feature definitions (training and serving)
  models/       baselines, LightGBM, ETA Transformer, bundle format
  training/     training entry points, MLflow + promotion gate, ablation, report
  serving/      FastAPI app, Redis online store
  streaming/    trip replay simulator
  monitoring/   PSI/KS drift, monitoring job
ops/            Prometheus config + alert rules, Grafana dashboard
docs/           architecture, model cards, ADRs, runbook
reports/        generated results and figures
tests/          unit + API tests on synthetic fixtures (no download needed in CI)
```

## Limitations

* Trips are only known at taxi-zone level (TLC stopped publishing coordinates in 2016), so
  locations are zone centroids, not GPS points.
* Serving uses archived observed weather. A production version would train and serve on weather
  forecasts.
* The dev config covers four months, so each holiday appears at most once in training. The
  `full` config (two years) is the answer, at the cost of a bigger machine.
* Yellow Taxi only. High-volume FHV (Uber/Lyft) data is ~5x larger and behaves differently.
* No personal data is used. All data comes from public NYC Open Data releases.

## License

MIT

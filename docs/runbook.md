# Runbook

## Feature drift
**Alert:** `DemandFeatureDrift`, PSI > 0.25 on a monitored feature for 1 minute.

1. Open Grafana → *Feature drift (PSI)*. Which features moved?
   * Only `temp_c` / `precip_mm`: weather is outside the reference window (season change).
     Expected after a few weeks; schedule a retrain.
   * All count features (`count_t`, `mean_3h`, `mean_24h`) together: real demand shift (event,
     storm, holiday) **or** an ingestion problem (duplicated or missing events).
2. Compare the trip events/s panel with the same hour last week. A step change with no real-world
   cause points to the pipeline, not the city.
3. Check `logs/monitoring_report.json` for `ref_mean` vs `cur_mean` per feature.

## Degraded accuracy
**Alerts:** `DemandModelDegraded` (live MAE > 1.5 × validation MAE) and
`DemandModelWorseThanNaive`.

1. If drift fired too: follow the drift section first.
2. If the model is worse than seasonal naive for more than an hour, roll back to the previous
   version (replace `N`):
   ```bash
   .venv/bin/python -c "from mlflow import MlflowClient; import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); MlflowClient().set_registered_model_alias('demand-forecaster', 'production', 'N')"
   echo vN > artifacts/bundles/demand-forecaster/PRODUCTION
   ```
   then restart the API (it loads the bundle at startup).
3. Retrain with the recent window included: `make train-demand`. The promotion gate prevents a
   worse model from replacing the current one.

## Reproducing the drill
```bash
make up
docker compose run --rm simulator mobility simulate --hours 48 --speed 1800 --inject surge --api http://api:8000
```
From hour 24 on, every pickup counts twice. Within a few simulated hours the count-feature PSI
crosses 0.25 and live MAE climbs above the threshold line in Grafana.

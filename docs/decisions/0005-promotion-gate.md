# 0005: Register every run, promote only through a gate

**Status:** accepted

## Decision
Every training run registers a new model version in MLflow. The `production` alias moves only if:

1. the candidate beats its baseline on the **validation** window (seasonal naive for demand,
   historical OD median for ETA), and
2. it is not more than 1% worse than the current production version on the same metric.

The gate's verdict is stored as a tag on the model version. The test window is never used for
selection; it is only reported.

## Why
* Promotion becomes a reproducible rule instead of a manual click.
* A data bug that makes the model worse than a naive forecast cannot reach production silently.

## Not covered yet
Shadow deployment and online A/B tests. With the replay simulator in place, shadow scoring is a
small next step: log both models' predictions and compare live MAE in Grafana.

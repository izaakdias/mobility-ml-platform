# 0003: One feature function for training and serving

**Status:** accepted

## Context
Training/serving skew is the most common silent failure of production ML: the batch pipeline
computes a rolling mean one way, the service another, and offline metrics stop meaning anything.

## Decision
* `features/demand.py::demand_features` takes an hour × zone count matrix. Training passes the
  whole panel; the API passes the last 168 hours read from Redis (`only_last=True`).
* `features/eta.py::eta_features` takes a frame of `(pu, do, pickup_ts)`. Training passes millions
  of trips; the API passes one row.
* Lookup tables (zones, weather, OD priors, calendar) are saved **inside the model bundle**, so the
  service uses exactly the tables the model was trained with.
* Redis stores raw counts only, never features.

## Enforcement
`tests/test_demand.py::test_offline_online_parity` computes features both ways and asserts equality.

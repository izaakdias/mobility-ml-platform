# Model card: `eta-model`

## Intended use
Estimate the duration of a Yellow Taxi trip between two NYC taxi zones at a given local time,
at request time (before the trip starts). Used for rider-facing ETAs and dispatch.

## Not intended for
* Turn-by-turn routing or exact addresses: inputs are zones, not coordinates.
* Pricing decisions on their own.

## Inputs (all known at request time)
Pickup and dropoff zone, their boroughs, hour and weekday (also as cyclical encodings), weekend
and holiday flags, airport flag, same-zone flag, straight-line distance between zone centroids,
the **median metered distance for the OD pair learned on the training window** (a stand-in for a
routing engine), and observed weather at pickup.

Deliberately excluded: the metered `trip_distance` and fare fields, which only exist after the trip.
Using them would roughly halve the error on paper and be useless in production.

## Candidates (dev config: trained on 1.5 M trips from Sep 1 – Nov 14 2024)

| Model | Test MAE (min) | MAPE | p50 abs err | p90 abs err | Latency p50 (1 request) |
|---|---:|---:|---:|---:|---:|
| Global median | 9.97 | 75.6% | 6.72 | 22.12 | – |
| Historical median by OD + weekday/weekend + time bucket | 5.11 | 33.3% | 3.13 | 11.65 | – |
| **LightGBM, L1 objective (served)** | **4.56** | 31.0% | **2.88** | **10.21** | 0.50 ms |
| Transformer (6 categorical + 14 numeric tokens, 2 layers, d=64) | 4.64 | **30.6%** | 2.92 | 10.38 | 0.60 ms |

Test = 300k trips sampled from December 2024. Latency is measured in-process, single thread.

## The Transformer
Each feature becomes a token: learned embeddings for zones, boroughs, hour and weekday (with
pickup/dropoff role embeddings), and one token per numeric feature (`value * w + b`, as in
FT-Transformer). A `[CLS]` token feeds an MLP head. Target is `log1p(minutes)` with L1 loss, so it
estimates the conditional median. Trained for 6 epochs with AdamW + one-cycle schedule; the best
validation epoch is kept.

## Ablation (500k training trips, 4 epochs per variant)

| Variant | Test MAE | Δ vs full | Train time |
|---|---:|---:|---:|
| full | 4.759 | – | 334 s |
| no zone embeddings | 5.366 | +12.8% | 284 s |
| no weather | 4.776 | +0.4% | 266 s |
| one layer | 4.850 | +1.9% | 160 s |
| no attention (MLP over the same tokens) | 4.633 | −2.6% | 10 s |

Zone embeddings carry the model; self-attention does not earn its cost at this data size.

## Why LightGBM is served
* Lower MAE and p90 error on validation (3.94 vs 3.99) and on test.
* 10x faster to train (2 min vs 22 min on CPU) and simpler to operate.
* The Transformer's advantage is narrow: short trips under 5 minutes (2.37 vs 2.70 MAE) and MAPE.
  A blend, or the Transformer with more data (`full` config: 8 M trips), is the next experiment.

## Known limitations
* Zone-level geometry: two trips between the same zones can differ by kilometres.
* Long trips (> 40 min, mostly airports) have MAE around 14 min for every model: traffic incidents
  are not observable from these features.
* December includes the holiday season, which is absent from the training window; all models are
  biased low on test (bias ≈ −1.5 min).

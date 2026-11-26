# 0001: LightGBM with a Poisson objective for zone demand

**Status:** accepted

## Context
The target is a count of pickups per zone per hour: non-negative, very skewed (Midtown at 18h vs.
an outer-borough zone at 4h), and often zero in small zones. The panel is ~175 zones × ~2,900 hours.

## Decision
One global LightGBM model across all zones, `objective: poisson`, with zone id and borough as
categorical features. The 80% band comes from binned conformal calibration on the validation
window: empirical 10th/90th percentiles of the residual `(y - ŷ) / sqrt(ŷ + 1)` per decile of ŷ.

## Why
* A global model shares the daily/weekly shape across zones; per-zone models starve the small ones.
* Poisson loss matches the count nature of the target and keeps predictions positive; L2 over-weights
  the busiest zones.
* Lags + rolling means already capture most temporal structure. A sequence model (DeepAR, TFT)
  would be the next experiment, but has to beat this first.

## What we tried first
Two extra LightGBM models with the quantile objective (α = 0.1 / 0.9). Test coverage was 76.8%,
and the chart showed why: at busy hours the band saturated around 400 pickups while actual demand
reached 700. Quantile gradients are ±α regardless of the error size, so the trees separate the
peaks badly. The conformal band reached **80.4%** test coverage with a slightly narrower mean
width (13.7 vs 13.8 pickups) and costs no extra training.

## Consequences
* The band is calibrated on the validation window, which also drives early stopping. A separate
  calibration window would be cleaner once more data is available (`full` config).
* Residuals are pooled across zones within each prediction decile, so coverage per zone varies.

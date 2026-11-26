# Results (dev config)

All numbers are on held-out data that the model never saw during training or model selection.
Data: NYC TLC Yellow Taxi, 2024-09, 2024-10, 2024-11, 2024-12. 14,274,347 of 14,781,541 trips kept after validation (96.57%).
Split: train < 2024-11-15 ≤ validation < 2024-12-01 ≤ test < 2025-01-01.

## Data validation

| Rule | Rows removed |
|---|---:|
| `missing_values` | 0 |
| `pickup_outside_file_month` | 173 |
| `unknown_zone` | 146,265 |
| `duration_out_of_range` | 178,424 |
| `distance_out_of_range` | 181,443 |
| `implausible_speed` | 889 |

## Demand: next-hour pickups per zone (175 zones)

| Model | MAE | RMSE | WAPE | 80% band coverage |
|---|---:|---:|---:|---:|
| Seasonal naive (same hour last week) | 9.47 | 29.12 | 34.8% | – |
| LightGBM (Poisson) | 4.94 | 13.91 | 18.2% | 80.4% |

Top features by gain: `lag_167` (84%), `count_t` (11%), `lag_23` (3%), `zone_id` (0%), `mean_3h` (0%).

![demand forecast](figures/demand_forecast.png)

## ETA: trip duration

| Model | MAE (min) | MAPE | p50 abs err | p90 abs err | Latency p50, 1 request |
|---|---:|---:|---:|---:|---:|
| Global median | 9.97 | 75.6% | 6.72 | 22.12 | – |
| Historical median by OD pair + time | 5.11 | 33.3% | 3.13 | 11.65 | – |
| LightGBM **(served)** | 4.56 | 31.0% | 2.88 | 10.21 | 0.50 ms |
| Transformer (129,857 params) | 4.64 | 30.6% | 2.92 | 10.38 | 0.60 ms |

Training time on a laptop CPU: LightGBM 132s, Transformer 1346s.

![eta by bucket](figures/eta_by_bucket.png)

## Transformer ablation (4 epochs, 500,000 training trips per variant)

| Variant | Test MAE (min) | Δ vs full | Params | Train time |
|---|---:|---:|---:|---:|
| `full` | 4.759 | +0.00% | 129,857 | 334s |
| `no_zone_embeddings` | 5.366 | +12.76% | 112,961 | 284s |
| `no_weather` | 4.776 | +0.37% | 129,473 | 266s |
| `one_layer` | 4.850 | +1.91% | 79,873 | 160s |
| `no_attention_mlp` | 4.633 | -2.64% | 196,289 | 10s |

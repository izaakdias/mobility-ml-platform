# 0002: Taxi zones as the unit, centroids + H3 for geometry

**Status:** accepted

## Context
TLC trip records only carry `PULocationID` / `DOLocationID` (263 taxi zones). There are no
coordinates after 2016.

## Decision
* Forecast and serve at **zone** level, the true resolution of the data.
* Compute one representative point per zone (inside the polygon, unlike a centroid for concave
  shapes), reprojected from NY State Plane (EPSG:2263) to WGS84.
* Index that point to H3 resolution 8. `/v1/hotspots` rolls forecasts up to coarser parents
  (default resolution 7) for driver repositioning, and H3 is the join key for any other geo source.

## Why not H3 as the forecasting unit?
Splitting a zone's trips across hexagons would invent a precision the data does not have.

## Consequences
* Straight-line distances between centroids are a weak signal for short intra-borough trips;
  the ETA model leans on the OD distance prior and zone embeddings instead.

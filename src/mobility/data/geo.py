"""Taxi zones -> centroids (WGS84) -> H3 cells.

TLC stopped publishing pickup coordinates in 2016, so every trip is only known
at zone granularity. We use the zone centroid as its location and say so in the
model cards instead of pretending to have GPS points.
"""

from __future__ import annotations

from pathlib import Path

import h3
import numpy as np
import pandas as pd
import shapefile
from pyproj import CRS, Transformer
from shapely.geometry import shape

EARTH_RADIUS_KM = 6371.0088


def build_zone_table(shp_path: Path, h3_resolution: int) -> pd.DataFrame:
    reader = shapefile.Reader(str(shp_path.with_suffix("")))
    crs = CRS.from_wkt(shp_path.with_suffix(".prj").read_text())
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    rows: dict[int, dict] = {}
    for sr in reader.iterShapeRecords():
        rec = sr.record.as_dict()
        zone_id = int(rec["LocationID"])
        geom = shape(sr.shape.__geo_interface__)
        # A handful of zone IDs appear as several polygons; keep the largest.
        if zone_id in rows and rows[zone_id]["_area"] >= geom.area:
            continue
        pt = geom.representative_point()  # guaranteed inside the polygon, unlike centroid
        lon, lat = to_wgs84.transform(pt.x, pt.y)
        rows[zone_id] = {
            "zone_id": zone_id,
            "zone": rec["zone"],
            "borough": rec["borough"],
            "lat": lat,
            "lon": lon,
            "h3": h3.latlng_to_cell(lat, lon, h3_resolution),
            "_area": geom.area,
        }
    zones = pd.DataFrame(rows.values()).drop(columns="_area").sort_values("zone_id").reset_index(drop=True)
    return zones


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def h3_grid_distance(cell_a: str, cell_b: str) -> int:
    try:
        return int(h3.grid_distance(cell_a, cell_b))
    except Exception:  # cells too far apart for a local grid path
        return -1

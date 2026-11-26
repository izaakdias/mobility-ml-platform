"""Model bundles: everything a serving process needs, in one directory.

    bundle/
      meta.json          name, kind, version, metrics, feature list, training window
      model.pkl | model.pt
      zones.parquet      zone table the model was trained with
      weather.parquet    weather table (stand-in for a weather API in this replay setup)
      od_stats.pkl       (ETA only) origin/destination distance priors
      reference.parquet  feature sample from the validation window, used for drift detection

The same directory is logged to MLflow and registered, so `models:/<name>@production`
resolves to an exact, reproducible bundle.
"""

from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mobility.features.common import Calendar, WeatherTable, ZoneTable


@dataclass
class Bundle:
    meta: dict[str, Any]
    model: Any
    zones_frame: pd.DataFrame
    weather_frame: pd.DataFrame
    reference: pd.DataFrame | None = None
    od_stats: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def zones(self) -> ZoneTable:
        if "_zones" not in self.extra:
            self.extra["_zones"] = ZoneTable.from_frame(self.zones_frame)
        return self.extra["_zones"]

    @property
    def weather(self) -> WeatherTable:
        if "_weather" not in self.extra:
            self.extra["_weather"] = WeatherTable(self.weather_frame)
        return self.extra["_weather"]

    @property
    def calendar(self) -> Calendar:
        if "_calendar" not in self.extra:
            years = sorted({*self.weather_frame["ts"].dt.year.unique().tolist()})
            self.extra["_calendar"] = Calendar(list(range(years[0] - 1, years[-1] + 2)))
        return self.extra["_calendar"]

    def save(self, path: Path) -> Path:
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        if self.meta.get("kind") == "transformer":
            import torch  # lazy: demand-only processes never load torch

            torch.save(self.model.state(), path / "model.pt")
        else:
            with open(path / "model.pkl", "wb") as fh:
                pickle.dump(self.model, fh)
        self.zones_frame.to_parquet(path / "zones.parquet", index=False)
        self.weather_frame.to_parquet(path / "weather.parquet", index=False)
        if self.reference is not None:
            self.reference.to_parquet(path / "reference.parquet", index=False)
        if self.od_stats is not None:
            with open(path / "od_stats.pkl", "wb") as fh:
                pickle.dump(self.od_stats, fh)
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return path

    @classmethod
    def load(cls, path: Path) -> Bundle:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("kind") == "transformer":
            import torch

            from mobility.models.eta_transformer import TransformerETA

            model = TransformerETA.from_state(torch.load(path / "model.pt", weights_only=False))
        else:
            with open(path / "model.pkl", "rb") as fh:
                model = pickle.load(fh)
        od = None
        if (path / "od_stats.pkl").exists():
            with open(path / "od_stats.pkl", "rb") as fh:
                od = pickle.load(fh)
        ref = pd.read_parquet(path / "reference.parquet") if (path / "reference.parquet").exists() else None
        return cls(
            meta=meta,
            model=model,
            zones_frame=pd.read_parquet(path / "zones.parquet"),
            weather_frame=pd.read_parquet(path / "weather.parquet"),
            reference=ref,
            od_stats=od,
        )

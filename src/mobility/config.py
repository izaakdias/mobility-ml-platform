"""Experiment configuration: one YAML file per run size, overridable by env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/dev.yaml"


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    root: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def raw_dir(self) -> Path:
        return self.root / self.raw["data"]["raw_dir"]

    @property
    def processed_dir(self) -> Path:
        d = self.root / self.raw["data"]["processed_dir"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def artifacts_dir(self) -> Path:
        d = self.root / self.raw["paths"]["artifacts"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def logs_dir(self) -> Path:
        d = self.root / self.raw["paths"]["logs"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def tracking_uri(self) -> str:
        return os.environ.get("MLFLOW_TRACKING_URI", self.raw["mlflow"]["tracking_uri"])


def load_config(
    path: str | os.PathLike[str] | None = None, root: str | os.PathLike[str] | None = None
) -> Config:
    path = Path(path or os.environ.get("MOBILITY_CONFIG", DEFAULT_CONFIG))
    root_path = Path(root or os.environ.get("MOBILITY_ROOT", Path.cwd()))
    if not path.is_absolute():
        path = root_path / path
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, root=root_path)

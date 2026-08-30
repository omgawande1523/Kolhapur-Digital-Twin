"""Configuration loading and project-path resolution.

Every stage of the pipeline reads its parameters from ``config/kolhapur.yaml``
through this module. Nothing anywhere else in the codebase should hard-code a
bounding box, a threshold or a file path.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Repository root = three levels up from this file
# (src/mrsac_twin/common/config.py -> src/mrsac_twin -> src -> repo root)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "kolhapur.yaml"

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class BBox:
    """Geographic bounding box in WGS84 decimal degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def as_wkt_polygon(self) -> str:
        """WKT polygon -- the form the Copernicus OData API expects."""
        return (
            f"POLYGON(({self.min_lon} {self.min_lat},"
            f"{self.max_lon} {self.min_lat},"
            f"{self.max_lon} {self.max_lat},"
            f"{self.min_lon} {self.max_lat},"
            f"{self.min_lon} {self.min_lat}))"
        )


class Config:
    """Thin typed wrapper over the YAML config plus path helpers."""

    def __init__(self, data: dict[str, Any], root: Path = PROJECT_ROOT):
        self._d = data
        self.root = root

    # -- generic access -------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)

    # -- frequently used values ----------------------------------------
    @property
    def bbox(self) -> BBox:
        b = self._d["aoi"]["bbox_wgs84"]
        return BBox(b["min_lon"], b["min_lat"], b["max_lon"], b["max_lat"])

    @property
    def crs_working(self) -> str:
        return self._d["aoi"]["crs_working"]

    @property
    def crs_geographic(self) -> str:
        return self._d["aoi"]["crs_geographic"]

    @property
    def resolution_m(self) -> float:
        return float(self._d["grid"]["resolution_m"])

    def event(self, name: str) -> dict[str, Any]:
        try:
            return self._d["events"][name]
        except KeyError as exc:
            known = ", ".join(self._d["events"])
            raise KeyError(f"Unknown event {name!r}. Known events: {known}") from exc

    @property
    def event_names(self) -> list[str]:
        return list(self._d["events"])

    # -- paths ----------------------------------------------------------
    def path(self, kind: str, *parts: str) -> Path:
        """Resolve a project-relative data path, creating parent dirs.

        ``kind`` is one of raw / interim / processed / external.
        """
        key = f"data_{kind}"
        if key not in self._d["paths"]:
            raise KeyError(f"Unknown path kind {kind!r}")
        p = self.root / self._d["paths"][key]
        for part in parts:
            p = p / part
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def dir(self, kind: str, *parts: str) -> Path:
        """Resolve a project-relative data *directory*, creating it."""
        p = self.root / self._d["paths"][f"data_{kind}"]
        for part in parts:
            p = p / part
        p.mkdir(parents=True, exist_ok=True)
        return p

    # -- credentials ----------------------------------------------------
    @staticmethod
    def credentials(prefix: str) -> tuple[str | None, str | None]:
        """Return (user, password) for a source prefix, e.g. ``CDSE``.

        Values come from the environment or from ``.env``. They are never
        logged or written to disk by this project.
        """
        return os.getenv(f"{prefix}_USERNAME"), os.getenv(f"{prefix}_PASSWORD")

    @staticmethod
    def api_key(name: str) -> str | None:
        return os.getenv(name)


@lru_cache(maxsize=4)
def load_config(path: str | Path | None = None) -> Config:
    """Load (and memoise) the project configuration."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return Config(data, root=cfg_path.resolve().parents[1])

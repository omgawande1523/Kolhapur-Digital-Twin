"""The common analysis grid (Report Section 4, Layer 2).

Every raster in this project -- DEM, SAR water mask, NDWI, rainfall,
model output -- is resampled onto one identical grid over Kolhapur so that
downstream code can treat them as aligned numpy arrays and simply stack them.

The grid is defined in a metric CRS (UTM 43N) because slope, flow
accumulation and cell areas are meaningless in degrees.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject

from .config import Config


@dataclass(frozen=True)
class AnalysisGrid:
    """An immutable description of the project's common raster grid."""

    width: int
    height: int
    transform: Affine
    crs: str
    resolution_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(left, bottom, right, top) in the grid CRS."""
        left = self.transform.c
        top = self.transform.f
        right = left + self.width * self.resolution_m
        bottom = top - self.height * self.resolution_m
        return (left, bottom, right, top)

    @property
    def cell_area_m2(self) -> float:
        return self.resolution_m ** 2

    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        """(min_lon, min_lat, max_lon, max_lat) -- for map widgets."""
        left, bottom, right, top = self.bounds
        tf = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        lons, lats = tf.transform([left, right, left, right], [bottom, bottom, top, top])
        return (min(lons), min(lats), max(lons), max(lats))

    def profile(self, dtype: str = "float32", count: int = 1, nodata=np.nan) -> dict:
        """A rasterio profile for writing a raster on this grid."""
        return {
            "driver": "GTiff",
            "width": self.width,
            "height": self.height,
            "count": count,
            "dtype": dtype,
            "crs": CRS.from_string(self.crs),
            "transform": self.transform,
            "nodata": nodata,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }


def build_grid(cfg: Config) -> AnalysisGrid:
    """Derive the analysis grid from the configured AOI and resolution."""
    bbox = cfg.bbox
    res = cfg.resolution_m
    tf = Transformer.from_crs(cfg.crs_geographic, cfg.crs_working, always_xy=True)

    # Project all four corners and take the envelope: a lat/lon box does not
    # stay rectangular under projection, so using only two corners would clip.
    xs, ys = tf.transform(
        [bbox.min_lon, bbox.max_lon, bbox.min_lon, bbox.max_lon],
        [bbox.min_lat, bbox.min_lat, bbox.max_lat, bbox.max_lat],
    )
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)

    # Snap outward to whole multiples of the resolution so the grid is stable
    # regardless of tiny floating-point differences in the projection.
    left = np.floor(left / res) * res
    bottom = np.floor(bottom / res) * res
    right = np.ceil(right / res) * res
    top = np.ceil(top / res) * res

    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    return AnalysisGrid(
        width=width,
        height=height,
        transform=from_origin(left, top, res, res),
        crs=cfg.crs_working,
        resolution_m=res,
    )


def write_raster(path: Path, array: np.ndarray, grid: AnalysisGrid, dtype: str = "float32", nodata=np.nan) -> Path:
    """Write a single-band array onto the analysis grid."""
    if array.shape != grid.shape:
        raise ValueError(f"Array shape {array.shape} does not match grid {grid.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **grid.profile(dtype=dtype, nodata=nodata)) as dst:
        dst.write(array.astype(dtype), 1)
    return path


def read_raster(path: Path, grid: AnalysisGrid | None = None) -> np.ndarray:
    """Read band 1 of a raster, optionally asserting it is on the analysis grid."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            arr = np.where(arr == src.nodata, np.nan, arr)
    if grid is not None and arr.shape != grid.shape:
        raise ValueError(
            f"{Path(path).name} has shape {arr.shape}, expected grid shape {grid.shape}. "
            "Re-run the preprocessing stage."
        )
    return arr


def resample_to_grid(
    src_path: Path,
    grid: AnalysisGrid,
    resampling: Resampling = Resampling.bilinear,
    band: int = 1,
) -> np.ndarray:
    """Reproject and resample any georeferenced raster onto the analysis grid.

    This is the single function that implements the report's "common-grid
    resampling" box in Layer 2. Everything that enters the pipeline passes
    through here.
    """
    dst = np.full(grid.shape, np.nan, dtype="float32")
    with rasterio.open(src_path) as src:
        src_arr = src.read(band).astype("float32")
        if src.nodata is not None:
            src_arr = np.where(src_arr == src.nodata, np.nan, src_arr)
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=grid.transform,
            dst_crs=CRS.from_string(grid.crs),
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst

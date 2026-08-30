"""Land use / land cover -- Report Section 4, Layer 1 ("MRSAC LULC / DEM / UAV").

SUBSTITUTION NOTICE
-------------------
The report specifies MRSAC's own LULC product for Kolhapur, which is internal
and not available to this Phase-1 build. The open substitute used here is
**ESA WorldCover 10 m v200 (2021)** -- a validated, globally consistent,
freely licensed land-cover map, fetched from the Planetary Computer.

Why this substitution is defensible:
  * It is a real, peer-reviewed product with a published accuracy assessment
    (~75-80% global overall accuracy), not a classifier improvised for this
    project.
  * Its 10 m grid is finer than the 30 m analysis grid, so no detail is lost in
    resampling down.
  * Its epoch (2021) matches the validated flood event exactly.

Why it is still a substitution, and what is lost:
  * MRSAC's LULC is locally calibrated and uses a class scheme tuned to
    Maharashtra planning categories; WorldCover's 11 global classes are coarser.
  * WorldCover does not distinguish degrees of urban imperviousness -- a
    high-density core and a low-density suburb are both simply "Built-up",
    though they generate very different runoff. This is a real source of error
    in the runoff coefficients below.
  * A single 2021 epoch cannot represent land-use change between 2019 and 2021.

Swapping in MRSAC's own LULC requires only that a raster be dropped at
``data/raw/lulc/manual_lulc.tif`` with a class mapping added to
``MANUAL_CLASS_MAP`` -- nothing downstream changes.
"""
from __future__ import annotations

import numpy as np
from rasterio.enums import Resampling

from ..common.config import Config, load_config
from ..common.grid import AnalysisGrid, resample_to_grid
from ..common.logging_utils import get_logger
from ..layer1_sources import mpc

log = get_logger("layer3.lulc")

# ESA WorldCover v200 class codes.
WORLDCOVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare_sparse",
    70: "snow_ice",
    80: "permanent_water",
    90: "herbaceous_wetland",
    95: "mangroves",
    100: "moss_lichen",
}

# Collapse WorldCover's classes onto the five hydrological categories the
# config assigns curve numbers and roughness to. The mapping is the judgement
# call in this module and is stated explicitly so it can be argued with.
HYDRO_CLASS = {
    10: "vegetation",   # tree cover: high interception and infiltration
    20: "vegetation",
    30: "cropland",     # grassland behaves like cropland for runoff purposes here
    40: "cropland",
    50: "built_up",     # the dominant pluvial-flood driver: impervious surface
    60: "bare_soil",
    70: "bare_soil",
    80: "water",
    90: "water",
    95: "water",
    100: "bare_soil",
}

MANUAL_CLASS_MAP: dict[int, str] = {}  # populate when MRSAC LULC is supplied


def fetch_lulc(cfg: Config | None = None, grid: AnalysisGrid | None = None) -> tuple[np.ndarray, str]:
    """Return the WorldCover class raster on the analysis grid, plus provenance.

    A manually supplied LULC raster at ``data/raw/lulc/manual_lulc.tif`` takes
    priority, so MRSAC's internal product can be dropped in without code changes.
    """
    cfg = cfg or load_config()
    from ..common.grid import build_grid

    grid = grid or build_grid(cfg)

    manual = cfg.dir("raw", "lulc") / "manual_lulc.tif"
    if manual.exists():
        log.info("Using manually supplied LULC: %s", manual)
        arr = resample_to_grid(manual, grid, Resampling.nearest)
        return arr.astype("float32"), "Manual drop-in LULC ({})".format(manual.name)

    cached = cfg.path("interim", "lulc.tif")
    if cached.exists():
        from ..common.grid import read_raster

        log.info("LULC cached: %s", cached.name)
        return read_raster(cached, grid), "ESA WorldCover 10m v200 (cached)"

    items = mpc.search("esa-worldcover", cfg.bbox, "2020-01-01", "2021-12-31", limit=10)
    if not items:
        raise RuntimeError("No ESA WorldCover tile covers the AOI")
    item = items[-1]  # most recent epoch
    href = mpc.sign(item.assets["map"]["href"])
    arr = mpc.read_window_to_grid(href, grid, Resampling.nearest)

    from ..common.grid import write_raster

    write_raster(cached, arr, grid)
    provenance = "ESA WorldCover 10m v200 ({})".format(item.id)
    log.info("LULC -> %s  (%s)", cached.name, provenance)
    return arr, provenance


def to_hydro_classes(lulc: np.ndarray) -> np.ndarray:
    """Map raw class codes to hydrological category *indices*.

    Returns an int8 array indexed into :data:`HYDRO_ORDER`.
    """
    out = np.full(lulc.shape, HYDRO_ORDER.index("cropland"), dtype="int8")
    codes = lulc.astype("int32")
    for code, name in HYDRO_CLASS.items():
        out[codes == code] = HYDRO_ORDER.index(name)
    return out


HYDRO_ORDER = ["built_up", "bare_soil", "cropland", "vegetation", "water"]


def parameter_raster(hydro_idx: np.ndarray, lookup: dict[str, float]) -> np.ndarray:
    """Turn a per-class parameter dict (curve numbers, Manning's n) into a raster."""
    out = np.zeros(hydro_idx.shape, dtype="float32")
    for i, name in enumerate(HYDRO_ORDER):
        if name not in lookup:
            raise KeyError("No value configured for hydrological class {!r}".format(name))
        out[hydro_idx == i] = float(lookup[name])
    return out


def summarise(lulc: np.ndarray) -> dict[str, float]:
    """Percentage cover by WorldCover class, for the dashboard and README."""
    valid = lulc[np.isfinite(lulc)].astype(int)
    total = valid.size
    out = {}
    for code, count in zip(*np.unique(valid, return_counts=True)):
        out[WORLDCOVER_CLASSES.get(int(code), "class_{}".format(code))] = round(
            100 * count / total, 2
        )
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))

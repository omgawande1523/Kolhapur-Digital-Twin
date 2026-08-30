"""Analysis-ready Sentinel-1/2 via the Microsoft Planetary Computer STAC API.

WHY THIS EXISTS ALONGSIDE ``cdse.py``
-------------------------------------
Report Section 6 names the Copernicus Data Space Ecosystem as the Sentinel
source, and ``cdse.py`` implements exactly that -- it is the authoritative,
citable route and it is what MRSAC would use operationally.

However, CDSE serves Sentinel-1 as **Level-1 GRD**: 1.7 GB zips in slant-range
geometry that still need calibration, speckle filtering, and Range-Doppler
terrain correction in ESA SNAP (Report S10, "SAR preprocessing") before they can
be analysed. That is a heavy, GUI-oriented, multi-hour step.

The Planetary Computer publishes the *same Copernicus scenes* as
``sentinel-1-rtc``: Radiometrically Terrain Corrected gamma-nought, already
projected to UTM 43N at 10 m -- i.e. the finished output of the SNAP chain,
produced by a documented, reproducible processor. Assets are Cloud-Optimised
GeoTIFFs signed anonymously, so only the Kolhapur window is transferred
(a few MB rather than 1.7 GB per scene).

For Phase 1 this is strictly better science *and* far cheaper: it removes a
manual SNAP step and an unvalidated home-grown geocoding from the critical path.
Both routes are kept, and the README states plainly which one produced any given
result. Provenance is recorded in every output file's metadata.

CAVEAT: RTC gamma0 is terrain-flattened, which is the correct radiometry for
change detection but is NOT identical to the sigma0 that a SNAP default chain
would output. Absolute dB thresholds tuned on sigma0 do not transfer unchanged.
The open-water threshold in config is set for gamma0 and is checked empirically
in ``scripts/03_features.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..common.config import BBox
from ..common.grid import AnalysisGrid
from ..common.logging_utils import get_logger

log = get_logger("layer1.mpc")

STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
TIMEOUT = 180

# GDAL tuning for remote COG reads. Without these, GDAL issues a directory
# listing per open, which is slow against blob storage.
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "200000000")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


def _session() -> requests.Session:
    """A requests session that retries transient network failures.

    Remote catalogue/signing endpoints intermittently reset connections; without
    retries a whole ingest run dies on a single dropped socket.
    """
    s = requests.Session()
    retry = Retry(
        total=6,
        connect=6,
        read=6,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "MRSAC-Kolhapur-Phase1/0.1"})
    return s


SESSION = _session()


@dataclass
class StacItem:
    """A single analysis-ready scene."""

    id: str
    datetime_utc: str
    collection: str
    assets: dict
    properties: dict

    @property
    def date(self) -> str:
        return self.datetime_utc[:10]

    @property
    def orbit_state(self) -> str:
        return self.properties.get("sat:orbit_state", "unknown")

    @property
    def relative_orbit(self) -> int | None:
        return self.properties.get("sat:relative_orbit")

    @property
    def cloud_cover(self) -> float | None:
        return self.properties.get("eo:cloud_cover")

    def __str__(self) -> str:
        extra = ""
        if self.collection.startswith("sentinel-1"):
            extra = "{} orbit {}".format(self.orbit_state, self.relative_orbit)
        elif self.cloud_cover is not None:
            extra = "cloud {:.0f}%".format(self.cloud_cover)
        return "{}  {:<28} {}".format(self.datetime_utc[:19], extra, self.id[:46])


def search(
    collection: str,
    bbox: BBox,
    start: str,
    end: str,
    limit: int = 50,
    query: dict | None = None,
) -> list[StacItem]:
    """STAC search. ``start``/``end`` are ``YYYY-MM-DD``."""
    body = {
        "collections": [collection],
        "bbox": list(bbox.as_tuple()),
        "datetime": "{}T00:00:00Z/{}T23:59:59Z".format(start, end),
        "limit": limit,
    }
    if query:
        body["query"] = query
    resp = SESSION.post(STAC_SEARCH, json=body, timeout=TIMEOUT)
    resp.raise_for_status()
    feats = resp.json().get("features", [])
    items = []
    for f in feats:
        props = f["properties"]
        # Mosaic collections (land cover, DEMs) describe a validity interval and
        # leave `datetime` null, so fall back to the interval start.
        dt = props.get("datetime") or props.get("start_datetime") or ""
        items.append(
            StacItem(
                id=f["id"],
                datetime_utc=dt,
                collection=collection,
                assets=f["assets"],
                properties=props,
            )
        )
    items.sort(key=lambda i: i.datetime_utc or "")
    log.info("%s  %s..%s -> %d scene(s)", collection, start, end, len(items))
    return items


def sign(href: str) -> str:
    """Obtain an anonymous read SAS token for a Planetary Computer asset."""
    r = SESSION.get(SAS_SIGN, params={"href": href}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["href"]


def read_window_to_grid(
    href: str,
    grid: AnalysisGrid,
    resampling: Resampling = Resampling.average,
) -> np.ndarray:
    """Read only the AOI window of a remote COG, resampled onto the analysis grid.

    ``Resampling.average`` is the default and is deliberate for SAR: aggregating
    10 m gamma0 to the 30 m analysis grid averages roughly nine looks per output
    cell, which is a genuine multi-look speckle reduction (Report S4 Layer 2,
    "speckle filtering") rather than a cosmetic filter. For discrete class
    rasters such as the Sentinel-2 scene classification, pass
    ``Resampling.nearest`` instead.
    """
    left, bottom, right, top = grid.bounds
    with rasterio.open("/vsicurl/" + href) as ds:
        if ds.crs is None:
            raise ValueError(
                "Asset has no CRS -- this looks like a Level-1 GRD in slant range, "
                "not a terrain-corrected product."
            )
        if str(ds.crs).upper() != str(grid.crs).upper():
            # Different UTM zone: fall back to a full reproject of the window.
            from rasterio.warp import transform_bounds

            wl, wb, wr, wt = transform_bounds(grid.crs, ds.crs, left, bottom, right, top)
            window = from_bounds(wl, wb, wr, wt, ds.transform)
            src = ds.read(1, window=window, boundless=True, fill_value=np.nan).astype("float32")
            src_transform = ds.window_transform(window)
            out = np.full(grid.shape, np.nan, dtype="float32")
            from rasterio.warp import reproject

            reproject(
                source=src,
                destination=out,
                src_transform=src_transform,
                src_crs=ds.crs,
                src_nodata=np.nan,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=np.nan,
                resampling=resampling,
            )
            return out

        window = from_bounds(left, bottom, right, top, ds.transform)
        arr = ds.read(
            1,
            window=window,
            out_shape=grid.shape,
            resampling=resampling,
            boundless=True,
            fill_value=0,
        ).astype("float32")

    nodata_mask = arr <= 0
    arr[nodata_mask] = np.nan
    return arr


# ---------------------------------------------------------------------------
# Sentinel-1 RTC
# ---------------------------------------------------------------------------
def search_s1_rtc(bbox: BBox, start: str, end: str, limit: int = 50) -> list[StacItem]:
    return search("sentinel-1-rtc", bbox, start, end, limit=limit)


def fetch_s1_gamma0_db(
    item: StacItem, grid: AnalysisGrid, polarization: str = "vv"
) -> np.ndarray:
    """Return terrain-corrected gamma0 in **decibels** on the analysis grid.

    dB is the right domain for thresholding and differencing: backscatter is
    multiplicative in linear power, so a ratio between two dates becomes a
    simple difference once in dB.
    """
    pol = polarization.lower()
    if pol not in item.assets:
        raise KeyError(
            "Polarization {!r} not in scene {} (has {})".format(
                pol, item.id, sorted(k for k in item.assets if len(k) == 2)
            )
        )
    href = sign(item.assets[pol]["href"])
    linear = read_window_to_grid(href, grid, Resampling.average)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(linear)
    db[~np.isfinite(db)] = np.nan
    return db.astype("float32")


# ---------------------------------------------------------------------------
# Sentinel-2 L2A
# ---------------------------------------------------------------------------
def search_s2_l2a(
    bbox: BBox, start: str, end: str, max_cloud: float = 100.0, limit: int = 50
) -> list[StacItem]:
    return search(
        "sentinel-2-l2a",
        bbox,
        start,
        end,
        limit=limit,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )


def fetch_s2_band(item: StacItem, grid: AnalysisGrid, band: str) -> np.ndarray:
    """Fetch one Sentinel-2 band as surface reflectance (0-1) on the grid.

    ``band`` uses Planetary Computer asset keys: ``B03`` (green), ``B08`` (NIR),
    ``B04`` (red), ``SCL`` (scene classification).
    """
    if band not in item.assets:
        raise KeyError("Band {} not in {}. Available: {}".format(band, item.id, sorted(item.assets)))
    href = sign(item.assets[band]["href"])
    resampling = Resampling.nearest if band == "SCL" else Resampling.average
    arr = read_window_to_grid(href, grid, resampling)
    if band == "SCL":
        return arr
    # L2A digital numbers are reflectance scaled by 10000.
    offset = 0.0
    if item.properties.get("s2:processing_baseline", "00.00") >= "04.00":
        # Baseline 04.00+ adds a -1000 radiometric offset.
        offset = -1000.0
    return ((arr + offset) / 10000.0).astype("float32")

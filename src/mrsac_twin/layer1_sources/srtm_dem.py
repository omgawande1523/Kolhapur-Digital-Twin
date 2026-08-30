"""SRTM 30 m DEM acquisition -- Report Section 6, "SRTM / CartoDEM (fallback DEM)".

The report names USGS EarthExplorer as the source. EarthExplorer has no
anonymous programmatic download (it requires an Earthdata login and a token
workflow), so this module offers three routes, tried in order:

1. **AWS Terrain Tiles open-data mirror** (default, NO CREDENTIALS).
   ``s3://elevation-tiles-prod/skadi/`` serves 1-arcsec ``.hgt.gz`` tiles on the
   exact SRTMGL1 grid. At Kolhapur's latitude the underlying data *is* SRTM.
   This is what makes the pipeline runnable end-to-end with zero accounts.
2. **OpenTopography** ``globaldem`` API, if ``OPENTOPOGRAPHY_API_KEY`` is set.
   This returns the canonical, citable ``SRTMGL1`` product.
3. **Manual drop-in** -- any GeoTIFF placed at ``data/raw/dem/manual_dem.tif``
   (e.g. downloaded by hand from EarthExplorer, or MRSAC's own internal DEM once
   institutional access is granted) takes priority over both of the above.

HONEST NOTE FOR THE REPORT: SRTM is a ~2000-vintage *surface* model at 30 m. In a
dense urban core it includes buildings and canopy, and it is far coarser than the
MRSAC UAV/LiDAR-derived DEM the full system assumes (Report S6). Absolute
inundation depths from a 30 m SRTM DEM should be read as indicative, not
survey-grade. Swapping in MRSAC's DEM is a single config change -- see README.
"""
from __future__ import annotations

import gzip
import math
import shutil
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import from_origin
from tqdm import tqdm

from ..common.config import BBox, Config, load_config
from ..common.logging_utils import get_logger

log = get_logger("layer1.srtm")

SKADI_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}/{tile}.hgt.gz"
HGT_SIZE = 3601  # 1 arc-second tile is 3601 x 3601 samples
TIMEOUT = 180


def _tile_names(bbox: BBox) -> list[str]:
    """1-degree HGT tile names covering the bounding box, e.g. ``N16E074``."""
    names = []
    for lat in range(math.floor(bbox.min_lat), math.floor(bbox.max_lat) + 1):
        for lon in range(math.floor(bbox.min_lon), math.floor(bbox.max_lon) + 1):
            ns = "N{:02d}".format(lat) if lat >= 0 else "S{:02d}".format(-lat)
            ew = "E{:03d}".format(lon) if lon >= 0 else "W{:03d}".format(-lon)
            names.append(ns + ew)
    return names


def _download_skadi_tile(tile: str, dest_dir: Path) -> Path:
    """Fetch and decompress one .hgt.gz tile from the AWS open-data mirror."""
    out = dest_dir / (tile + ".hgt")
    if out.exists():
        log.info("DEM tile cached: %s", out.name)
        return out

    url = SKADI_URL.format(ns=tile[:3], tile=tile)
    log.info("Downloading DEM tile %s", tile)
    gz_path = dest_dir / (tile + ".hgt.gz")
    with requests.get(url, stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(gz_path, "wb") as fh, tqdm(
            total=total or None, unit="B", unit_scale=True, unit_divisor=1024, desc=tile
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                fh.write(chunk)
                bar.update(len(chunk))

    with gzip.open(gz_path, "rb") as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst)
    gz_path.unlink()
    return out


def _hgt_to_geotiff(hgt_path: Path, tile: str, out_path: Path) -> Path:
    """Convert a raw .hgt tile to a georeferenced GeoTIFF.

    HGT format: big-endian int16, row-major from the NW corner, void = -32768.
    """
    data = np.fromfile(hgt_path, dtype=">i2")
    expected = HGT_SIZE * HGT_SIZE
    if data.size != expected:
        raise ValueError(
            "{} has {} samples, expected {} (is it a 3-arcsec tile?)".format(
                hgt_path.name, data.size, expected
            )
        )
    grid = data.reshape(HGT_SIZE, HGT_SIZE).astype("float32")
    grid[grid == -32768] = np.nan  # SRTM void value

    lat0 = int(tile[1:3]) * (1 if tile[0] == "N" else -1)
    lon0 = int(tile[4:7]) * (1 if tile[3] == "E" else -1)
    res = 1.0 / (HGT_SIZE - 1)
    # The tile's NW corner sits half a cell outside the integer degree corner.
    transform = from_origin(lon0 - res / 2, lat0 + 1 + res / 2, res, res)

    profile = {
        "driver": "GTiff",
        "height": HGT_SIZE,
        "width": HGT_SIZE,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
        "tiled": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(grid, 1)
    return out_path


def _fetch_opentopography(bbox: BBox, out_path: Path, cfg: Config) -> Path | None:
    """Canonical SRTMGL1 via OpenTopography. Returns None if no API key."""
    key = Config.api_key("OPENTOPOGRAPHY_API_KEY")
    if not key:
        return None
    log.info("Fetching SRTMGL1 from OpenTopography (API key present)")
    params = {
        "demtype": cfg["sources"]["srtm"]["dem_type"],
        "south": bbox.min_lat,
        "north": bbox.max_lat,
        "west": bbox.min_lon,
        "east": bbox.max_lon,
        "outputFormat": "GTiff",
        "API_Key": key,
    }
    r = requests.get(cfg["sources"]["srtm"]["opentopography_url"], params=params, timeout=TIMEOUT)
    if r.status_code != 200:
        log.warning("OpenTopography returned HTTP %s; falling back to AWS mirror", r.status_code)
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(r.content)
    return out_path


def fetch_dem(cfg: Config | None = None, force: bool = False) -> tuple[Path, str]:
    """Obtain a DEM covering the AOI.

    Returns ``(path_to_geotiff, provenance_string)``. The provenance string is
    carried through to the dashboard and README so the source of the terrain
    layer is never ambiguous.
    """
    cfg = cfg or load_config()
    raw_dir = cfg.dir("raw", "dem")

    # -- Route 3 (highest priority): a manually supplied DEM -----------------
    manual = raw_dir / "manual_dem.tif"
    if manual.exists():
        log.info("Using manually supplied DEM: %s", manual)
        return manual, "Manual drop-in DEM ({})".format(manual.name)

    merged = raw_dir / "srtm_kolhapur.tif"
    if merged.exists() and not force:
        log.info("DEM already prepared: %s", merged)
        return merged, "SRTM 1-arcsec (cached)"

    # -- Route 2: OpenTopography, if a key is configured --------------------
    ot = _fetch_opentopography(cfg.bbox, raw_dir / "srtmgl1_opentopo.tif", cfg)
    if ot is not None:
        return ot, "SRTMGL1 30 m via OpenTopography API"

    # -- Route 1 (default): keyless AWS Terrain Tiles mirror ----------------
    tiles = _tile_names(cfg.bbox)
    log.info("AOI covered by %d SRTM tile(s): %s", len(tiles), ", ".join(tiles))
    if len(tiles) == 1:
        hgt = _download_skadi_tile(tiles[0], raw_dir)
        _hgt_to_geotiff(hgt, tiles[0], merged)
    else:
        # Multiple tiles: convert each then mosaic.
        from rasterio.merge import merge as rio_merge

        parts = []
        for t in tiles:
            hgt = _download_skadi_tile(t, raw_dir)
            parts.append(_hgt_to_geotiff(hgt, t, raw_dir / (t + ".tif")))
        srcs = [rasterio.open(p) for p in parts]
        mosaic, transform = rio_merge(srcs)
        prof = srcs[0].profile
        prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=transform)
        with rasterio.open(merged, "w", **prof) as dst:
            dst.write(mosaic)
        for s in srcs:
            s.close()

    log.info("DEM written: %s", merged)
    return merged, "SRTM 1-arcsec via AWS Terrain Tiles open-data mirror (keyless)"

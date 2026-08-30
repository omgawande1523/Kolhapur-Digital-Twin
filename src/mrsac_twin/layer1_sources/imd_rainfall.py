"""IMD Pune gridded daily rainfall -- Report Section 6.

Source: IMD Pune, Climate Monitoring & Prediction Group, 0.25 degree daily
gridded rainfall (the exact product the report names).

The public download page at
``https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html``
is backed by a POST endpoint (``RF25.php``) that takes the year as form field
``RF25`` and streams back a NetCDF-3 file for that whole year. No account or key
is required. Verified working for 2019 and 2021.

RESOLUTION CAVEAT -- important for the report's limitations section:
0.25 degrees is roughly 27 km. The Phase-1 AOI is 0.1 x 0.1 degrees, so the
whole of Kolhapur city falls inside ONE OR TWO IMD grid cells. IMD therefore
supplies a basin-scale DAILY rainfall constraint, not the sub-kilometre,
sub-hourly field a pluvial nowcast really wants. That is precisely the gap
MRSAC's 249-station RTDAS network fills, and it is why RTDAS is the primary
real-time input in Report Section 11. Until RTDAS access is granted, the
pipeline disaggregates these daily totals to hourly using an explicit,
clearly-labelled synthetic storm profile -- see ``layer1_sources/rtdas_stub.py``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
import xarray as xr

from ..common.config import BBox, Config, load_config
from ..common.logging_utils import get_logger

log = get_logger("layer1.imd")

IMD_POST_URL = "https://www.imdpune.gov.in/cmpg/Griddata/RF25.php"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (MRSAC-Phase1 research pipeline)",
    "Referer": "https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html",
}
TIMEOUT = 300


def download_year(year: int, cfg: Config | None = None, force: bool = False) -> Path:
    """Download one calendar year of IMD 0.25 deg daily gridded rainfall."""
    cfg = cfg or load_config()
    out = cfg.dir("raw", "imd") / "imd_rf25_{}.nc".format(year)
    if out.exists() and not force and out.stat().st_size > 1_000_000:
        log.info("IMD rainfall cached: %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
        return out

    log.info("Downloading IMD gridded rainfall for %d", year)
    resp = requests.post(IMD_POST_URL, headers=HEADERS, data={"RF25": str(year)}, timeout=TIMEOUT)
    resp.raise_for_status()
    if len(resp.content) < 1_000_000:
        raise RuntimeError(
            "IMD returned only {} bytes for {}. The portal layout may have "
            "changed -- check {}".format(len(resp.content), year, IMD_POST_URL)
        )
    if not resp.content.startswith(b"CDF"):
        raise RuntimeError("IMD response for {} is not a NetCDF file".format(year))

    out.write_bytes(resp.content)
    log.info("Saved %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
    return out


def _find_var(ds: xr.Dataset, candidates: tuple[str, ...]) -> str:
    """Locate a variable/coordinate by trying a list of likely names."""
    names = {n.lower(): n for n in list(ds.variables) + list(ds.coords)}
    for c in candidates:
        if c.lower() in names:
            return names[c.lower()]
    raise KeyError(
        "None of {} found. Available: {}".format(candidates, sorted(ds.variables))
    )


def extract_aoi_series(
    nc_path: Path,
    bbox: BBox,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Area-average the IMD rainfall grid over the AOI into a daily series.

    Returns a DataFrame indexed by date with columns:
      * ``rain_mm``       -- AOI-mean daily rainfall
      * ``rain_mm_max``   -- max over the intersecting grid cells
      * ``n_cells``       -- how many IMD cells the AOI touched (usually 1-4)
    """
    ds = xr.open_dataset(nc_path, decode_times=True)
    lat_n = _find_var(ds, ("LATITUDE", "lat", "latitude"))
    lon_n = _find_var(ds, ("LONGITUDE", "lon", "longitude"))
    time_n = _find_var(ds, ("TIME", "time"))
    rain_n = _find_var(ds, ("RAINFALL", "rain", "precip", "pr"))

    # Select the cells whose centres bracket the AOI. A 0.25 deg grid is coarse
    # relative to a 0.1 deg AOI, so pad by half a cell to guarantee a hit.
    pad = 0.13
    sub = ds[rain_n].sel(
        {
            lat_n: slice(bbox.min_lat - pad, bbox.max_lat + pad),
            lon_n: slice(bbox.min_lon - pad, bbox.max_lon + pad),
        }
    )
    if sub.sizes.get(lat_n, 0) == 0 or sub.sizes.get(lon_n, 0) == 0:
        # Fall back to nearest single cell (handles descending-latitude files).
        sub = ds[rain_n].sel(
            {
                lat_n: (bbox.min_lat + bbox.max_lat) / 2,
                lon_n: (bbox.min_lon + bbox.max_lon) / 2,
            },
            method="nearest",
        ).expand_dims({lat_n: 1, lon_n: 1})

    n_cells = int(sub.sizes.get(lat_n, 1)) * int(sub.sizes.get(lon_n, 1))
    # IMD encodes missing data as large negatives (-999).
    vals = sub.where(sub > -100)

    df = pd.DataFrame(
        {
            "rain_mm": vals.mean(dim=[lat_n, lon_n], skipna=True).values,
            "rain_mm_max": vals.max(dim=[lat_n, lon_n], skipna=True).values,
        },
        index=pd.to_datetime(ds[time_n].values),
    )
    df.index.name = "date"
    df["n_cells"] = n_cells
    ds.close()

    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]
    return df.astype({"rain_mm": "float32", "rain_mm_max": "float32"})


def fetch_event_rainfall(
    event_name: str, cfg: Config | None = None, pad_days: int = 30
) -> pd.DataFrame:
    """Daily AOI rainfall spanning one configured flood event, plus a lead-in.

    The lead-in matters: antecedent soil wetness is one of the strongest
    controls on how much of a storm becomes runoff (Report S4, Layer 3).
    """
    cfg = cfg or load_config()
    ev = cfg.event(event_name)
    year = int(ev["peak_date"][:4])
    nc = download_year(year, cfg)

    start = (pd.Timestamp(ev["pre_window"][0]) - pd.Timedelta(days=pad_days)).strftime("%Y-%m-%d")
    end = ev["flood_window"][1]
    df = extract_aoi_series(nc, cfg.bbox, start, end)
    log.info(
        "%s: %d days of IMD rainfall, peak %.1f mm/day on %s",
        event_name,
        len(df),
        float(df["rain_mm"].max()),
        df["rain_mm"].idxmax().strftime("%Y-%m-%d"),
    )
    return df

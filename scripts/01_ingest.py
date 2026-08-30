"""Stage 1 -- Data ingestion (Report Section 4, Layer 1 + Layer 2 grid alignment).

Pulls a real sample for Kolhapur and caches every raster onto the common
analysis grid as a GeoTIFF under ``data/interim/``:

  * SRTM 30 m DEM                       (keyless)
  * Sentinel-1 RTC gamma0 VV/VH series  (keyless, Planetary Computer)
  * Sentinel-2 L2A green/NIR/SCL        (keyless, Planetary Computer)
  * IMD 0.25 deg daily gridded rainfall (keyless, IMD Pune)
  * CDSE catalogue inventory            (keyless search; download needs an account)

Run:
    python scripts/01_ingest.py                # both configured events
    python scripts/01_ingest.py --event kolhapur_2021
    python scripts/01_ingest.py --skip-s2      # SAR + rainfall only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid, write_raster  # noqa: E402
from mrsac_twin.common.logging_utils import get_logger, stage_banner  # noqa: E402
from mrsac_twin.layer1_sources import cdse, imd_rainfall, mpc, srtm_dem  # noqa: E402
from mrsac_twin.layer1_sources.rtdas_stub import build_station_feed  # noqa: E402

log = get_logger("stage1.ingest")


def ingest_dem(cfg, grid) -> dict:
    from mrsac_twin.common.grid import resample_to_grid

    path, provenance = srtm_dem.fetch_dem(cfg)
    dem = resample_to_grid(path, grid)
    out = cfg.path("interim", "dem.tif")
    write_raster(out, dem, grid)
    log.info(
        "DEM -> %s  elev %.1f..%.1f m  (%s)",
        out.name, float(np.nanmin(dem)), float(np.nanmax(dem)), provenance,
    )
    return {"path": str(out), "provenance": provenance,
            "min_m": float(np.nanmin(dem)), "max_m": float(np.nanmax(dem))}


def ingest_s1(cfg, grid, event: str) -> dict:
    """Fetch the full same-orbit Sentinel-1 RTC series spanning the event."""
    ev = cfg.event(event)
    # Widen the window so the ML layer gets several timesteps, and so a clean
    # pre-event reference exists well before the storm.
    start = (pd.Timestamp(ev["pre_window"][0]) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(ev["flood_window"][1]) + pd.Timedelta(days=14)).strftime("%Y-%m-%d")

    items = mpc.search_s1_rtc(cfg.bbox, start, end)
    if not items:
        log.error(
            "No Sentinel-1 RTC scenes for %s (%s..%s). "
            "For 2019 this is EXPECTED -- see config note 'sar_truth_available: false'.",
            event, start, end,
        )
        return {"scenes": [], "available": False}

    # Keep one orbit geometry only. Mixing ascending and descending passes makes
    # backscatter change detection invalid (different look angles, different
    # shadow/layover), so we take the most-represented relative orbit.
    orbits = pd.Series([i.relative_orbit for i in items]).value_counts()
    keep_orbit = orbits.index[0]
    items = [i for i in items if i.relative_orbit == keep_orbit]
    log.info("Keeping relative orbit %s (%d scenes, %s)",
             keep_orbit, len(items), items[0].orbit_state)

    out_dir = cfg.dir("interim", "s1", event)
    scenes = []
    for item in items:
        rec = {"id": item.id, "date": item.date, "datetime": item.datetime_utc,
               "orbit_state": item.orbit_state, "relative_orbit": item.relative_orbit}
        for pol in ("vv", "vh"):
            dst = out_dir / "s1_{}_{}.tif".format(item.date, pol)
            if dst.exists():
                log.info("  cached %s", dst.name)
            else:
                try:
                    db = mpc.fetch_s1_gamma0_db(item, grid, pol)
                except Exception as exc:  # noqa: BLE001
                    log.warning("  %s %s failed: %s", item.date, pol, exc)
                    continue
                valid = float(np.isfinite(db).mean() * 100)
                write_raster(dst, db, grid)
                log.info("  %s %s -> median %.1f dB, %.0f%% valid",
                         item.date, pol.upper(), float(np.nanmedian(db)), valid)
            rec[pol] = str(dst)
        scenes.append(rec)

    return {"scenes": scenes, "available": True, "relative_orbit": int(keep_orbit),
            "orbit_state": items[0].orbit_state,
            "note": "Sentinel-1 RTC gamma0 (dB), terrain-corrected, via Planetary Computer"}


def ingest_s2(cfg, grid, event: str, max_cloud: float = 95.0) -> dict:
    """Fetch Sentinel-2 green/NIR/SCL for NDWI (Report S4, Layer 3)."""
    ev = cfg.event(event)
    start = ev["pre_window"][0]
    end = (pd.Timestamp(ev["flood_window"][1]) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    items = mpc.search_s2_l2a(cfg.bbox, start, end, max_cloud=max_cloud)
    if not items:
        return {"scenes": [], "available": False}

    out_dir = cfg.dir("interim", "s2", event)
    scenes = []
    for item in items:
        rec = {"id": item.id, "date": item.date, "cloud_cover": item.cloud_cover}
        ok = True
        for band in ("B03", "B08", "SCL"):
            dst = out_dir / "s2_{}_{}.tif".format(item.date, band)
            if not dst.exists():
                try:
                    arr = mpc.fetch_s2_band(item, grid, band)
                except Exception as exc:  # noqa: BLE001
                    log.warning("  %s %s failed: %s", item.date, band, exc)
                    ok = False
                    break
                write_raster(dst, arr, grid)
            rec[band] = str(dst)
        if ok:
            # Usable-pixel fraction over the AOI from the scene classification.
            from mrsac_twin.common.grid import read_raster

            scl = read_raster(Path(rec["SCL"]), grid)
            # SCL 4=vegetation 5=bare 6=water 7=unclassified 11=snow
            clear = np.isin(scl, [4, 5, 6, 7, 11]).mean() * 100
            rec["aoi_clear_pct"] = float(clear)
            log.info("  %s scene-cloud %s%%  AOI clear %.1f%%",
                     item.date, item.cloud_cover, clear)
            scenes.append(rec)
    return {"scenes": scenes, "available": bool(scenes)}


def ingest_rainfall(cfg, event: str) -> dict:
    daily = imd_rainfall.fetch_event_rainfall(event, cfg)
    hourly, stations = build_station_feed(daily, cfg)

    d_out = cfg.path("interim", "rain_daily_{}.csv".format(event))
    h_out = cfg.path("interim", "rain_hourly_{}.csv".format(event))
    s_out = cfg.path("interim", "stations_{}.csv".format(event))
    daily.to_csv(d_out)
    hourly.to_csv(h_out)
    stations.to_csv(s_out, index=False)
    log.info("Rainfall -> %s (%d days), %s (%d hours), %s (%d station-rows)",
             d_out.name, len(daily), h_out.name, len(hourly), s_out.name, len(stations))
    return {"daily": str(d_out), "hourly": str(h_out), "stations": str(s_out),
            "peak_daily_mm": float(daily["rain_mm"].max()),
            "peak_daily_date": str(daily["rain_mm"].idxmax().date()),
            "source": "IMD Pune 0.25deg gridded daily (REAL)",
            "subdaily_note": "Hourly timing and river stage are SYNTHETIC (see rtdas_stub.py)"}


def inventory_cdse(cfg, event: str) -> dict:
    """Record what the authoritative CDSE archive holds, for the report."""
    ev = cfg.event(event)
    start = ev["pre_window"][0]
    end = ev["flood_window"][1]
    try:
        grd = cdse.search_products(cfg.bbox, start, end, "SENTINEL-1", "GRD", cfg=cfg)
        s2 = cdse.search_products(cfg.bbox, start, end, "SENTINEL-2", "S2MSI2A", cfg=cfg)
    except Exception as exc:  # noqa: BLE001
        log.warning("CDSE catalogue query failed: %s", exc)
        return {"error": str(exc)}
    return {
        "window": [start, end],
        "s1_grd_count": len(grd),
        "s1_grd": [str(p) for p in grd],
        "s2_l2a_count": len(s2),
        "credentials_present": cdse.credentials_available(),
        "note": ("CDSE search needs no account; downloading Level-1 GRD does. "
                 "This pipeline analyses the terrain-corrected RTC form of the "
                 "same scenes via Planetary Computer -- see layer1_sources/mpc.py"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1: ingest Kolhapur sample data")
    ap.add_argument("--event", default=None, help="ingest one event only")
    ap.add_argument("--skip-s2", action="store_true")
    ap.add_argument("--skip-s1", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    grid = build_grid(cfg)
    stage_banner(log, "STAGE 1 - INGESTION")
    log.info("AOI %s | grid %dx%d @ %gm | %s",
             cfg.bbox.as_tuple(), grid.width, grid.height, grid.resolution_m, grid.crs)

    manifest = {"grid": {"width": grid.width, "height": grid.height,
                         "res_m": grid.resolution_m, "crs": grid.crs,
                         "bounds_utm": list(grid.bounds),
                         "bounds_wgs84": list(grid.bounds_wgs84())},
                "events": {}}

    manifest["dem"] = ingest_dem(cfg, grid)

    events = [args.event] if args.event else cfg.event_names
    for ev in events:
        stage_banner(log, "EVENT: {}".format(ev))
        entry = {"config": cfg.event(ev)}
        entry["rainfall"] = ingest_rainfall(cfg, ev)
        entry["cdse_inventory"] = inventory_cdse(cfg, ev)
        entry["s1"] = {"available": False} if args.skip_s1 else ingest_s1(cfg, grid, ev)
        entry["s2"] = {"available": False} if args.skip_s2 else ingest_s2(cfg, grid, ev)
        manifest["events"][ev] = entry

    out = cfg.path("interim", "ingest_manifest.json")
    out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    stage_banner(log, "STAGE 1 COMPLETE")
    log.info("Manifest -> %s", out)
    for ev, e in manifest["events"].items():
        log.info("  %-16s S1 scenes=%-3d S2 scenes=%-3d peak rain=%.1f mm on %s",
                 ev, len(e["s1"].get("scenes", [])), len(e["s2"].get("scenes", [])),
                 e["rainfall"]["peak_daily_mm"], e["rainfall"]["peak_daily_date"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

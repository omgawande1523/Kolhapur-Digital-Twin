"""Stage 3 -- Feature & fusion layer (Report Section 4, Layer 3).

Turns the ingested rasters into the model-ready feature stack:

  Terrain   : dem, filled, slope, flowacc, twi, hand, drainage
  Land cover: lulc, curve_number, manning_n, impervious_fraction
  Water     : permanent water mask, per-scene SAR water index,
              and the SAR-derived FLOOD MASK used as validation ground truth
  Optical   : NDWI for any Sentinel-2 scene with usable clear cover

Outputs go to ``data/processed/features/`` plus a JSON summary.

Run:
    python scripts/03_features.py
    python scripts/03_features.py --event kolhapur_2021
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid, read_raster, write_raster  # noqa: E402
from mrsac_twin.common.inputs import require_file, run_stage  # noqa: E402
from mrsac_twin.common.logging_utils import get_logger, stage_banner  # noqa: E402
from mrsac_twin.layer3_features import lulc as lulc_mod  # noqa: E402
from mrsac_twin.layer3_features import terrain as terrain_mod  # noqa: E402
from mrsac_twin.layer3_features import water as water_mod  # noqa: E402

log = get_logger("stage3.features")

DRAINAGE_THRESHOLD_CELLS = 500  # ~0.45 km2 contributing area defines a channel


def build_terrain(cfg, grid, out_dir: Path) -> dict:
    """Derive the terrain feature stack from the ingested DEM."""
    dem_path = require_file(
        cfg.path("interim", "dem.tif"), what="aligned DEM",
        produced_by="python scripts/01_ingest.py")
    dem = read_raster(dem_path, grid)
    feats = terrain_mod.compute_all(dem, grid.resolution_m, DRAINAGE_THRESHOLD_CELLS)
    for name, arr in feats.items():
        if name == "flowdir":
            continue  # integer index raster, kept in memory only
        write_raster(out_dir / "{}.tif".format(name), arr, grid)
    np.save(out_dir / "flowdir.npy", feats["flowdir"])
    return feats


def build_lulc(cfg, grid, out_dir: Path) -> dict:
    raw, provenance = lulc_mod.fetch_lulc(cfg, grid)
    hydro = lulc_mod.to_hydro_classes(raw)
    cn = lulc_mod.parameter_raster(hydro, cfg["hydrology"]["curve_numbers"])
    mn = lulc_mod.parameter_raster(hydro, cfg["hydrology"]["manning_n"])
    impervious = (hydro == lulc_mod.HYDRO_ORDER.index("built_up")).astype("float32")

    write_raster(out_dir / "lulc.tif", raw, grid)
    write_raster(out_dir / "hydro_class.tif", hydro.astype("float32"), grid)
    write_raster(out_dir / "curve_number.tif", cn, grid)
    write_raster(out_dir / "manning_n.tif", mn, grid)
    write_raster(out_dir / "impervious.tif", impervious, grid)

    summary = lulc_mod.summarise(raw)
    log.info("LULC (%s): %s", provenance,
             ", ".join("{} {}%".format(k, v) for k, v in list(summary.items())[:5]))
    log.info("Curve number: median %.0f, impervious fraction %.1f%%",
             float(np.median(cn)), 100 * float(impervious.mean()))
    return {"raw": raw, "hydro": hydro, "cn": cn, "manning": mn,
            "impervious": impervious, "provenance": provenance, "summary": summary}


def build_water(cfg, grid, event: str, out_dir: Path) -> dict:
    """SAR water products, including the validation ground-truth flood mask."""
    ev = cfg.event(event)
    s1_dir = cfg.dir("interim", "s1", event)
    scenes = sorted(s1_dir.glob("s1_*_vv.tif"))
    if not scenes:
        log.warning("No Sentinel-1 for %s -- no SAR ground truth. "
                    "(Expected for 2019; see config.)", event)
        return {"available": False,
                "reason": "No Sentinel-1 RTC scenes exist for this event window"}

    dates = [p.stem.split("_")[1] for p in scenes]
    stack = {d: read_raster(p, grid) for d, p in zip(dates, scenes)}
    thr = float(cfg["validation"]["sar_water_threshold_db"])
    chg = float(cfg["validation"]["sar_change_threshold_db"])

    # --- Empirical check on the fixed threshold -------------------------
    # Otsu is the textbook adaptive alternative. It is evaluated here and the
    # result recorded, because on this AOI it FAILS: open water is only ~2% of
    # the scene, so the histogram has no bimodal water/land split and Otsu
    # instead separates two classes of land. Documented rather than silently
    # discarded.
    otsu = {}
    for d, arr in stack.items():
        try:
            otsu[d] = round(water_mod.otsu_water_threshold(arr), 2)
        except Exception as exc:  # noqa: BLE001
            otsu[d] = "failed: {}".format(exc)
    log.info("Otsu thresholds per scene: %s", otsu)
    log.info("Using FIXED threshold %.1f dB -- Otsu (~-10 dB) mis-splits land "
             "because water covers only ~2%% of this AOI.", thr)

    permanent = water_mod.permanent_water_mask(list(stack.values()), thr, 0.8)
    write_raster(out_dir / "permanent_water.tif", permanent.astype("float32"), grid)

    # Soft wetness index per scene -- a model feature.
    for d, arr in stack.items():
        write_raster(out_dir / "sar_wetness_{}.tif".format(d),
                     water_mod.sar_water_index(arr, thr), grid)

    result = {"available": True, "scenes": dates, "otsu_thresholds": otsu,
              "threshold_db": thr, "change_threshold_db": chg,
              "permanent_water_cells": int(permanent.sum()),
              "permanent_water_km2": round(permanent.sum() * grid.cell_area_m2 / 1e6, 3)}

    pre_d, flood_d = ev.get("sar_pre_date"), ev.get("sar_flood_date")
    if pre_d in stack and flood_d in stack:
        fm = water_mod.sar_flood_mask(stack[flood_d], stack[pre_d], thr, chg, permanent)
        write_raster(out_dir / "flood_truth.tif", fm["mask"].astype("float32"), grid)
        write_raster(out_dir / "sar_diff_db.tif", fm["diff_db"], grid)
        result["ground_truth"] = {
            "pre_date": pre_d, "flood_date": flood_d,
            "validation_timestamp": ev.get("validation_timestamp"),
            "flood_cells": fm["n_cells"], "flood_km2": round(fm["area_km2"], 4),
            "flood_pct_of_aoi": round(100 * float(fm["mask"].mean()), 3),
        }
        result["mask"] = fm["mask"]
    else:
        log.warning("Configured SAR pre/flood dates (%s / %s) not in downloaded "
                    "scenes %s -- no ground truth generated.", pre_d, flood_d, dates)
        result["ground_truth"] = None
    return result


def cross_check(terrain_feats: dict, flood_mask: np.ndarray, dem: np.ndarray) -> dict:
    """Independent consistency check: does SAR-detected water sit in low terrain?

    The terrain chain (SRTM) and the flood mask (Sentinel-1) share no input data,
    so agreement between them is genuine evidence that both are working. This is
    reported, not asserted -- if the numbers came out the other way that would be
    a red flag worth chasing.
    """
    if flood_mask is None or flood_mask.sum() == 0:
        return {}
    m = flood_mask
    out = {
        "hand_flood_median_m": round(float(np.median(terrain_feats["hand"][m])), 2),
        "hand_aoi_median_m": round(float(np.median(terrain_feats["hand"])), 2),
        "twi_flood_median": round(float(np.median(terrain_feats["twi"][m])), 2),
        "twi_aoi_median": round(float(np.median(terrain_feats["twi"])), 2),
        "elev_flood_median_m": round(float(np.median(dem[m])), 1),
        "elev_aoi_median_m": round(float(np.median(dem)), 1),
    }
    out["verdict"] = (
        "CONSISTENT: SAR-detected water sits lower and wetter than the AOI average"
        if out["hand_flood_median_m"] < out["hand_aoi_median_m"]
        and out["twi_flood_median"] > out["twi_aoi_median"]
        else "INCONSISTENT -- investigate before trusting the ground truth"
    )
    log.info("Terrain/SAR cross-check: %s", out["verdict"])
    log.info("  HAND flood %.2f m vs AOI %.2f m | TWI flood %.2f vs AOI %.2f",
             out["hand_flood_median_m"], out["hand_aoi_median_m"],
             out["twi_flood_median"], out["twi_aoi_median"])
    return out


def build_ndwi(cfg, grid, event: str, out_dir: Path) -> dict:
    """NDWI for any Sentinel-2 scene with enough clear pixels to be useful."""
    s2_dir = cfg.dir("interim", "s2", event)
    greens = sorted(s2_dir.glob("s2_*_B03.tif"))
    results = []
    for gpath in greens:
        date = gpath.stem.split("_")[1]
        nir_p = s2_dir / "s2_{}_B08.tif".format(date)
        scl_p = s2_dir / "s2_{}_SCL.tif".format(date)
        if not (nir_p.exists() and scl_p.exists()):
            continue
        green = read_raster(gpath, grid)
        nir = read_raster(nir_p, grid)
        scl = read_raster(scl_p, grid)
        clear = water_mod.s2_cloud_mask(scl)
        nd = water_mod.ndwi(green, nir)
        nd[~clear] = np.nan
        write_raster(out_dir / "ndwi_{}.tif".format(date), nd, grid)
        pct = 100 * float(clear.mean())
        water_pct = 100 * float(np.nanmean(nd > 0)) if clear.any() else 0.0
        results.append({"date": date, "clear_pct": round(pct, 1),
                        "ndwi_water_pct": round(water_pct, 2),
                        "usable": pct >= 40})
        log.info("  NDWI %s: %.1f%% clear, %.2f%% water-positive %s",
                 date, pct, water_pct, "" if pct >= 40 else "(TOO CLOUDY to use)")
    usable = [r for r in results if r["usable"]]
    if results and not usable:
        log.warning("No Sentinel-2 scene for %s has >=40%% clear cover. This is "
                    "the monsoon-cloud limitation from Report Section 11, "
                    "measured rather than assumed.", event)
    return {"scenes": results, "usable_count": len(usable)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3: build the feature stack")
    ap.add_argument("--event", default=None)
    args = ap.parse_args()

    cfg = load_config()
    grid = build_grid(cfg)
    stage_banner(log, "STAGE 3 - FEATURE & FUSION LAYER")

    static_dir = cfg.dir("processed", "features", "static")
    terrain_feats = build_terrain(cfg, grid, static_dir)
    lulc_feats = build_lulc(cfg, grid, static_dir)
    dem = terrain_feats["dem"]

    summary = {
        "grid": {"width": grid.width, "height": grid.height,
                 "res_m": grid.resolution_m, "crs": grid.crs,
                 "aoi_km2": round(grid.width * grid.height * grid.cell_area_m2 / 1e6, 2)},
        "terrain": {
            "elev_min_m": round(float(np.nanmin(dem)), 1),
            "elev_max_m": round(float(np.nanmax(dem)), 1),
            "slope_median_deg": round(float(np.median(terrain_feats["slope"])), 2),
            "flowacc_max_cells": int(terrain_feats["flowacc"].max()),
            "flowacc_max_km2": round(float(terrain_feats["flowacc"].max())
                                     * grid.cell_area_m2 / 1e6, 2),
            "drainage_cells": int((terrain_feats["drainage"] > 0).sum()),
            "hand_median_m": round(float(np.median(terrain_feats["hand"])), 2),
            "drainage_threshold_cells": DRAINAGE_THRESHOLD_CELLS,
        },
        "lulc": {"provenance": lulc_feats["provenance"],
                 "class_pct": lulc_feats["summary"],
                 "impervious_pct": round(100 * float(lulc_feats["impervious"].mean()), 2),
                 "curve_number_median": round(float(np.median(lulc_feats["cn"])), 1)},
        "events": {},
    }

    for ev in ([args.event] if args.event else cfg.event_names):
        stage_banner(log, "EVENT: {}".format(ev))
        ev_dir = cfg.dir("processed", "features", ev)
        w = build_water(cfg, grid, ev, ev_dir)
        n = build_ndwi(cfg, grid, ev, ev_dir)
        entry = {"water": {k: v for k, v in w.items() if k != "mask"}, "ndwi": n}
        if w.get("available") and w.get("mask") is not None:
            entry["terrain_sar_cross_check"] = cross_check(terrain_feats, w["mask"], dem)
        summary["events"][ev] = entry

    out = cfg.path("processed", "features_summary.json")
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    stage_banner(log, "STAGE 3 COMPLETE")
    log.info("Summary -> %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage(main, log))

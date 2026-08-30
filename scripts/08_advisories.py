"""Stage 8 -- Reservoir and landslide advisories (Layer 3 + Layer 4, Phase-1b).

Produces, per event:
  * ``data/processed/advisories/<event>/reservoir_advisory.json``
  * ``data/processed/advisories/<event>/landslide_summary.json``
  * ``data/processed/advisories/<event>/landslide_susceptibility.tif``

BOTH OUTPUTS ARE ADVISORY ILLUSTRATIONS, NOT VALIDATED PRODUCTS.
Neither can be scored with the data in this pipeline, and neither carries a
skill score or a confidence figure. The reason is written into each JSON file
so it travels with the data.

Run:
    python scripts/08_advisories.py
    python scripts/08_advisories.py --event kolhapur_2021
    python scripts/08_advisories.py --storage-pct 85   # what-if on dam storage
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
from mrsac_twin.common.grid import build_grid, read_raster, write_raster  # noqa: E402
from mrsac_twin.common.inputs import require_file, run_stage  # noqa: E402
from mrsac_twin.common.logging_utils import get_logger, stage_banner  # noqa: E402
from mrsac_twin.layer3_features import landslide_susceptibility as ls  # noqa: E402
from mrsac_twin.layer4_model import reservoir  # noqa: E402

log = get_logger("stage8.advisories")


def _rain_state(cfg, event: str, at: pd.Timestamp) -> dict:
    """Observed rainfall accumulations as they stood at ``at``."""
    rain_csv = require_file(
        cfg.path("interim", "rain_hourly_{}.csv".format(event)),
        what="hourly rainfall series for '{}'".format(event),
        produced_by="python scripts/01_ingest.py --event {}".format(event))
    hourly = pd.read_csv(rain_csv, index_col=0, parse_dates=True)
    if at not in hourly.index:
        at = hourly.index[hourly.index.get_indexer([at], method="nearest")[0]]
    past = hourly.loc[:at]
    return {
        "at": at,
        "rain_24h": float(past["rain_24h"].iloc[-1]),
        "antecedent_5day_mm": float(past["rain_mm"].iloc[-120:-24].sum()),
    }


def _nowcast_alert_level(cfg, event: str) -> tuple[int, str]:
    """Basin alert level from the existing nowcast, if it has been run."""
    p = cfg.dir("processed", "nowcast", event) / "nowcast.json"
    if not p.exists():
        return 0, "no nowcast product found; assumed Normal (run 05_nowcast.py)"
    d = json.loads(p.read_text(encoding="utf-8"))
    bs = d.get("basin_status", {})
    return int(bs.get("level", 0)), "from nowcast.json ({})".format(bs.get("label"))


def build_reservoir(cfg, event: str, storage_pct: float | None) -> dict:
    ev = cfg.event(event)
    at = pd.Timestamp("{}T12:00:00".format(ev["peak_date"]))
    rain = _rain_state(cfg, event, at)
    level, level_src = _nowcast_alert_level(cfg, event)

    log.info("Rainfall at %s: 24h %.1f mm, antecedent 5-day %.1f mm",
             rain["at"], rain["rain_24h"], rain["antecedent_5day_mm"])
    log.info("Downstream basin alert level: %d (%s)", level, level_src)

    dams = {}
    for key in cfg["reservoirs"]["dams"]:
        adv = reservoir.build_advisory(
            dam_key=key, cfg=cfg,
            rain_24h_mm=rain["rain_24h"],
            antecedent_5day_mm=rain["antecedent_5day_mm"],
            timestamp=str(rain["at"]),
            downstream_alert_level=level,
            current_storage_pct=storage_pct,
        )
        d = adv.to_dict()
        dam_cfg = cfg["reservoirs"]["dams"][key]
        d["dam_location"] = {
            "lat": dam_cfg["lat"], "lon": dam_cfg["lon"],
            "inside_modelled_aoi": dam_cfg["inside_modelled_aoi"],
            "distance_to_aoi_km": dam_cfg["distance_to_aoi_km"],
            "note": ("The dam and its catchment lie OUTSIDE this project's "
                     "120 km2 modelled grid. Inflow is estimated from observed "
                     "AOI rainfall applied to a CONFIGURED catchment area, not "
                     "routed from the project's own DEM."),
        }
        d["downstream_alert_level"] = level
        d["downstream_alert_level_source"] = level_src
        dams[key] = d
        log.info("  %s: %s at %.1f m3/s (storage %.0f%% -> %.0f%%), bound by %s",
                 d["dam"], d["recommended_action"], d["recommended_release_m3s"],
                 d["current_storage_pct"], d["projected_storage_pct"],
                 d["binding_constraint"])

    return {
        "event": event,
        "timestamp": str(rain["at"]),
        "advisory_only": True,
        "validated": False,
        "headline_caveat": (
            "ILLUSTRATIVE DECISION SUPPORT ONLY. There is no real-time reservoir "
            "telemetry in this pipeline -- storage, inflow and outflow for this "
            "dam are held by MKVDC / Water Resources Dept and were not available. "
            "Do not use any number here to operate a gate."
        ),
        "validation_note": (
            "No observed release series exists for these dams in this pipeline, "
            "so this advisory CANNOT be scored. No skill score or confidence "
            "figure is produced, for the same reason the 2019 flood event is "
            "reported as unscoreable."
        ),
        "config_verified": bool(cfg["reservoirs"].get("verified", False)),
        "config_source_note": cfg["reservoirs"].get("source_note", "").strip(),
        "rainfall_inputs": {
            "rain_24h_mm": round(rain["rain_24h"], 2),
            "antecedent_5day_mm": round(rain["antecedent_5day_mm"], 2),
            "source": "IMD 0.25 deg gridded daily -- REAL observed totals",
            "timing_caveat": ("sub-daily distribution of those totals is "
                              "synthetic; see layer1_sources/rtdas_stub.py"),
        },
        "dams": dams,
    }


def build_landslide(cfg, grid, event: str) -> dict:
    ev = cfg.event(event)
    at = pd.Timestamp("{}T12:00:00".format(ev["peak_date"]))
    rain = _rain_state(cfg, event, at)

    sd = cfg.dir("processed", "features", "static")
    slope_p = require_file(
        sd / "slope.tif", what="terrain slope raster",
        produced_by="python scripts/03_features.py")
    hydro_p = require_file(
        sd / "hydro_class.tif", what="land-cover hydrological class raster",
        produced_by="python scripts/03_features.py")
    slope = read_raster(slope_p, grid)
    hydro_class = read_raster(hydro_p, grid).astype("int8")

    res = ls.compute_susceptibility(
        slope_deg=slope,
        hydro_class=hydro_class,
        antecedent_5day_mm=rain["antecedent_5day_mm"],
        intensity_24h_mm=rain["rain_24h"],
        cfg_landslide=cfg["landslide"],
    )

    out_dir = cfg.dir("processed", "advisories", event)
    write_raster(out_dir / "landslide_susceptibility.tif",
                 res["susceptibility"].astype("float32"), grid)

    summary = ls.summarise(
        res["susceptibility"], hydro_class, grid.cell_area_m2,
        list(cfg["landslide"]["class_labels"]),
    )

    for label, s in summary["per_class"].items():
        log.info("  %-11s %6d cells  %7.4f km2  %6.3f%% of AOI  (built-up %d cells)",
                 label, s["cells"], s["area_km2"], s["pct_of_aoi"],
                 s["cells_on_built_up"])

    terrain_note = (
        "MEASURED: this AOI has median slope {:.2f} deg, maximum {:.2f} deg, and "
        "{} cells at or above 20 deg. Shallow-landslide thresholds in the "
        "literature generally start near 20-25 deg, so this floodplain AOI "
        "contains essentially no landslide-prone terrain. Near-zero high "
        "susceptibility is the CORRECT result here, not a model failure. The "
        "landslide risk that matters in Kolhapur district is in the Western "
        "Ghats about 40 km west, outside this grid."
        .format(float(np.median(slope)), float(slope.max()), int((slope >= 20).sum()))
    )
    log.warning(terrain_note)

    return {
        "event": event,
        "timestamp": str(rain["at"]),
        "validated": False,
        "headline_caveat": (
            "UNVALIDATED PROXY. This is a heuristic index overlay of slope, land "
            "cover and rainfall -- NOT a slope-stability model. No factor of "
            "safety, no soil cohesion, no pore pressure, no soil depth."
        ),
        "validation_note": (
            "There is no landslide inventory in this pipeline, so this layer "
            "CANNOT be scored and no skill score is produced. Making it "
            "scoreable requires the GSI Bhukosh landslide inventory (for "
            "ground truth) and InSAR deformation time series (for the "
            "deformation signal), exactly as Report S13 specifies."
        ),
        "method": (
            "Heuristic index overlay after van Westen, Castellanos & Kuriakose "
            "(2008); rainfall trigger in the spirit of Caine (1980) "
            "intensity-duration thresholds. Weights are NOT calibrated for the "
            "Western Ghats."
        ),
        "terrain_finding": terrain_note,
        "rainfall_inputs": {
            "rain_24h_mm": round(rain["rain_24h"], 2),
            "antecedent_5day_mm": round(rain["antecedent_5day_mm"], 2),
            "trigger_level": res["trigger_level"],
            "trigger_explanation": res["trigger_explanation"],
            "source": "IMD 0.25 deg gridded daily -- REAL observed totals",
        },
        "terrain_inputs": {
            "slope_source": "SRTM 30 m (real) via the project DEM, dem.tif",
            "slope_median_deg": round(float(np.median(slope)), 2),
            "slope_max_deg": round(float(slope.max()), 2),
            "cells_ge_20deg": int((slope >= 20).sum()),
            "landcover_source": "ESA WorldCover 10 m v200 (real)",
        },
        "class_labels": list(cfg["landslide"]["class_labels"]),
        "summary": summary,
        "raster": str(out_dir / "landslide_susceptibility.tif"),
        "grid": {"width": grid.width, "height": grid.height,
                 "res_m": grid.resolution_m, "crs": grid.crs,
                 "bounds_wgs84": list(grid.bounds_wgs84())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 8: reservoir + landslide advisories")
    ap.add_argument("--event", default=None)
    ap.add_argument("--storage-pct", type=float, default=None,
                    help="what-if reservoir storage %% (default: config rule-curve target)")
    args = ap.parse_args()

    cfg = load_config()
    grid = build_grid(cfg)
    stage_banner(log, "STAGE 8 - RESERVOIR & LANDSLIDE ADVISORIES")
    log.warning("Both products are ADVISORY ILLUSTRATIONS. Neither is validated "
                "and neither carries a skill score.")

    for event in ([args.event] if args.event else cfg.event_names):
        stage_banner(log, "EVENT: {}".format(event))
        out_dir = cfg.dir("processed", "advisories", event)

        log.info("--- Reservoir advisory ---")
        res = build_reservoir(cfg, event, args.storage_pct)
        (out_dir / "reservoir_advisory.json").write_text(
            json.dumps(res, indent=2, default=str), encoding="utf-8")

        log.info("--- Landslide susceptibility proxy ---")
        lsd = build_landslide(cfg, grid, event)
        (out_dir / "landslide_summary.json").write_text(
            json.dumps(lsd, indent=2, default=str), encoding="utf-8")

        log.info("Written -> %s", out_dir)

    stage_banner(log, "STAGE 8 COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage(main, log))

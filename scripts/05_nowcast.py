"""Stage 5 -- Operational nowcast cycle (Report Section 5, Figure 2).

Produces one complete nowcast product set for a chosen instant:

  * inundation depth rasters at each lead time (0-6 h)
  * KPI values for the dashboard's top row
  * the ranked alert feed
  * the rainfall / river-stage / inundation time series

Everything is written to ``data/processed/nowcast/<event>/`` and is what the API
(Layer 5) and dashboard (Layer 6) read. The dashboard contains NO hard-coded
numbers -- if this stage has not run, it says so rather than inventing values.

THE ASSIMILATION LOOP (Report S5, "what makes this genuinely a digital twin")
----------------------------------------------------------------------------
Unlike the validation script -- which deliberately restarts the model at every
frame so no information leaks backwards -- this stage carries water depth
forward from one timestep to the next via ``hydro.simulate(initial_depth_m=...)``.
The model's internal STATE persists and is updated by each new observation,
rather than only its output being regenerated. That is the distinction the
report draws between a digital twin and a scheduled forecast job.

Run:
    python scripts/05_nowcast.py                            # 2021 event peak
    python scripts/05_nowcast.py --at 2021-07-24T12:00:00
    python scripts/05_nowcast.py --event kolhapur_2019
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
from mrsac_twin.layer4_model import hydro  # noqa: E402
from mrsac_twin.layer5_api import alerts as alert_mod  # noqa: E402

log = get_logger("stage5.nowcast")


def load_static(cfg, grid, event) -> dict:
    """Load the static feature stack for one event onto the analysis grid.

    Raises :class:`MissingInputError` if stage 3 has not run, rather than
    silently returning an empty dict that would fail later inside the model.
    """
    require_file(
        cfg.dir("processed", "features", "static") / "filled.tif",
        what="terrain feature stack",
        produced_by="python scripts/03_features.py")
    sd = cfg.dir("processed", "features", "static")
    ed = cfg.dir("processed", "features", event)
    feats = {}
    for n in ["dem", "filled", "slope", "twi", "hand", "curve_number",
              "manning_n", "impervious", "lulc", "drainage"]:
        p = sd / "{}.tif".format(n)
        if p.exists():
            feats[n] = read_raster(p, grid)
    p = ed / "permanent_water.tif"
    if p.exists():
        feats["permanent_water"] = read_raster(p, grid)
    return feats


def run_cycle(cfg, grid, event: str, at: str) -> dict:
    stage_banner(log, "NOWCAST CYCLE - {} at {}".format(event, at))
    feats = load_static(cfg, grid, event)
    rain_csv = require_file(
        cfg.path("interim", "rain_hourly_{}.csv".format(event)),
        what="hourly rainfall series for '{}'".format(event),
        produced_by="python scripts/01_ingest.py --event {}".format(event))
    hourly = pd.read_csv(rain_csv, index_col=0, parse_dates=True)
    ts = pd.Timestamp(at)
    if ts not in hourly.index:
        ts = hourly.index[hourly.index.get_indexer([ts], method="nearest")[0]]
        log.info("Snapped to nearest available timestep: %s", ts)

    out_dir = cfg.dir("processed", "nowcast", event)
    leads = list(cfg["nowcast"]["lead_times_h"])
    # NOTE: the depth threshold is NOT read here -- hydro.simulate() takes it
    # straight from cfg["hydrology"], so a local copy would be a second source
    # of truth waiting to drift.

    # ---- Spin-up: assimilate the 12 hours leading up to "now" ------------
    # Starting cold at `now` would ignore water already on the ground. The twin
    # carries state, so we march the model up to the present first.
    state_depth = None
    spinup = 12
    for h in range(spinup, 0, -1):
        t = ts - pd.Timedelta(hours=h)
        if t not in hourly.index:
            continue
        row = hourly.loc[t]
        ant = float(hourly.loc[:t, "rain_mm"].iloc[-120:-24].sum())
        r = hydro.simulate(float(row["rain_1h"]), feats, cfg["hydrology"], ant,
                           initial_depth_m=state_depth)
        state_depth = r["depth_m"]

    now_row = hourly.loc[ts]
    ant_now = float(hourly.loc[:ts, "rain_mm"].iloc[-120:-24].sum())
    now = hydro.simulate(float(now_row["rain_1h"]), feats, cfg["hydrology"],
                         ant_now, initial_depth_m=state_depth)
    write_raster(out_dir / "depth_lead_00h.tif", now["depth_m"], grid)
    log.info("t+0h : rain %.2f mm/h, flooded %.3f km2, max depth %.2f m",
             float(now_row["rain_1h"]), now["flooded_cells"] * 900 / 1e6,
             now["max_depth_m"])

    # ---- Forward nowcast --------------------------------------------------
    # Rainfall beyond "now" is taken from the record, because this is a
    # RETROSPECTIVE run over an archived event. In live operation this is where
    # an IMD/radar quantitative precipitation forecast would be substituted --
    # the pipeline has no other dependency on knowing the future.
    depth = now["depth_m"]
    frames = {0: {"depth": depth, "area_km2": now["flooded_cells"] * 900 / 1e6,
                  "max_depth_m": float(now["max_depth_m"])}}
    for lead in leads:
        t = ts + pd.Timedelta(hours=lead)
        rain_next = float(hourly.loc[t, "rain_1h"]) if t in hourly.index else 0.0
        r = hydro.simulate(rain_next, feats, cfg["hydrology"], ant_now,
                           initial_depth_m=depth)
        depth = r["depth_m"]
        write_raster(out_dir / "depth_lead_{:02d}h.tif".format(lead), depth, grid)
        area = r["flooded_cells"] * 900 / 1e6
        frames[lead] = {"area_km2": area, "max_depth_m": float(r["max_depth_m"]),
                        "rain_mm": rain_next}
        log.info("t+%dh : rain %.2f mm/h, flooded %.3f km2, max depth %.2f m",
                 lead, rain_next, area, r["max_depth_m"])

    peak_area = max(f["area_km2"] for f in frames.values())

    # ---- KPIs (Report S8.1, the four-number top row) ---------------------
    stage_now = float(now_row.get("river_stage_m", np.nan))
    past3 = hourly.loc[:ts, "river_stage_m"]
    trend3 = float(stage_now - past3.iloc[-4]) if len(past3) >= 4 else 0.0

    state = {
        "rain_1h": float(now_row["rain_1h"]),
        "rain_3h": float(now_row["rain_3h"]),
        "rain_24h": float(now_row["rain_24h"]),
        "river_stage_m": stage_now,
        "river_trend_3h": trend3,
        "predicted_inundation_km2": peak_area,
        "lead_hours": max(leads),
    }
    active = alert_mod.build_alerts(state, cfg, str(ts))
    status = alert_mod.basin_status(active)

    kpis = {
        "rainfall_intensity_mmhr": {
            "value": round(state["rain_1h"], 1), "unit": "mm/hr",
            "sub": "3h total {:.1f} mm - Panchganga catchment".format(state["rain_3h"]),
            "provenance": "IMD gridded daily total, observed; sub-daily timing modelled"},
        "river_stage_m": {
            "value": round(stage_now, 2), "unit": "m",
            "sub": "{:+.2f} m in 3 h - warning level {:.1f} m".format(
                trend3, cfg["alerts"]["river_stage"]["warning_level_m"]),
            "provenance": "Modelled linear-reservoir proxy, not a WRD gauge reading"},
        "predicted_peak_inundation_km2": {
            "value": round(peak_area, 2), "unit": "sq. km",
            "sub": "peak over next {} h".format(max(leads)),
            "provenance": "Phase-1 physics model (see validation caveats)"},
        "model_confidence": {
            "value": None, "unit": "CSI",
            "sub": "see data/processed/validation_report.json",
            "provenance": "Measured back-test skill, not a placeholder score"},
    }
    # Wire the confidence KPI to the REAL measured skill if a back-test exists.
    vpath = cfg.path("processed", "validation_report.json")
    if vpath.exists():
        try:
            vr = json.loads(vpath.read_text(encoding="utf-8"))
            ev = vr.get("events", {}).get(event, {})
            if ev.get("scored"):
                csi = ev["scores"]["physics (SCS-CN + CA routing)"]["csi"]
                kpis["model_confidence"]["value"] = round(float(csi), 4)
                kpis["model_confidence"]["sub"] = (
                    "back-tested CSI vs 2021 SAR extent - LOW, see README")
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read validation report: %s", exc)

    # ---- Time series for the dashboard chart -----------------------------
    win = hourly.loc[ts - pd.Timedelta(hours=48): ts + pd.Timedelta(hours=max(leads))]
    series = {
        "timestamps": [str(t) for t in win.index],
        "rain_mm": [float(v) for v in win["rain_1h"]],
        "river_stage_m": [float(v) for v in win["river_stage_m"]],
        "now_index": int(win.index.get_indexer([ts])[0]),
        "forecast_area_km2": {str(k): round(v["area_km2"], 3) for k, v in frames.items()},
    }

    product = {
        "event": event,
        "timestamp": str(ts),
        "generated": str(pd.Timestamp.now()),
        "basin_status": {"level": int(status), "label": status.label,
                         "colour": status.colour},
        "kpis": kpis,
        "alerts": [a.to_dict() for a in active],
        "lead_times_h": [0] + leads,
        "frames": {str(k): {kk: vv for kk, vv in v.items() if kk != "depth"}
                   for k, v in frames.items()},
        "series": series,
        "grid": {"width": grid.width, "height": grid.height,
                 "bounds_wgs84": list(grid.bounds_wgs84()),
                 "crs": grid.crs, "res_m": grid.resolution_m},
        "depth_classes_m": cfg["hydrology"]["depth_classes_m"],
        "data_provenance": {
            "dem": "SRTM 30m (open substitute for MRSAC DEM)",
            "lulc": "ESA WorldCover 10m v200 (open substitute for MRSAC LULC)",
            "rainfall": "IMD Pune 0.25deg gridded daily - REAL",
            "sar": "Sentinel-1 RTC gamma0 via Planetary Computer - REAL",
            "stations": "SYNTHETIC stand-in - RTDAS not available",
        },
        "disclaimer": ("PROTOTYPE FOR INTERNAL MRSAC EVALUATION - NOT FOR "
                       "PUBLIC EMERGENCY USE. Back-tested skill is low; see "
                       "validation_report.json and the README."),
    }

    path = out_dir / "nowcast.json"
    path.write_text(json.dumps(product, indent=2, default=str), encoding="utf-8")
    log.info("Basin status: %s | %d active alert(s)", status.label, len(active))
    for a in active:
        log.info("   [%s] %s", a.level_label, a.title)
    log.info("Nowcast product -> %s", path)
    return product


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5: run one nowcast cycle")
    ap.add_argument("--event", default="kolhapur_2021")
    ap.add_argument("--at", default=None, help="ISO timestamp; defaults to event peak")
    args = ap.parse_args()

    cfg = load_config()
    grid = build_grid(cfg)
    at = args.at or "{}T12:00:00".format(cfg.event(args.event)["peak_date"])
    run_cycle(cfg, grid, args.event, at)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage(main, log))

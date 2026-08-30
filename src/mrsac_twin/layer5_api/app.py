"""Decision-support API -- Report Section 4, Layer 5.

"packages model outputs (a flood map, an alert level, station readings) into a
clean, standard format (a REST/JSON API) that any application -- the dashboard
built in this project, or eventually IEMS -- can read."

This is the seam that Report Section 13 relies on: because the dashboard talks
to this API rather than reaching into the model, IEMS (Component 3.1) can later
consume the same endpoints without any part of Layers 1-4 being rebuilt.

Endpoints
---------
GET /health                     service and data-availability check
GET /events                     configured events and what data exists for each
GET /nowcast/{event}            full nowcast product (KPIs, alerts, series)
GET /nowcast/{event}/raster     inundation depth at a lead time, as GeoJSON-ish
                                bounds + a downsampled matrix for web display
GET /alerts/{event}             ranked alert feed only
GET /stations/{event}           station registry and latest readings
GET /validation                 measured back-test skill scores
GET /provenance                 what is real vs synthetic in this build
GET /reservoir/{event}          dam release advisory (ILLUSTRATIVE - no telemetry)
GET /landslide/{event}          landslide susceptibility proxy (UNVALIDATED)
GET /landslide/{event}/raster   susceptibility classes as a display matrix

Run:
    uvicorn mrsac_twin.layer5_api.app:app --reload --port 8000
    (or: python scripts/run_api.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from ..common.config import load_config
from ..common.grid import build_grid, read_raster
from ..common.logging_utils import get_logger

log = get_logger("layer5.api")

TAGS_METADATA = [
    {"name": "service",
     "description": "Service health and what the pipeline has actually produced."},
    {"name": "nowcast",
     "description": ("Pluvial flood nowcast: inundation depth, KPIs, alerts and "
                     "time series. Back-tested skill is LOW -- see /validation "
                     "before quoting any figure from here.")},
    {"name": "advisories",
     "description": ("Phase-1b decision-support advisories. **Both are "
                     "unvalidated and carry no skill score**, because neither "
                     "has ground truth in this pipeline. Every response includes "
                     "`validated: false` and a `headline_caveat`.")},
    {"name": "evidence",
     "description": ("Measured back-test scores and the real-vs-synthetic "
                     "provenance record. Read these before trusting anything "
                     "else the API returns.")},
]

app = FastAPI(
    title="MRSAC Kolhapur Pluvial-Flood Nowcasting Digital Twin - Phase 1",
    summary=("Decision-support API for a Phase-1 proof-of-concept flood "
             "nowcasting digital twin over Kolhapur city."),
    description=(
        "**PROTOTYPE FOR INTERNAL MRSAC EVALUATION - NOT FOR PUBLIC EMERGENCY "
        "USE.** It is not a substitute for the state's official warning "
        "systems.\n\n"
        "Three things every consumer of this API should know before using it:\n\n"
        "1. **Measured skill is low.** The flood model's back-tested CSI against "
        "the single available SAR observation is 0.0039, below a naive "
        "runoff-threshold baseline. `GET /validation` returns the real numbers "
        "and the diagnosis of why.\n"
        "2. **Some inputs are synthetic stand-ins**, not observations -- the "
        "RTDAS station feed, sub-daily rainfall timing and river stage among "
        "them. `GET /provenance` enumerates exactly what is real and what is "
        "not.\n"
        "3. **The two advisory endpoints are illustrations of a mechanism**, not "
        "operational products. Neither can be scored with the data available "
        "here, so neither reports a confidence figure."
    ),
    version="0.2.0",
    openapi_tags=TAGS_METADATA,
    contact={"name": "MRSAC internship Phase-1 prototype"},
)

CFG = load_config()
GRID = build_grid(CFG)


def _require_known_event(event: str) -> str:
    """404 on an event name that is not configured, listing the valid ones.

    Without this an unknown event fell through to a "file not found" message
    that told the caller to run a pipeline stage for an event that does not
    exist -- confidently wrong advice. Distinguishing "no such event" from
    "event exists but that stage has not run" matters.
    """
    if event not in CFG.event_names:
        raise HTTPException(
            status_code=404,
            detail=("Unknown event '{}'. Configured events: {}. "
                    "Events are defined in config/kolhapur.yaml.".format(
                        event, ", ".join(CFG.event_names))),
        )
    return event


def _nowcast_path(event: str) -> Path:
    return CFG.dir("processed", "nowcast", event) / "nowcast.json"


def _load_nowcast(event: str) -> dict:
    p = _nowcast_path(event)
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail=("No nowcast product for '{}'. Run: "
                    "python scripts/05_nowcast.py --event {}".format(event, event)),
        )
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health", tags=["service"], summary="Service health and stage status",
         response_description="Which pipeline stages have produced output")
def health() -> dict:
    """Service status plus which pipeline stages have actually produced output."""
    stages = {
        "ingest_manifest": CFG.path("interim", "ingest_manifest.json").exists(),
        "features_summary": CFG.path("processed", "features_summary.json").exists(),
        "validation_report": CFG.path("processed", "validation_report.json").exists(),
        "sensitivity_report": CFG.path("processed", "sensitivity_report.json").exists(),
    }
    nowcasts = {e: _nowcast_path(e).exists() for e in CFG.event_names}
    advisories = {
        e: {
            "reservoir": _advisory_path(e, "reservoir_advisory.json").exists(),
            "landslide": _advisory_path(e, "landslide_summary.json").exists(),
        }
        for e in CFG.event_names
    }
    return {
        "status": "ok",
        "phase": 1,
        "aoi": CFG.bbox.as_tuple(),
        "grid": {"width": GRID.width, "height": GRID.height,
                 "res_m": GRID.resolution_m, "crs": GRID.crs},
        "pipeline_outputs": stages,
        "nowcasts_available": nowcasts,
        "advisories_available": advisories,
        "disclaimer": "Prototype - not for public emergency use.",
    }


@app.get("/events", tags=["service"], summary="Configured events and their data",
         response_description="Per-event windows, SAR availability and readiness")
def events() -> dict:
    out = {}
    for name in CFG.event_names:
        ev = dict(CFG.event(name))
        ev["nowcast_available"] = _nowcast_path(name).exists()
        ev["ground_truth_available"] = bool(ev.get("sar_truth_available"))
        out[name] = ev
    return out


@app.get("/nowcast/{event}", tags=["nowcast"],
         summary="Full nowcast product (KPIs, alerts, series)",
         responses={404: {"description": "Unknown event, or nowcast not yet generated"}})
def nowcast(event: str) -> dict:
    """Complete nowcast product for one event.

    Includes the four dashboard KPIs, the ranked alert feed, per-lead-time
    inundation areas and the rainfall / river-stage series. The
    `model_confidence` KPI carries the REAL measured back-test CSI, not a
    placeholder -- it is low, deliberately, and `/validation` explains why.
    """
    _require_known_event(event)
    return _load_nowcast(event)


@app.get("/nowcast/{event}/raster", tags=["nowcast"],
         summary="Inundation depth as a display matrix",
         responses={404: {"description": "Unknown event, or no raster at that lead time"},
                    422: {"description": "lead_h or max_size outside the allowed range"}})
def nowcast_raster(
    event: str,
    lead_h: int = Query(0, ge=0, le=24),
    max_size: int = Query(256, ge=32, le=1024),
) -> dict:
    """Inundation depth at a lead time, downsampled for browser display.

    Returns the depth matrix plus geographic bounds so a web map can overlay it
    without the client needing any geospatial library.
    """
    _require_known_event(event)
    path = CFG.dir("processed", "nowcast", event) / "depth_lead_{:02d}h.tif".format(lead_h)
    if not path.exists():
        raise HTTPException(404, "No raster for lead {}h. Available: {}".format(
            lead_h, sorted(p.stem for p in path.parent.glob("depth_lead_*.tif"))))
    arr = read_raster(path, GRID)

    step = max(1, int(np.ceil(max(arr.shape) / max_size)))
    small = arr[::step, ::step]
    small = np.nan_to_num(small, nan=0.0)

    return {
        "event": event,
        "lead_h": lead_h,
        "shape": list(small.shape),
        "downsample_factor": step,
        "bounds_wgs84": list(GRID.bounds_wgs84()),
        "units": "metres of water depth",
        "depth_classes_m": CFG["hydrology"]["depth_classes_m"],
        "max_depth_m": float(small.max()),
        "flooded_km2": float((arr >= CFG["hydrology"]["min_depth_m"]).sum())
        * GRID.cell_area_m2 / 1e6,
        "data": [[round(float(v), 3) for v in row] for row in small],
    }


@app.get("/alerts/{event}", tags=["nowcast"],
         summary="Ranked alert feed and basin status",
         responses={404: {"description": "Unknown event, or nowcast not yet generated"}})
def alerts(event: str) -> dict:
    """Active alerts, most severe first.

    Every alert pairs its severity colour with an icon and a text label, so
    colour is never the sole carrier of meaning, and carries a `synthetic`
    flag naming whether the data behind it is observed.
    """
    _require_known_event(event)
    p = _load_nowcast(event)
    return {"event": event, "timestamp": p["timestamp"],
            "basin_status": p["basin_status"], "alerts": p["alerts"]}


@app.get("/stations/{event}", tags=["nowcast"],
         summary="Station registry and latest readings (SYNTHETIC)",
         responses={404: {"description": "Unknown event, or station feed not generated"}})
def stations(event: str, at: str | None = None) -> dict:
    """Station registry with the reading nearest ``at`` (default: nowcast time)."""
    _require_known_event(event)
    path = CFG.path("interim", "stations_{}.csv".format(event))
    if not path.exists():
        raise HTTPException(404, "No station feed for '{}'. Run scripts/01_ingest.py".format(event))
    df = pd.read_csv(path, parse_dates=["timestamp"])

    if at is None and _nowcast_path(event).exists():
        at = _load_nowcast(event)["timestamp"]
    ts = pd.Timestamp(at) if at else df["timestamp"].max()
    idx = (df["timestamp"] - ts).abs().groupby(df["station_id"]).idxmin()
    latest = df.loc[idx]

    return {
        "event": event,
        "at": str(ts),
        "synthetic": True,
        "warning": ("These are SYNTHETIC stand-in readings. MRSAC's real RTDAS "
                    "feed (249 stations) was not available for this build."),
        "stations": [
            {"station_id": r.station_id, "name": r.name, "lon": float(r.lon),
             "lat": float(r.lat), "kind": r.kind, "value": round(float(r.value), 2),
             "unit": r.unit, "timestamp": str(r.timestamp), "synthetic": True}
            for r in latest.itertuples()
        ],
    }


@app.get("/validation", tags=["evidence"],
         summary="Measured back-test skill scores",
         responses={404: {"description": "Back-test has not been run"}})
def validation() -> dict:
    p = CFG.path("processed", "validation_report.json")
    if not p.exists():
        raise HTTPException(404, "No validation report. Run scripts/06_validate.py")
    report = json.loads(p.read_text(encoding="utf-8"))
    s = CFG.path("processed", "sensitivity_report.json")
    if s.exists():
        report["sensitivity"] = json.loads(s.read_text(encoding="utf-8"))
    return report


def _advisory_path(event: str, name: str) -> Path:
    return CFG.dir("processed", "advisories", event) / name


def _load_advisory(event: str, name: str, label: str) -> dict:
    """Load an advisory product, 404-ing with actionable guidance if absent."""
    _require_known_event(event)
    p = _advisory_path(event, name)
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail=("No {} for '{}'. Run: python scripts/08_advisories.py "
                    "--event {}".format(label, event, event)),
        )
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/reservoir/{event}", tags=["advisories"],
         summary="Dam release advisory (ILLUSTRATIVE - no telemetry)",
         responses={404: {"description": "Unknown event, or advisory not yet generated"}})
def reservoir_advisory(event: str) -> dict:
    """Dam release advisory.

    ILLUSTRATIVE DECISION SUPPORT ONLY. There is no real-time reservoir
    telemetry in this pipeline; storage, inflow and outflow figures are
    stand-ins named in each dam's ``synthetic_inputs``. The response carries
    ``advisory_only: true`` and ``validated: false`` so a consumer cannot treat
    it as operational guidance.
    """
    return _load_advisory(event, "reservoir_advisory.json", "reservoir advisory")


@app.get("/landslide/{event}", tags=["advisories"],
         summary="Landslide susceptibility proxy (UNVALIDATED)",
         responses={404: {"description": "Unknown event, or advisory not yet generated"}})
def landslide_advisory(event: str) -> dict:
    """Rainfall-triggered landslide susceptibility proxy.

    UNVALIDATED. A heuristic index overlay of slope, land cover and rainfall --
    not a slope-stability model. No landslide inventory exists in this pipeline,
    so no skill score is produced and none can be.
    """
    return _load_advisory(event, "landslide_summary.json", "landslide summary")


@app.get("/landslide/{event}/raster", tags=["advisories"],
         summary="Susceptibility classes as a display matrix",
         responses={404: {"description": "Unknown event, or raster not yet generated"},
                    422: {"description": "max_size outside the allowed range"}})
def landslide_raster(
    event: str,
    max_size: int = Query(256, ge=32, le=1024),
) -> dict:
    """Susceptibility classes downsampled for browser display.

    Downsampling uses a MAXIMUM, not a mean: averaging class indices would
    dilute a small high-susceptibility patch into invisibility, which is the
    opposite of what a hazard layer should do.
    """
    _require_known_event(event)
    path = _advisory_path(event, "landslide_susceptibility.tif")
    if not path.exists():
        raise HTTPException(404, "No landslide raster for '{}'. Run "
                            "scripts/08_advisories.py --event {}".format(event, event))
    arr = read_raster(path, GRID)
    summary = _load_advisory(event, "landslide_summary.json", "landslide summary")

    step = max(1, int(np.ceil(max(arr.shape) / max_size)))
    a = np.nan_to_num(arr, nan=0.0)
    h = (a.shape[0] // step) * step
    w = (a.shape[1] // step) * step
    small = a[:h, :w].reshape(h // step, step, w // step, step).max(axis=(1, 3))

    return {
        "event": event,
        "validated": False,
        "headline_caveat": summary.get("headline_caveat"),
        "shape": list(small.shape),
        "downsample_factor": step,
        "downsample_method": "maximum (a hazard layer must not be averaged away)",
        "bounds_wgs84": list(GRID.bounds_wgs84()),
        "class_labels": summary.get("class_labels"),
        "summary": summary.get("summary", {}).get("per_class", {}),
        "data": [[int(v) for v in row] for row in small],
    }


@app.get("/provenance", tags=["evidence"],
         summary="What is real observed data and what is a stand-in")
def provenance() -> dict:
    """What in this build is real data, and what is a stand-in.

    Exposed as an endpoint so the distinction travels with the data to any
    consumer, rather than living only in a README nobody reads.
    """
    return {
        "real_observed": {
            "dem": "SRTM 1-arcsec (30 m), AWS Terrain Tiles open mirror",
            "land_cover": "ESA WorldCover 10 m v200 (2021)",
            "rainfall_daily": "IMD Pune 0.25 deg gridded daily - the report's named source",
            "sentinel_1": "Sentinel-1 RTC gamma0, terrain-corrected, via Planetary Computer",
            "sentinel_2": "Sentinel-2 L2A surface reflectance",
            "flood_ground_truth": "Derived from Sentinel-1 pre/post differencing (2021 only)",
        },
        "synthetic_stand_ins": {
            "rtdas_stations": "MRSAC RTDAS unavailable - station feed is synthetic",
            "sub_daily_rainfall_timing": ("IMD gives DAILY totals; hourly "
                                          "distribution is a design hyetograph"),
            "river_stage": "Conceptual linear-reservoir proxy - NOT a WRD gauge reading",
            "reservoir_storage_inflow_outflow": (
                "No MKVDC/WRD telemetry. Dam storage is a seasonal rule-curve "
                "target; capacity, catchment area, max outflow and downstream "
                "safe conveyance are unverified config estimates. See "
                "layer4_model/reservoir.py"),
        },
        "unvalidated_proxies": {
            "reservoir_release_advisory": (
                "Rule-based ILLUSTRATION of release logic. No observed release "
                "series exists to score against, so no skill score is produced. "
                "The dam lies ~45 km OUTSIDE the modelled AOI; inflow is "
                "estimated from observed AOI rainfall over a CONFIGURED "
                "catchment area, not routed from this project's DEM."),
            "landslide_susceptibility": (
                "Heuristic index overlay of slope + land cover + rainfall. NOT a "
                "slope-stability model: no factor of safety, cohesion, soil "
                "depth or pore pressure. No GSI Bhukosh inventory and no InSAR "
                "in this pipeline, so it CANNOT be scored. Measured: this AOI "
                "has max slope 17.7 deg and zero cells above 20 deg, so it "
                "contains essentially no landslide-prone terrain."),
        },
        "substituted_for_mrsac_internal": {
            "dem": "SRTM 30 m replaces MRSAC's DEM/UAV terrain",
            "lulc": "ESA WorldCover replaces MRSAC's LULC",
        },
        "not_available_at_all": {
            "2019_flood_extent": ("No Sentinel-1 GRD or SLC exists over Kolhapur "
                                  "during the 2019 monsoon; earliest 2019 GRD is "
                                  "2019-10-07. The 2019 event cannot be validated."),
            "reservoir_telemetry": ("MKVDC/WRD storage, inflow and gate-outflow "
                                    "records. Without these the release advisory "
                                    "cannot become operational."),
            "landslide_inventory_and_insar": ("GSI Bhukosh inventory (ground "
                                              "truth) and InSAR deformation time "
                                              "series. Without these the "
                                              "susceptibility layer cannot be "
                                              "scored."),
        },
        "disclaimer": "Prototype for internal MRSAC evaluation - not for public emergency use.",
    }


# ---------------------------------------------------------------------------
# Static web client (Layer 6, second client)
# ---------------------------------------------------------------------------
# A hand-built HTML/CSS/JS front end for this same API, served from /ui so it
# shares the origin (no CORS, no second process, no extra port). This is an
# ADDITION: every route above is untouched, and the Streamlit dashboard remains
# the proven fallback client.
#
# The mount is declared last, after all API routes, so it can never shadow one.
_WEB_DIR = Path(__file__).resolve().parents[1] / "layer6_dashboard" / "web"
if _WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_WEB_DIR), html=True), name="ui")
    log.info("Web client mounted at /ui from %s", _WEB_DIR)
else:  # pragma: no cover - only if the folder is deleted
    log.warning("Web client directory not found at %s; /ui not mounted", _WEB_DIR)

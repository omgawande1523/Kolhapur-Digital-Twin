"""Reservoir / dam release advisory -- Layer 4, added Phase-1b.

================================================================================
  THIS IS A DECISION-SUPPORT ILLUSTRATION, NOT AN OPERATIONAL SYSTEM.
  DO NOT USE ANY NUMBER IT PRODUCES TO OPERATE A GATE.
================================================================================

WHY IT CANNOT BE OPERATIONAL
----------------------------
Real reservoir operation needs live telemetry -- current storage, measured
inflow, current gate outflow, and the downstream rating curve. All of that sits
with MKVDC / the Water Resources Department, and none of it was available for
this build. That is the same institutional access gap the README already records
for RTDAS and for reservoir-release data.

So this module answers a narrower, honest question: *given a documented rule
curve and a rainfall-driven inflow estimate, what would a simple, explainable
release rule recommend, and why?* It exists to demonstrate the mechanism and the
constraint logic, so that swapping in real telemetry is a data change rather than
a rebuild.

TWO STRUCTURAL LIMITATIONS THAT ARE NOT FIXABLE WITH BETTER CODE
----------------------------------------------------------------
1. **The dam is outside the modelled domain.** Radhanagari Dam sits at roughly
   16.40 N, 73.97 E -- about 45 km south-west of this project's 120 km2 AOI over
   Kolhapur city. Its upstream catchment is therefore *not in the grid at all*,
   and no per-cell runoff field exists for it. This module cannot and does not
   route the project's own DEM-based runoff into the dam.

   What it does instead: it reuses the **SCS Curve Number method already
   implemented in hydro.py** (``amc_adjusted_cn`` + ``scs_runoff``), driven by
   the **real observed IMD rainfall** for the event, applied to a **configured**
   catchment area and curve number. The rainfall is real; the catchment geometry
   is a config figure, not a derived one. That distinction is carried in
   ``synthetic_inputs`` on every output.

2. **There is no downstream hydraulic routing.** Report S2.1 scopes this project
   to pluvial flooding; there is no river-routing model. So the rule *cannot*
   simulate what a given release does to downstream stage. The requirement that
   a release must not itself worsen downstream flooding is therefore enforced
   the only defensible way available: by a hard cap at the configured downstream
   safe-conveyance capacity, plus a refusal to increase release at all while the
   basin nowcast is already at Warning or above. That is a *constraint*, not a
   simulation, and it is labelled as such.

WHAT IS REAL vs WHAT IS A STAND-IN
-----------------------------------
REAL       : the rainfall driving the inflow estimate (IMD 0.25 deg gridded
             daily, observed); the SCS-CN runoff method (shared with hydro.py);
             the basin alert level from the nowcast.
STAND-IN   : current storage (no telemetry -- a seasonal rule-curve target is
             substituted); catchment area and curve number; dam capacity
             figures; maximum outflow; downstream safe conveyance. Every one of
             these is named in the ``synthetic_inputs`` list of the output.

NO VALIDATION IS POSSIBLE HERE. There is no observed release series to score
against, so this module produces **no skill score and no confidence figure** --
exactly as the flood back-test refuses to score the 2019 event.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from ..common.logging_utils import get_logger
from . import hydro

log = get_logger("layer4.reservoir")

# Every output carries this so a consumer cannot mistake it for telemetry.
ADVISORY_ONLY = True

SECONDS_PER_HOUR = 3600.0
MCM_PER_M3 = 1e-6  # cubic metres -> million cubic metres


@dataclass
class ReleaseAdvisory:
    """One dam's advisory for one instant. Field names match the API contract."""

    dam: str
    timestamp: str
    # -- storage state
    current_storage_mcm: float
    current_storage_pct: float
    live_storage_mcm: float
    dead_storage_mcm: float
    flood_cushion_mcm: float
    # -- flux
    forecast_inflow_m3s: float
    forecast_inflow_volume_mcm: float
    recommended_release_m3s: float
    recommended_release_volume_mcm: float
    projected_storage_mcm: float
    projected_storage_pct: float
    # -- decision
    recommended_action: str
    reason: str
    binding_constraint: str
    downstream_capacity_m3s: float
    max_outflow_m3s: float
    gates_recommendation: str
    # -- honesty
    advisory_only: bool = True
    validated: bool = False
    validation_note: str = (
        "No observed release series exists for this dam in this pipeline, so this "
        "advisory CANNOT be scored and carries no skill score or confidence value."
    )
    synthetic_inputs: list[str] = field(default_factory=list)
    real_inputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_inflow(
    rain_24h_mm: float,
    antecedent_5day_mm: float,
    catchment_area_km2: float,
    curve_number: float,
    horizon_h: float = 24.0,
) -> dict:
    """Rainfall -> reservoir inflow, reusing hydro.py's SCS-CN implementation.

    Deliberately calls the *same* functions the flood model uses, rather than
    reimplementing runoff, so the two cannot drift apart. The antecedent-moisture
    adjustment matters as much here as it does downstream: a saturated Ghat
    catchment converts far more of a storm into inflow.

    Returns mean inflow over the horizon in m3/s plus the volume in Mm3.
    """
    cn2 = np.full((1, 1), float(curve_number), dtype="float32")
    cn = hydro.amc_adjusted_cn(cn2, antecedent_5day_mm)
    runoff_mm = float(hydro.scs_runoff(rain_24h_mm, cn)[0, 0])

    # depth (mm) over area (km2) -> volume (m3)
    volume_m3 = (runoff_mm / 1000.0) * (catchment_area_km2 * 1e6)
    inflow_m3s = volume_m3 / (horizon_h * SECONDS_PER_HOUR) if horizon_h > 0 else 0.0

    return {
        "runoff_mm": runoff_mm,
        "cn_used": float(cn[0, 0]),
        "inflow_volume_m3": volume_m3,
        "inflow_volume_mcm": volume_m3 * MCM_PER_M3,
        "inflow_m3s": inflow_m3s,
    }


def _clamp_storage(storage_mcm: float, dead_mcm: float, gross_mcm: float) -> float:
    """Storage can never leave the physical range [dead storage, gross capacity]."""
    return float(min(max(storage_mcm, dead_mcm), gross_mcm))


def recommend_release(
    dam_cfg: dict,
    advisory_cfg: dict,
    inflow_m3s: float,
    current_storage_mcm: float,
    horizon_h: float,
    downstream_alert_level: int = 0,
) -> dict:
    """The rule curve. Deliberately simple, stepped, and fully explainable.

    The logic, in order of precedence (each step can only *reduce* the release):

    1. **Storage pressure.** Project storage forward over the horizon assuming
       zero release. If the projection would eat into the configured flood
       cushion, a pre-release is indicated; how far past the cushion it goes
       decides between a gradual and a high release.
    2. **Downstream safety cap.** The release is capped at the configured
       downstream safe-conveyance capacity. This is the constraint that stands
       in for a hydraulic simulation we cannot run.
    3. **Physical cap.** The release is capped at the dam's maximum outflow.
    4. **Downstream veto.** If the basin nowcast is already at Warning or above,
       the advisory refuses to *increase* release at all and recommends holding,
       because adding water to an already-flooding downstream reach is the one
       outcome the whole module exists to avoid.
    5. **Mass-balance floor.** The release can never exceed the water physically
       available above dead storage over the horizon.

    Every branch records which rule bound the answer, in ``binding_constraint``.
    """
    live = float(dam_cfg["live_storage_mcm"])
    dead = float(dam_cfg["dead_storage_mcm"])
    gross = float(dam_cfg["gross_storage_mcm"])
    max_out = float(dam_cfg["max_outflow_m3s"])
    safe_cap = float(dam_cfg["downstream_safe_conveyance_m3s"])
    cushion_frac = float(dam_cfg["flood_cushion_fraction"])

    steps = advisory_cfg["release_steps"]
    hold_at = int(advisory_cfg.get("downstream_hold_at_level", 2))

    horizon_s = horizon_h * SECONDS_PER_HOUR
    inflow_volume_mcm = inflow_m3s * horizon_s * MCM_PER_M3

    # -- 1. storage pressure ------------------------------------------------
    # The cushion is the slice of live storage deliberately kept empty in the
    # monsoon so a flood peak has somewhere to go.
    cushion_mcm = cushion_frac * live
    cushion_top_mcm = dead + live - cushion_mcm      # storage above which we eat the cushion
    projected_no_release = current_storage_mcm + inflow_volume_mcm
    overshoot_mcm = projected_no_release - cushion_top_mcm

    if overshoot_mcm <= 0:
        action, fraction = "hold", steps["hold"]
        reason = (
            "Projected storage {:.1f} Mm3 stays below the flood-cushion top "
            "{:.1f} Mm3 over the next {:.0f} h. No pre-release indicated."
            .format(projected_no_release, cushion_top_mcm, horizon_h)
        )
        binding = "no storage pressure"
    else:
        # How badly does it overshoot, relative to the cushion itself?
        severity = overshoot_mcm / max(cushion_mcm, 1e-9)
        if severity < 0.5:
            action, fraction = "gradual release", steps["gradual"]
        else:
            action, fraction = "high release", steps["high"]
        reason = (
            "Projected storage {:.1f} Mm3 exceeds the flood-cushion top "
            "{:.1f} Mm3 by {:.1f} Mm3 ({:.0f}% of the cushion) over {:.0f} h."
            .format(projected_no_release, cushion_top_mcm, overshoot_mcm,
                    100 * severity, horizon_h)
        )
        binding = "storage pressure"

    release_m3s = fraction * safe_cap

    # -- 2 & 3. caps --------------------------------------------------------
    if release_m3s > safe_cap:
        release_m3s = safe_cap
        binding = "downstream safe conveyance"
    if release_m3s > max_out:
        release_m3s = max_out
        binding = "dam maximum outflow"

    # -- 4. downstream veto -------------------------------------------------
    vetoed = False
    if downstream_alert_level >= hold_at and release_m3s > 0:
        release_m3s = 0.0
        action = "hold"
        vetoed = True
        binding = "downstream already flooding (veto)"
        reason += (
            " HOWEVER the downstream basin nowcast is already at alert level {} "
            "(>= configured hold level {}), so the advisory refuses to increase "
            "release. Holding is recommended despite the storage pressure; this "
            "is the trade-off a real operator would have to make with better "
            "information than this module has.".format(downstream_alert_level, hold_at)
        )

    # -- 5. mass-balance floor ---------------------------------------------
    available_mcm = max(current_storage_mcm - dead, 0.0) + inflow_volume_mcm
    max_release_m3s_by_mass = available_mcm / MCM_PER_M3 / horizon_s if horizon_s > 0 else 0.0
    if release_m3s > max_release_m3s_by_mass:
        release_m3s = max_release_m3s_by_mass
        binding = "water physically available above dead storage"

    release_m3s = float(max(release_m3s, 0.0))
    release_volume_mcm = release_m3s * horizon_s * MCM_PER_M3

    # -- resulting storage --------------------------------------------------
    projected = _clamp_storage(
        current_storage_mcm + inflow_volume_mcm - release_volume_mcm, dead, gross
    )

    gates = {
        "hold": "Keep gates closed. Monitor inflow.",
        "gradual release": "Open gates progressively to the recommended rate.",
        "high release": "Sustained high release; warn downstream wards first.",
    }[action]
    if vetoed:
        gates = ("Keep gates closed -- downstream is already flooding. "
                 "Escalate to WRD/district control room for a human decision.")

    return {
        "recommended_release_m3s": release_m3s,
        "recommended_release_volume_mcm": release_volume_mcm,
        "recommended_action": action,
        "reason": reason,
        "binding_constraint": binding,
        "gates_recommendation": gates,
        "projected_storage_mcm": projected,
        "inflow_volume_mcm": inflow_volume_mcm,
        "flood_cushion_mcm": cushion_mcm,
        "downstream_vetoed": vetoed,
    }


def build_advisory(
    dam_key: str,
    cfg,
    rain_24h_mm: float,
    antecedent_5day_mm: float,
    timestamp: str,
    downstream_alert_level: int = 0,
    current_storage_pct: float | None = None,
) -> ReleaseAdvisory:
    """Assemble one dam's advisory for one instant.

    ``current_storage_pct`` is the one input a real system would measure. With
    no telemetry available it defaults to the configured seasonal rule-curve
    target, and that substitution is recorded in ``synthetic_inputs``.
    """
    dam_cfg = cfg["reservoirs"]["dams"][dam_key]
    advisory_cfg = cfg["advisory"]
    horizon_h = float(advisory_cfg["inflow_horizon_h"])

    live = float(dam_cfg["live_storage_mcm"])
    dead = float(dam_cfg["dead_storage_mcm"])

    if current_storage_pct is None:
        current_storage_pct = float(dam_cfg["target_monsoon_storage_pct"])
        storage_is_measured = False
    else:
        storage_is_measured = True

    current_storage_mcm = dead + (current_storage_pct / 100.0) * live

    inflow = estimate_inflow(
        rain_24h_mm=rain_24h_mm,
        antecedent_5day_mm=antecedent_5day_mm,
        catchment_area_km2=float(dam_cfg["catchment_area_km2"]),
        curve_number=float(dam_cfg["catchment_curve_number"]),
        horizon_h=horizon_h,
    )

    rec = recommend_release(
        dam_cfg=dam_cfg,
        advisory_cfg=advisory_cfg,
        inflow_m3s=inflow["inflow_m3s"],
        current_storage_mcm=current_storage_mcm,
        horizon_h=horizon_h,
        downstream_alert_level=downstream_alert_level,
    )

    synthetic = [
        "current_storage_pct (no telemetry; seasonal rule-curve target substituted)"
        if not storage_is_measured else "current_storage_pct (caller-supplied)",
        "catchment_area_km2 (config estimate; catchment lies outside the modelled AOI)",
        "catchment_curve_number (config estimate, uncalibrated)",
        "gross/live/dead storage (approximate public figures, unverified vs MKVDC)",
        "max_outflow_m3s (estimated)",
        "downstream_safe_conveyance_m3s (estimated / illustrative)",
    ]
    real = [
        "rain_24h_mm (IMD 0.25 deg gridded daily -- observed)",
        "antecedent_5day_mm (IMD -- observed)",
        "SCS-CN runoff method (shared with layer4_model/hydro.py)",
        "downstream_alert_level (from the nowcast alert engine)",
    ]

    adv = ReleaseAdvisory(
        dam=dam_cfg["name"],
        timestamp=timestamp,
        current_storage_mcm=round(current_storage_mcm, 2),
        current_storage_pct=round(float(current_storage_pct), 1),
        live_storage_mcm=live,
        dead_storage_mcm=dead,
        flood_cushion_mcm=round(rec["flood_cushion_mcm"], 2),
        forecast_inflow_m3s=round(inflow["inflow_m3s"], 2),
        forecast_inflow_volume_mcm=round(inflow["inflow_volume_mcm"], 3),
        recommended_release_m3s=round(rec["recommended_release_m3s"], 2),
        recommended_release_volume_mcm=round(rec["recommended_release_volume_mcm"], 3),
        projected_storage_mcm=round(rec["projected_storage_mcm"], 2),
        projected_storage_pct=round(
            100.0 * max(rec["projected_storage_mcm"] - dead, 0.0) / live, 1),
        recommended_action=rec["recommended_action"],
        reason=rec["reason"],
        binding_constraint=rec["binding_constraint"],
        downstream_capacity_m3s=float(dam_cfg["downstream_safe_conveyance_m3s"]),
        max_outflow_m3s=float(dam_cfg["max_outflow_m3s"]),
        gates_recommendation=rec["gates_recommendation"],
        synthetic_inputs=synthetic,
        real_inputs=real,
    )

    log.warning(
        "ADVISORY ONLY (no reservoir telemetry): %s -> %s at %.1f m3/s "
        "[bound by: %s]",
        adv.dam, adv.recommended_action, adv.recommended_release_m3s,
        adv.binding_constraint,
    )
    return adv

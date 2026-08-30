"""Rainfall-triggered landslide susceptibility PROXY -- Layer 3, added Phase-1b.

================================================================================
  UNVALIDATED PROXY. NOT A GEOTECHNICAL MODEL. NOT SCORED, AND NOT SCOREABLE
  WITH THE DATA IN THIS PIPELINE.
================================================================================

WHAT THIS IS NOT
----------------
It is not a slope-stability model. There is no factor of safety, no soil
cohesion, no friction angle, no soil depth, no pore-water pressure, and no
transient infiltration. It is therefore *not* TRIGRS, SHALSTAB, SINMAP, or
anything in that family, and it must never be described as one.

It is also not calibrated. Report S13 specifies that a real landslide module
needs **InSAR ground-deformation time series** and the **GSI Bhukosh landslide
inventory**. Neither is in this pipeline. Without an inventory there is nothing
to fit weights to and nothing to score against, so this module deliberately
produces **no skill score and no confidence figure** -- exactly as the flood
back-test refuses to score the 2019 event for want of ground truth.

WHAT IT IS
----------
A heuristic index-overlay susceptibility proxy, the simplest member of the
family reviewed in van Westen, Castellanos & Kuriakose (2008), *Spatial data for
landslide susceptibility, hazard and vulnerability assessment: an overview*
(Engineering Geology 102). Three factors are combined:

  * **Slope** (real, from the project's SRTM DEM) -- the dominant static control
    on shallow failure. Class breaks come from config.
  * **Land cover** (real, ESA WorldCover) -- a root-cohesion / disturbance
    weight. Vegetated slopes are down-weighted, bare ground up-weighted.
  * **Rainfall trigger** (real IMD totals) -- antecedent 5-day wetness combined
    with 24 h intensity, in the spirit of the rainfall intensity-duration
    thresholds introduced by Caine (1980), *The rainfall intensity-duration
    control of shallow landslides and debris flows* (Geografiska Annaler 62A).
    Caine's global threshold is used here only as the *shape* of the idea --
    "susceptibility rises with both antecedent wetness and burst intensity" --
    not as a fitted local threshold, because no local calibration data exists.

The static terms describe *where* slopes are predisposed to fail; the rainfall
term modulates *whether conditions right now* are capable of triggering one. A
steep slope in dry weather is not an alert.

A MEASURED FINDING ABOUT THIS AOI -- READ BEFORE INTERPRETING ANY OUTPUT
------------------------------------------------------------------------
The modelled AOI is 120 km2 over **Kolhapur city**, which is floodplain. Its
terrain, measured from the project's own SRTM DEM:

    median slope   1.87 deg
    99th pct       8.45 deg
    maximum       17.73 deg
    cells >= 20 deg      0   (0.000 % of the AOI)
    cells >= 15 deg     11   (0.008 % of the AOI)

Shallow-landslide thresholds in the literature generally start around 20-25 deg.
**This AOI contains essentially no landslide-prone terrain**, so this module will
correctly report near-zero high susceptibility no matter how hard it rains. That
is a true result about the study area, not a failure of the method.

The landslide risk that actually matters in Kolhapur district -- and that drove
the 2021 Ambewadi/Talye events -- is in the **Western Ghats escarpment, roughly
40 km west of this AOI and entirely outside the modelled grid**. Making this
module meaningful requires extending the AOI westward into the Ghats *and*
obtaining the GSI inventory. Extending the AOI alone would produce a prettier
map with exactly as little validity.
"""
from __future__ import annotations

import numpy as np

from ..common.logging_utils import get_logger
from .lulc import HYDRO_ORDER

log = get_logger("layer3.landslide")

VALIDATED = False  # imported by the API/dashboard to force the caveat banner

CLASS_NEGLIGIBLE, CLASS_LOW, CLASS_MODERATE, CLASS_HIGH = 0, 1, 2, 3

# Multiplicative rainfall gate, indexed by trigger level. Dry weather must not
# produce an elevated reading on a rainfall-triggered advisory, so level 0 is a
# strong de-rating rather than a no-op. See compute_susceptibility().
TRIGGER_FACTOR = {0: 0.34, 1: 0.67, 2: 1.00}


def slope_class(slope_deg: np.ndarray, thresholds: dict) -> np.ndarray:
    """Bin slope into the four susceptibility classes from config.

    Monotonic by construction: a steeper cell can never fall into a lower class.
    """
    neg = float(thresholds["negligible"])
    low = float(thresholds["low"])
    mod = float(thresholds["moderate"])
    high = float(thresholds["high"])
    if not (neg <= low <= mod <= high):
        raise ValueError(
            "slope_thresholds_deg must be non-decreasing, got {}".format(thresholds))

    out = np.full(slope_deg.shape, CLASS_NEGLIGIBLE, dtype="int8")
    out[slope_deg >= low] = CLASS_LOW
    out[slope_deg >= mod] = CLASS_MODERATE
    out[slope_deg >= high] = CLASS_HIGH
    return out


def rainfall_trigger_level(
    antecedent_5day_mm: float, intensity_24h_mm: float, trigger_cfg: dict
) -> tuple[int, str]:
    """How capable is the current rainfall of triggering a failure? 0, 1 or 2.

    Antecedent wetness and burst intensity are each classed, and the HIGHER of
    the two governs. Either one alone can be sufficient: a long wet spell
    saturates a slope, and a short violent burst can fail an already-marginal
    one. Requiring both would systematically under-warn.
    """
    a_mod = float(trigger_cfg["antecedent_5day_mm_moderate"])
    a_high = float(trigger_cfg["antecedent_5day_mm_high"])
    i_mod = float(trigger_cfg["intensity_24h_mm_moderate"])
    i_high = float(trigger_cfg["intensity_24h_mm_high"])

    a_level = 2 if antecedent_5day_mm >= a_high else (1 if antecedent_5day_mm >= a_mod else 0)
    i_level = 2 if intensity_24h_mm >= i_high else (1 if intensity_24h_mm >= i_mod else 0)
    level = max(a_level, i_level)

    why = (
        "antecedent 5-day {:.0f} mm (level {}) and 24 h intensity {:.0f} mm "
        "(level {}); the higher governs -> trigger level {}"
        .format(antecedent_5day_mm, a_level, intensity_24h_mm, i_level, level)
    )
    return level, why


def compute_susceptibility(
    slope_deg: np.ndarray,
    hydro_class: np.ndarray,
    antecedent_5day_mm: float,
    intensity_24h_mm: float,
    cfg_landslide: dict,
) -> dict:
    """Combine slope, land cover and rainfall into a susceptibility class raster.

    The combination rule, kept deliberately transparent:

        base   = slope class (0-3)          -- what the terrain permits
        final  = floor(base x landcover_weight x rainfall_factor)

    Both modifiers are MULTIPLICATIVE, and that is the important design choice.

    Terrain sets a ceiling: rainfall can raise susceptibility on ground already
    capable of failing, but cannot manufacture a landslide hazard on flat ground.
    Because ``base`` is 0 on flat terrain, the product is 0 no matter how hard it
    rains. Without that property a heavy-rainfall day would paint the whole
    floodplain as hazardous -- wrong, and dangerous to show an operator.

    Rainfall is a *gate*, not merely a promoter. An earlier version of this
    function added the trigger level to the weighted base and then clipped to
    the terrain ceiling. That looked reasonable but had a serious flaw: for any
    land cover with weight 1.0 the clip always bound, so susceptibility sat at
    the terrain ceiling **even at zero rainfall** -- the proxy reported elevated
    susceptibility on a completely dry day. For a *rainfall-triggered* advisory
    that is indefensible, so the trigger now scales the result instead:

        trigger 0 (no meaningful rain)  -> 0.34
        trigger 1 (heavy / wet)         -> 0.67
        trigger 2 (very heavy / saturated) -> 1.00

    A steep bare slope therefore reads Low when dry and High only when the
    rainfall genuinely warrants it.
    """
    thresholds = cfg_landslide["slope_thresholds_deg"]
    base = slope_class(slope_deg, thresholds)

    # Land-cover weight, mapped through the same hydro classes the flood model
    # uses so the two layers stay consistent.
    weights = cfg_landslide["landcover_weight"]
    w = np.ones(hydro_class.shape, dtype="float32")
    for i, name in enumerate(HYDRO_ORDER):
        if name in weights:
            w[hydro_class == i] = float(weights[name])

    trigger, trigger_why = rainfall_trigger_level(
        antecedent_5day_mm, intensity_24h_mm, cfg_landslide["rainfall_trigger"])

    rain_factor = TRIGGER_FACTOR[trigger]
    combined = base.astype("float32") * w * rain_factor
    # Terrain remains a hard ceiling; the product can only ever sit below it.
    final = np.floor(combined).astype("int8")
    final = np.minimum(final, base)
    final = np.clip(final, CLASS_NEGLIGIBLE, CLASS_HIGH).astype("int8")
    # Open water is never a landslide hazard.
    final[hydro_class == HYDRO_ORDER.index("water")] = CLASS_NEGLIGIBLE

    log.info("Landslide proxy: trigger level %d (%s)", trigger, trigger_why)
    return {
        "susceptibility": final,
        "slope_class": base,
        "landcover_weight": w,
        "trigger_level": int(trigger),
        "trigger_explanation": trigger_why,
    }


def summarise(
    susceptibility: np.ndarray,
    hydro_class: np.ndarray,
    cell_area_m2: float,
    class_labels: list[str],
) -> dict:
    """Area per class, and any elevated class intersecting built-up land."""
    total_cells = int(susceptibility.size)
    built_idx = HYDRO_ORDER.index("built_up")
    built = hydro_class == built_idx

    per_class = {}
    for c, label in enumerate(class_labels):
        m = susceptibility == c
        n = int(m.sum())
        per_class[label] = {
            "cells": n,
            "area_km2": round(n * cell_area_m2 / 1e6, 4),
            "pct_of_aoi": round(100.0 * n / total_cells, 4),
            "cells_on_built_up": int((m & built).sum()),
            "area_km2_on_built_up": round(int((m & built).sum()) * cell_area_m2 / 1e6, 4),
        }

    elevated = susceptibility >= CLASS_MODERATE
    elevated_built = int((elevated & built).sum())

    return {
        "per_class": per_class,
        "elevated_cells": int(elevated.sum()),
        "elevated_area_km2": round(int(elevated.sum()) * cell_area_m2 / 1e6, 4),
        "elevated_on_built_up_cells": elevated_built,
        "elevated_on_built_up_area_km2": round(elevated_built * cell_area_m2 / 1e6, 4),
        "any_elevated_on_inhabited_land": bool(elevated_built > 0),
    }

"""Simplified hydrology-hydraulic model -- Report Section 4, Layer 4.

================================================================================
 WHAT THIS IS, AND HOW IT DIFFERS FROM THE "FULL" MODEL IN THE REPORT
================================================================================
Report Section 4 (Layer 4) and Section 10 specify **HEC-RAS 2D** or
**LISFLOOD-FP** -- solvers that integrate the shallow-water (Saint-Venant)
equations over a mesh, resolving momentum, backwater effects, and structures.

This module does NOT do that. It implements a two-step conceptual model:

  STEP 1  Rainfall -> runoff, per cell, via the **SCS Curve Number** method,
          with the curve number set by land cover and adjusted for antecedent
          soil moisture. This is a standard, published, widely-taught method.

  STEP 2  Runoff -> inundation, by **cellular-automaton fill-and-spill** on the
          DEM: water is redistributed between neighbouring cells according to
          the gradient of the WATER SURFACE (terrain + depth), iterated to a
          quasi-steady state. This is the same family as the CADDIES /
          weighted-cellular-automata flood models used in the literature as fast
          approximations to full hydraulic solvers.

WHAT IS LOST BY DOING IT THIS WAY -- state these in the defence:
  * **No momentum.** Flow velocity and inertia are not represented, so the
    TIMING of a flood wave is approximate and the model cannot reproduce
    supercritical flow, hydraulic jumps, or bore fronts.
  * **No structures.** Culverts, bunds, the Rajaram Bandhara weir itself and the
    storm-drain network are absent. Urban pluvial flooding is strongly
    controlled by drainage capacity, and this model has none.
  * **No river routing from upstream.** This is a PLUVIAL model by scope
    (Report S2.1). Water arriving down the Panchganga from upstream reservoirs
    is out of scope and not represented.
  * **DEM limits.** SRTM 30 m is a surface model including buildings; it cannot
    resolve streets, so flow paths through the urban core are not real streets.

WHY IT IS STILL DEFENSIBLE FOR PHASE 1:
  * It is physically motivated at every step and has no free parameters that
    were tuned to the validation data.
  * It runs in under a second, so the whole 3-6 h nowcast horizon can be
    regenerated on every RTDAS update -- which is what makes the assimilation
    loop of Report Section 5 actually possible.
  * Its errors are systematic and spatially structured, which is exactly the
    kind of residual the ML correction layer of Report Section 7.1 is designed
    to learn.

Replacing this module with a real LISFLOOD-FP run is a Phase-2 task and needs
only that ``simulate`` keep its signature.
"""
from __future__ import annotations

import numpy as np

from ..common.logging_utils import get_logger

log = get_logger("layer4.hydro")

_NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


# ---------------------------------------------------------------------------
# Step 1: rainfall -> runoff
# ---------------------------------------------------------------------------
def amc_adjusted_cn(cn2: np.ndarray, antecedent_5day_mm: float, growing_season: bool = True) -> np.ndarray:
    """Adjust curve numbers for Antecedent Moisture Condition (AMC).

    The tabulated curve number assumes AMC-II (average wetness). After days of
    monsoon rain the soil is saturated and generates far more runoff, which is
    AMC-III. Ignoring this is one of the biggest sources of error in a CN model
    applied to a monsoon flood -- for the 2019 Kolhapur event the AOI had
    received over 500 mm in the preceding 30 days.

    Standard AMC thresholds (growing season): AMC-I below 35 mm over 5 days,
    AMC-III above 53 mm.
    """
    lo, hi = (35.0, 53.0) if growing_season else (13.0, 28.0)
    if antecedent_5day_mm < lo:
        # AMC-I (dry)
        out = (4.2 * cn2) / (10.0 - 0.058 * cn2)
        label = "I (dry)"
    elif antecedent_5day_mm > hi:
        # AMC-III (saturated)
        out = (23.0 * cn2) / (10.0 + 0.13 * cn2)
        label = "III (saturated)"
    else:
        out = cn2.copy()
        label = "II (average)"
    log.debug("AMC %s from %.1f mm/5day: median CN %.0f -> %.0f",
              label, antecedent_5day_mm, float(np.median(cn2)), float(np.median(out)))
    return np.clip(out, 30.0, 100.0).astype("float32")


def scs_runoff(rain_mm: np.ndarray | float, cn: np.ndarray) -> np.ndarray:
    """SCS Curve Number runoff depth (mm).

        S = 25400/CN - 254            (potential maximum retention, mm)
        Ia = 0.2 S                    (initial abstraction)
        Q = (P - Ia)^2 / (P - Ia + S) for P > Ia, else 0

    Returns runoff depth per cell in mm.
    """
    s = 25400.0 / np.clip(cn, 1.0, 100.0) - 254.0
    ia = 0.2 * s
    p = np.asarray(rain_mm, dtype="float32")
    excess = p - ia
    q = np.where(excess > 0, (excess ** 2) / (excess + s), 0.0)
    return q.astype("float32")


# ---------------------------------------------------------------------------
# Step 2: runoff -> inundation
# ---------------------------------------------------------------------------
def route_fill_spill(
    runoff_mm: np.ndarray,
    dem: np.ndarray,
    manning_n: np.ndarray | None = None,
    routing_fraction: float = 0.25,
    iterations: int = 60,
    min_depth_m: float = 0.05,
    initial_depth_m: np.ndarray | None = None,
) -> np.ndarray:
    """Redistribute runoff downslope by cellular-automaton fill-and-spill.

    Water depth ``h`` starts as the locally generated runoff. On each iteration,
    every cell compares its WATER SURFACE (``dem + h``) with its eight
    neighbours' and sends a fraction of the difference to those that are lower.
    Using the water surface rather than the terrain is what lets water pond,
    back up, and spread laterally across flat ground instead of simply draining
    down the steepest terrain path.

    ``manning_n`` scales the exchange rate: rougher surfaces (vegetation) move
    water more slowly than smooth ones. This is a crude stand-in for the
    friction term of a real hydraulic solver, not an implementation of it.

    Returns water depth in METRES.
    """
    h = (runoff_mm / 1000.0).astype("float64")  # mm -> m
    if initial_depth_m is not None:
        h = h + initial_depth_m.astype("float64")
    z = dem.astype("float64")

    if manning_n is not None:
        # Normalise roughness to a 0.3-1.0 mobility multiplier. Smooth surfaces
        # (low n) move water fastest.
        n = np.clip(manning_n.astype("float64"), 0.01, 0.2)
        mobility = np.clip(0.03 / n, 0.3, 1.0)
    else:
        mobility = np.ones_like(z)

    # Open boundary: the AOI is a window cut out of a larger catchment, not a
    # closed basin. Water reaching the edge leaves down the Panchganga. Without
    # this the domain fills like a bathtub and floods everything.
    interior = np.zeros(z.shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    left_domain = 0.0

    for _ in range(iterations):
        surface = z + h

        # --- Gather head differences to all lower neighbours ----------------
        drops = []
        n_lower = np.zeros_like(h)
        for dr, dc in _NEIGHBOURS:
            shifted = _shift(surface, dr, dc, fill=np.inf)
            drop = surface - shifted
            drop = np.where(np.isfinite(drop), np.clip(drop, 0.0, None), 0.0)
            drops.append(drop)
            n_lower += drop > 0

        # --- Stable transfer size -------------------------------------------
        # Moving `drop_i / (k + 1)` to each of the k lower neighbours is exactly
        # the amount that levels this cell with them in a single step. Taking
        # `routing_fraction` of that (<= 1) therefore cannot overshoot
        # equilibrium, so the scheme cannot oscillate or amplify.
        #
        # An earlier version sent `0.5 * routing_fraction * drop` to each of the
        # eight neighbours independently. Summed over eight neighbours that
        # reaches 1.0 * drop -- past the equilibrium point -- and the resulting
        # oscillation amplified geometrically, reaching depths of 1e17 m after
        # 60 iterations. Mass was conserved throughout, which is why only a
        # divergence check (not a mass-balance check) catches this class of bug.
        share = routing_fraction * mobility / np.maximum(n_lower + 1.0, 1.0)
        sends = [d * share for d in drops]

        outflow_total = np.sum(sends, axis=0)
        # Never move more water than the cell actually holds.
        scale = np.where(
            outflow_total > h, np.divide(h, np.maximum(outflow_total, 1e-12)), 1.0
        )

        new_h = h - outflow_total * scale
        for (dr, dc), send in zip(_NEIGHBOURS, sends):
            new_h += _shift(send * scale, -dr, -dc, fill=0.0)

        # Apply the open boundary: whatever reached the edge ring exits.
        left_domain += float(new_h[~interior].sum())
        new_h = np.where(interior, new_h, 0.0)
        h = new_h

    log.debug("Routing: %.1f mm-equivalent left the domain through the open boundary",
              left_domain * 1000 / h.size)
    depth = np.where(h >= min_depth_m, h, 0.0)
    return depth.astype("float32")


def _shift(arr: np.ndarray, dr: int, dc: int, fill: float) -> np.ndarray:
    """Shift a grid by (dr, dc), padding the exposed edge with ``fill``.

    ``_shift(a, dr, dc)[i, j] == a[i + dr, j + dc]``.
    """
    out = np.full_like(arr, fill, dtype=arr.dtype)
    rows, cols = arr.shape
    r0, r1 = max(0, -dr), rows - max(0, dr)
    c0, c1 = max(0, -dc), cols - max(0, dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = arr[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def simulate(
    rain_mm: float | np.ndarray,
    features: dict,
    cfg_hydro: dict,
    antecedent_5day_mm: float = 0.0,
    initial_depth_m: np.ndarray | None = None,
) -> dict:
    """Run one physics-based inundation simulation.

    Parameters
    ----------
    rain_mm
        Rainfall depth for the accumulation period being simulated. A scalar
        applies the AOI-mean uniformly -- which is what IMD's single 0.25 degree
        cell actually supports. Pass an array once RTDAS provides a real
        spatial rainfall field.
    features
        The Stage-3 feature stack: needs ``filled``, ``curve_number``,
        ``manning_n``, and optionally ``permanent_water``.
    cfg_hydro
        The ``hydrology`` block of the project config.
    antecedent_5day_mm
        Rainfall over the previous five days, used for the AMC adjustment.
    initial_depth_m
        Existing water depth to carry forward -- this is the hook the
        assimilation loop uses to keep model state between timesteps.

    Returns a dict with ``depth_m``, ``flood_mask``, ``runoff_mm`` and
    diagnostics.
    """
    cn2 = features["curve_number"]
    cn = amc_adjusted_cn(cn2, antecedent_5day_mm)
    runoff = scs_runoff(rain_mm, cn)

    depth = route_fill_spill(
        runoff_mm=runoff,
        dem=features["filled"],
        manning_n=features.get("manning_n"),
        routing_fraction=float(cfg_hydro["routing_fraction"]),
        iterations=int(cfg_hydro["routing_iterations"]),
        min_depth_m=float(cfg_hydro["min_depth_m"]),
        initial_depth_m=initial_depth_m,
    )

    # Permanent water bodies are always wet; they are not "flood" and are
    # excluded so that skill scores are not inflated by the river itself.
    perm = features.get("permanent_water")
    mask = depth >= float(cfg_hydro["min_depth_m"])
    if perm is not None:
        mask = mask & (perm < 0.5)
        depth = np.where(perm >= 0.5, 0.0, depth)

    mean_rain = float(np.mean(rain_mm)) if np.ndim(rain_mm) else float(rain_mm)
    return {
        "depth_m": depth.astype("float32"),
        "flood_mask": mask,
        "runoff_mm": runoff,
        "cn_used_median": float(np.median(cn)),
        "rain_mm": mean_rain,
        "runoff_mm_mean": float(np.mean(runoff)),
        "runoff_coefficient": float(np.mean(runoff) / mean_rain) if mean_rain > 0 else 0.0,
        "flooded_cells": int(mask.sum()),
        "max_depth_m": float(depth.max()),
    }

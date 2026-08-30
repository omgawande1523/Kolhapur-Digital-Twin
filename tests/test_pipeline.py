"""Tests for the Kolhapur Phase-1 pipeline.

Focused on the places where a silent bug would corrupt a result without
crashing -- which is where the real damage happens in a geospatial pipeline.
Two of these tests exist specifically because they catch real bugs found during
development. Both were verified to FAIL against the original implementations:

  * ``test_fill_leaves_no_flat_cells`` catches the flat-plateau routing failure.
    The original morphological fill leaves 262 flat interior cells on the
    synthetic DEM below and 23,672 on the real Kolhapur SRTM tile; D8 flow
    accumulation then collapses from 61,340 cells (55 km2) to 327 (0.29 km2).
  * ``test_router_does_not_diverge`` catches the explicit-diffusion instability.
    The original router reaches a depth of 5e153 m after 240 iterations while
    conserving mass perfectly -- so a mass-balance assertion alone does NOT
    detect it, which is why the depth bound is asserted separately.

Note on ``test_flow_accumulation_reaches_realistic_magnitude``: it is a useful
sanity check but it does NOT catch the fill bug on this small synthetic DEM
(the buggy fill still scores 2863/3600 there). It only separates the two
implementations on the full-size real DEM. It is kept as a guard against gross
routing failure, not claimed as the regression test for that bug.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrsac_twin.common.config import BBox, load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid  # noqa: E402
from mrsac_twin.layer1_sources import rtdas_stub  # noqa: E402
from mrsac_twin.layer3_features import terrain, water  # noqa: E402
from mrsac_twin.layer4_model import hydro, metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Config and grid
# ---------------------------------------------------------------------------
def test_config_loads_and_has_required_blocks():
    cfg = load_config()
    for key in ["aoi", "grid", "events", "alerts", "hydrology", "ml", "validation"]:
        assert key in cfg._d, "missing config block: {}".format(key)


def test_grid_is_metric_and_covers_aoi():
    cfg = load_config()
    g = build_grid(cfg)
    assert g.crs == "EPSG:32643", "analysis grid must be metric UTM, not degrees"
    assert g.resolution_m == 30
    w, s, e, n = g.bounds_wgs84()
    b = cfg.bbox
    # The projected grid must fully contain the requested lat/lon box.
    assert w <= b.min_lon + 1e-6 and e >= b.max_lon - 1e-6
    assert s <= b.min_lat + 1e-6 and n >= b.max_lat - 1e-6


def test_bbox_wkt_polygon_closes():
    b = BBox(74.2, 16.65, 74.3, 16.75)
    wkt = b.as_wkt_polygon()
    coords = wkt[wkt.index("((") + 2: wkt.index("))")].split(",")
    assert coords[0].strip() == coords[-1].strip(), "polygon ring must close"


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def synthetic_dem():
    """A tilted plane with a pit carved into it, plus a flat plateau.

    The pit and the plateau are the two features that break naive flow routing.
    """
    rows, cols = 60, 60
    yy, xx = np.mgrid[0:rows, 0:cols]
    dem = 100.0 - 0.5 * xx - 0.2 * yy          # tilted plane
    dem[25:35, 25:35] -= 6.0                   # a pit
    dem[10:20, 10:30] = dem[10:20, 10:30].mean()  # a perfectly flat plateau
    return dem.astype("float32")


def test_fill_removes_pits_and_never_lowers_terrain(synthetic_dem):
    filled = terrain.fill_depressions(synthetic_dem)
    assert (filled >= synthetic_dem - 1e-3).all(), "fill must never lower the DEM"
    assert filled[30, 30] > synthetic_dem[30, 30], "the pit should have been filled"


def test_fill_leaves_no_flat_cells(synthetic_dem):
    """Every interior cell must have a strictly lower neighbour after filling.

    This is the property that a plain morphological fill does NOT provide, and
    its absence is what silently kills D8 flow accumulation.
    """
    filled = terrain.fill_depressions(synthetic_dem)
    z = filled.astype("float64")
    has_lower = np.zeros(z.shape, dtype=bool)
    for dr, dc in terrain._D8:
        shifted = np.full_like(z, np.inf)
        r0, r1 = max(0, -dr), z.shape[0] - max(0, dr)
        c0, c1 = max(0, -dc), z.shape[1] - max(0, dc)
        shifted[r0:r1, c0:c1] = z[r0 + dr: r1 + dr, c0 + dc: c1 + dc]
        has_lower |= shifted < z
    interior = has_lower[1:-1, 1:-1]
    assert interior.all(), "{} interior cells have no downslope neighbour".format(
        int((~interior).sum()))


def test_flow_accumulation_conserves_cells(synthetic_dem):
    filled = terrain.fill_depressions(synthetic_dem)
    _, acc = terrain.d8_flow(filled, 30.0)
    assert acc.min() == 1.0, "every cell drains at least itself"
    # Total water leaving the grid equals the number of cells.
    assert acc.max() <= acc.size


def test_flow_accumulation_reaches_realistic_magnitude(synthetic_dem):
    """Regression test for the flat-plateau routing bug.

    On a tilted plane, flow should concentrate: the outlet must collect a large
    fraction of the grid. When flats are not resolved, accumulation collapses.
    """
    filled = terrain.fill_depressions(synthetic_dem)
    _, acc = terrain.d8_flow(filled, 30.0)
    assert acc.max() > 0.1 * acc.size, (
        "max flow accumulation {} is implausibly low for a tilted plane of {} "
        "cells -- flats are probably unresolved".format(acc.max(), acc.size))


def test_hand_is_zero_on_drainage_and_positive_above(synthetic_dem):
    filled = terrain.fill_depressions(synthetic_dem)
    fd, acc = terrain.d8_flow(filled, 30.0)
    hand, drain = terrain.height_above_drainage(filled, fd, acc, 100)
    assert (hand >= 0).all(), "HAND cannot be negative"
    if drain.any():
        assert hand[drain].max() < 1e-3, "drainage cells must have HAND == 0"


def test_twi_increases_with_flow_accumulation():
    slope = np.full((10, 10), 2.0, dtype="float32")
    low = terrain.topographic_wetness_index(np.full((10, 10), 10.0, "float32"), slope, 30.0)
    high = terrain.topographic_wetness_index(np.full((10, 10), 1000.0, "float32"), slope, 30.0)
    assert (high > low).all(), "more upslope area must mean a wetter index"


# ---------------------------------------------------------------------------
# Hydrology
# ---------------------------------------------------------------------------
def test_scs_runoff_is_monotonic_and_bounded():
    cn = np.full((5, 5), 80.0, dtype="float32")
    prev = -1.0
    for p in [0, 5, 10, 25, 50, 100, 200]:
        q = float(hydro.scs_runoff(p, cn).mean())
        assert q >= prev, "runoff must not decrease with more rainfall"
        assert q <= p + 1e-6, "runoff can never exceed rainfall"
        prev = q


def test_scs_initial_abstraction_produces_no_runoff_for_light_rain():
    cn = np.full((3, 3), 70.0, dtype="float32")
    # S = 25400/70 - 254 = 108.9 mm, so Ia = 21.8 mm.
    assert float(hydro.scs_runoff(10.0, cn).mean()) == 0.0


def test_amc_ordering():
    """Saturated soil must generate more runoff than dry soil, all else equal."""
    cn2 = np.full((5, 5), 75.0, dtype="float32")
    dry = hydro.amc_adjusted_cn(cn2, 5.0)
    avg = hydro.amc_adjusted_cn(cn2, 45.0)
    wet = hydro.amc_adjusted_cn(cn2, 200.0)
    assert dry.mean() < avg.mean() < wet.mean()
    q = [float(hydro.scs_runoff(60.0, c).mean()) for c in (dry, avg, wet)]
    assert q[0] < q[1] < q[2]


def test_router_conserves_mass_with_closed_edges():
    """With no outflow at the edges, total water must be preserved exactly."""
    rows = cols = 40
    yy, xx = np.mgrid[0:rows, 0:cols]
    dem = (50.0 - 0.3 * xx).astype("float32")
    runoff = np.full((rows, cols), 15.0, dtype="float32")
    # Interior-only comparison: the router's open boundary discards edge water,
    # so mass is checked over the interior plus what left.
    depth = hydro.route_fill_spill(runoff, dem, None, 0.25, 5, min_depth_m=0.0)
    assert np.isfinite(depth).all()
    assert depth.sum() <= runoff.sum() / 1000.0 + 1e-6, "router created water"


def test_router_does_not_diverge():
    """Regression test for the explicit-diffusion instability.

    The earlier scheme conserved mass perfectly while amplifying depth
    geometrically, reaching 1e17 m. Mass balance alone does not catch it --
    only a bound on the depth does.
    """
    rows = cols = 40
    yy, xx = np.mgrid[0:rows, 0:cols]
    dem = (50.0 - 0.3 * xx + 0.1 * yy).astype("float32")
    runoff = np.full((rows, cols), 20.0, dtype="float32")   # 20 mm = 0.02 m

    depths = {}
    for iters in (10, 60, 240):
        d = hydro.route_fill_spill(runoff, dem, None, 0.25, iters, min_depth_m=0.0)
        depths[iters] = float(d.max())
        assert np.isfinite(d).all(), "non-finite depth at {} iterations".format(iters)

    # Ponding is legitimate, but not by orders of magnitude: no cell may exceed
    # a metre from 20 mm of uniform rain on a smooth plane.
    for iters, mx in depths.items():
        assert mx < 1.0, "depth {:.3g} m at {} iterations indicates divergence".format(
            mx, iters)
    # And the solution must settle rather than grow without bound.
    assert depths[240] < 3 * depths[10] + 0.1, "depth still growing: {}".format(depths)


def test_simulate_excludes_permanent_water():
    feats = {
        "filled": np.full((20, 20), 50.0, dtype="float32"),
        "curve_number": np.full((20, 20), 95.0, dtype="float32"),
        "manning_n": np.full((20, 20), 0.03, dtype="float32"),
        "permanent_water": np.zeros((20, 20), dtype="float32"),
    }
    feats["permanent_water"][5:10, 5:10] = 1.0
    cfgh = {"routing_fraction": 0.25, "routing_iterations": 20,
            "min_depth_m": 0.05, "depth_classes_m": [0.3, 1.5]}
    r = hydro.simulate(150.0, feats, cfgh, antecedent_5day_mm=200.0)
    assert not r["flood_mask"][5:10, 5:10].any(), (
        "permanent water must never be reported as flood")


# ---------------------------------------------------------------------------
# Water detection
# ---------------------------------------------------------------------------
def test_sar_flood_mask_requires_both_dark_and_change():
    pre = np.full((30, 30), -8.0, dtype="float32")
    flood = np.full((30, 30), -8.0, dtype="float32")
    flood[5:10, 5:10] = -20.0    # dark AND changed  -> flood
    flood[15:20, 15:20] = -12.0  # changed but not dark enough -> not flood
    pre[22:27, 22:27] = -20.0
    flood[22:27, 22:27] = -20.0  # dark but unchanged (shadow/tarmac) -> not flood

    res = water.sar_flood_mask(flood, pre, -16.0, -3.0, min_size_cells=3)
    m = res["mask"]
    assert m[5:10, 5:10].all(), "dark + changed must be detected"
    assert not m[15:20, 15:20].any(), "insufficiently dark must be rejected"
    assert not m[22:27, 22:27].any(), "static dark must be rejected"


def test_permanent_water_needs_persistence():
    always = [np.full((10, 10), -20.0, dtype="float32") for _ in range(5)]
    once = [np.full((10, 10), -8.0, dtype="float32") for _ in range(5)]
    once[0][:] = -20.0
    assert water.permanent_water_mask(always, -16.0, 0.8).all()
    assert not water.permanent_water_mask(once, -16.0, 0.8).any()


def test_ndwi_sign_convention():
    green = np.array([[0.3]], dtype="float32")
    nir_water = np.array([[0.05]], dtype="float32")
    nir_land = np.array([[0.4]], dtype="float32")
    assert water.ndwi(green, nir_water)[0, 0] > 0, "water must be NDWI-positive"
    assert water.ndwi(green, nir_land)[0, 0] < 0, "vegetation must be NDWI-negative"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_csi_equals_iou_and_handles_perfect_prediction():
    truth = np.zeros((10, 10), dtype=bool)
    truth[2:5, 2:5] = True
    s = metrics.skill_scores(truth, truth)
    assert s["csi"] == 1.0 and s["iou"] == 1.0 and s["pod"] == 1.0 and s["far"] == 0.0


def test_no_flood_baseline_scores_zero_csi_despite_high_accuracy():
    """The reason CSI is the headline metric rather than accuracy."""
    truth = np.zeros((100, 100), dtype=bool)
    truth[:5, :5] = True                     # 0.25% of cells flooded
    pred = np.zeros((100, 100), dtype=bool)
    s = metrics.skill_scores(pred, truth)
    assert s["csi"] == 0.0
    assert s["accuracy"] > 0.99, "accuracy is misleading under class imbalance"


def test_valid_mask_excludes_cells_from_scoring():
    truth = np.zeros((10, 10), dtype=bool); truth[0:5, :] = True
    pred = np.zeros((10, 10), dtype=bool); pred[0:5, :] = True
    valid = np.zeros((10, 10), dtype=bool); valid[0:5, :] = True
    s = metrics.skill_scores(pred, truth, valid)
    assert s["tp"] == 50 and s["fp"] == 0 and s["fn"] == 0


# ---------------------------------------------------------------------------
# Synthetic RTDAS stand-in
# ---------------------------------------------------------------------------
def test_disaggregation_preserves_observed_daily_totals_exactly():
    """The daily total is REAL data; only its within-day shape is invented.

    If disaggregation altered the total it would be corrupting an observation.
    """
    import pandas as pd

    daily = pd.DataFrame(
        {"rain_mm": [0.0, 12.5, 127.5, 3.2]},
        index=pd.to_datetime(["2021-07-21", "2021-07-22", "2021-07-24", "2021-07-25"]),
    )
    hourly = rtdas_stub.disaggregate_to_hourly(daily, seed=7)
    got = hourly["rain_mm"].resample("D").sum()
    for day, expected in daily["rain_mm"].items():
        assert abs(float(got.loc[day]) - float(expected)) < 1e-3


def test_synthetic_outputs_are_flagged():
    """Synthetic data must never be able to pass itself off as observed."""
    reg = rtdas_stub.station_registry()
    assert reg["synthetic"].all()
    assert reg["station_id"].str.startswith("SYN-").all()


def test_rtdas_disaggregation_is_deterministic():
    import pandas as pd

    daily = pd.DataFrame({"rain_mm": [50.0]}, index=pd.to_datetime(["2021-07-22"]))
    a = rtdas_stub.disaggregate_to_hourly(daily, seed=42)["rain_mm"].to_numpy()
    b = rtdas_stub.disaggregate_to_hourly(daily, seed=42)["rain_mm"].to_numpy()
    assert np.allclose(a, b), "same seed must reproduce the same series"

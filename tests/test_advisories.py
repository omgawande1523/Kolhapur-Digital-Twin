"""Tests for the Phase-1b advisory modules (reservoir + landslide).

These modules are ADVISORY ILLUSTRATIONS, not validated products, so there is
nothing to test their *accuracy* against -- no observed release series and no
landslide inventory exist in this pipeline. What CAN be tested, and what these
tests cover, is that the rules are internally sound and physically impossible
outputs cannot escape:

  * the reservoir rule never recommends a negative, physically impossible, or
    downstream-unsafe release, and conserves mass;
  * the landslide proxy is monotonic in slope, never manufactures hazard on
    flat ground, and stays on the project's analysis grid.

That distinction -- testing the mechanism, not the accuracy -- is deliberate,
and mirrors how the rest of the repo separates "the code is right" from "the
answer is validated".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid  # noqa: E402
from mrsac_twin.layer3_features import landslide_susceptibility as ls  # noqa: E402
from mrsac_twin.layer3_features.lulc import HYDRO_ORDER  # noqa: E402
from mrsac_twin.layer4_model import reservoir  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def dam_cfg(cfg):
    return cfg["reservoirs"]["dams"]["radhanagari"]


# ===========================================================================
# Reservoir advisory
# ===========================================================================
STORAGE_SWEEP = [0, 20, 40, 60, 70, 80, 90, 95, 99, 100]
RAIN_SWEEP = [0.0, 10.0, 50.0, 112.0, 200.0, 400.0, 800.0]


def test_reservoir_config_is_marked_unverified(cfg):
    """The dam figures are estimates; the config must say so.

    This is a documentation test, and it is here on purpose: if someone later
    replaces these with official MKVDC values they must also flip the flag, and
    if someone silently flips the flag without real data this test is where the
    conversation starts.
    """
    assert cfg["reservoirs"]["verified"] is False
    assert cfg["reservoirs"]["source_note"].strip()


def test_release_is_never_negative_and_never_exceeds_physical_maximum(cfg, dam_cfg):
    max_out = float(dam_cfg["max_outflow_m3s"])
    for pct in STORAGE_SWEEP:
        for rain in RAIN_SWEEP:
            for level in (0, 1, 2, 3):
                a = reservoir.build_advisory(
                    "radhanagari", cfg, rain, 300.0, "t", level, float(pct))
                assert a.recommended_release_m3s >= 0.0, (
                    "negative release at storage {}%, rain {} mm".format(pct, rain))
                assert a.recommended_release_m3s <= max_out + 1e-6, (
                    "release {} exceeds dam maximum {} at storage {}%".format(
                        a.recommended_release_m3s, max_out, pct))


def test_release_never_exceeds_downstream_safe_conveyance(cfg, dam_cfg):
    """The constraint standing in for a hydraulic simulation we cannot run."""
    safe = float(dam_cfg["downstream_safe_conveyance_m3s"])
    for pct in STORAGE_SWEEP:
        for rain in RAIN_SWEEP:
            a = reservoir.build_advisory(
                "radhanagari", cfg, rain, 300.0, "t", 0, float(pct))
            assert a.recommended_release_m3s <= safe + 1e-6, (
                "release {} exceeds downstream safe conveyance {} at storage "
                "{}%, rain {} mm".format(
                    a.recommended_release_m3s, safe, pct, rain))


def test_zero_inflow_recommends_hold(cfg):
    """No rain, no inflow, moderate storage -> there is nothing to pre-release."""
    a = reservoir.build_advisory("radhanagari", cfg, 0.0, 0.0, "t", 0, 60.0)
    assert a.forecast_inflow_m3s == pytest.approx(0.0, abs=1e-9)
    assert a.recommended_action == "hold"
    assert a.recommended_release_m3s == pytest.approx(0.0, abs=1e-9)


def test_full_reservoir_draws_down_even_with_zero_inflow(cfg):
    """A reservoir already ABOVE the flood cushion draws down, rain or no rain.

    This documents a deliberate boundary in the rule, and it is worth stating
    because the obvious first guess is wrong.

    "Zero inflow means hold" is right at ordinary storage levels -- and
    ``test_zero_inflow_recommends_hold`` asserts exactly that at 60 %. But at
    100 % the reservoir is *already* eating the flood cushion that monsoon
    operation exists to preserve. Recommending "hold" there would mean entering
    the next storm with no room to absorb it, which is the failure mode the
    whole module is meant to warn about. Restoring the cushion is the correct
    recommendation, and the trigger is current storage, not forecast inflow.

    So the rule is: inflow drives *pre*-release; storage above the cushion top
    drives drawdown. Both can act independently.
    """
    a = reservoir.build_advisory("radhanagari", cfg, 0.0, 0.0, "t", 0, 100.0)
    assert a.forecast_inflow_m3s == pytest.approx(0.0, abs=1e-9)
    assert a.recommended_release_m3s > 0.0
    assert a.binding_constraint == "storage pressure"
    # And the drawdown must actually restore the cushion rather than overshoot.
    cushion_top_pct = 100.0 * (1.0 - float(
        cfg["reservoirs"]["dams"]["radhanagari"]["flood_cushion_fraction"]))
    assert a.projected_storage_pct <= cushion_top_pct + 1e-6


def test_mass_balance_and_physical_bounds(cfg, dam_cfg):
    """storage_next == storage_now + inflow - release, clamped to [dead, gross]."""
    dead = float(dam_cfg["dead_storage_mcm"])
    gross = float(dam_cfg["gross_storage_mcm"])
    for pct in STORAGE_SWEEP:
        for rain in RAIN_SWEEP:
            a = reservoir.build_advisory(
                "radhanagari", cfg, rain, 300.0, "t", 0, float(pct))
            expected = (a.current_storage_mcm
                        + a.forecast_inflow_volume_mcm
                        - a.recommended_release_volume_mcm)
            expected = min(max(expected, dead), gross)
            assert a.projected_storage_mcm == pytest.approx(expected, abs=0.02), (
                "mass balance violated at storage {}%, rain {} mm".format(pct, rain))
            assert dead - 1e-6 <= a.projected_storage_mcm <= gross + 1e-6, (
                "projected storage {} outside [{}, {}]".format(
                    a.projected_storage_mcm, dead, gross))


def test_release_never_exceeds_available_water(cfg, dam_cfg):
    """Cannot release more than is physically present above dead storage."""
    dead = float(dam_cfg["dead_storage_mcm"])
    for pct in [0, 5, 10, 50]:
        a = reservoir.build_advisory("radhanagari", cfg, 400.0, 300.0, "t", 0, float(pct))
        available = max(a.current_storage_mcm - dead, 0.0) + a.forecast_inflow_volume_mcm
        assert a.recommended_release_volume_mcm <= available + 1e-6


def test_downstream_veto_blocks_release_when_basin_is_flooding(cfg):
    """The rule the module exists for: never add water to an already-flooding reach."""
    hold_at = int(cfg["advisory"]["downstream_hold_at_level"])
    high = reservoir.build_advisory("radhanagari", cfg, 400.0, 300.0, "t", 0, 95.0)
    assert high.recommended_release_m3s > 0, "expected a release with no veto"

    for level in range(hold_at, 4):
        vetoed = reservoir.build_advisory(
            "radhanagari", cfg, 400.0, 300.0, "t", level, 95.0)
        assert vetoed.recommended_release_m3s == pytest.approx(0.0, abs=1e-9)
        assert vetoed.recommended_action == "hold"
        assert "veto" in vetoed.binding_constraint


def test_release_is_monotonic_non_decreasing_in_storage(cfg):
    """More water behind the dam can never justify *less* pre-release."""
    prev = -1.0
    for pct in [0, 20, 40, 60, 70, 80, 90, 95]:
        a = reservoir.build_advisory("radhanagari", cfg, 200.0, 300.0, "t", 0, float(pct))
        assert a.recommended_release_m3s >= prev - 1e-9, (
            "release fell from {} to {} as storage rose to {}%".format(
                prev, a.recommended_release_m3s, pct))
        prev = a.recommended_release_m3s


def test_inflow_is_monotonic_in_rainfall(cfg, dam_cfg):
    prev = -1.0
    for rain in RAIN_SWEEP:
        i = reservoir.estimate_inflow(
            rain, 300.0, float(dam_cfg["catchment_area_km2"]),
            float(dam_cfg["catchment_curve_number"]), 24.0)
        assert i["inflow_m3s"] >= prev - 1e-9
        prev = i["inflow_m3s"]


def test_advisory_declares_itself_unvalidated_and_names_its_stand_ins(cfg):
    """Honesty is a functional requirement here, so it gets a test."""
    a = reservoir.build_advisory("radhanagari", cfg, 100.0, 100.0, "t", 0, 70.0)
    assert a.advisory_only is True
    assert a.validated is False
    assert a.validation_note.strip()
    assert a.synthetic_inputs, "must name which inputs are stand-ins"
    joined = " ".join(a.synthetic_inputs).lower()
    for expected in ("storage", "catchment", "conveyance"):
        assert expected in joined, "stand-in list should mention " + expected
    assert a.real_inputs, "must also name what is genuinely observed"


# ===========================================================================
# Landslide susceptibility proxy
# ===========================================================================
def _flat_hydro(shape, name="cropland"):
    return np.full(shape, HYDRO_ORDER.index(name), dtype="int8")


def test_landslide_config_is_marked_unvalidated(cfg):
    assert cfg["landslide"]["validated"] is False
    assert ls.VALIDATED is False


def test_slope_class_is_monotonic_in_slope(cfg):
    th = cfg["landslide"]["slope_thresholds_deg"]
    slopes = np.array([[0, 5, 9.9, 10, 14.9, 15, 24.9, 25, 45, 89]], dtype="float32")
    classes = ls.slope_class(slopes, th)
    assert np.all(np.diff(classes[0]) >= 0), "slope class must never decrease"
    assert classes[0][0] == ls.CLASS_NEGLIGIBLE
    assert classes[0][-1] == ls.CLASS_HIGH


def test_susceptibility_is_monotonic_non_decreasing_with_slope(cfg):
    """Holding rainfall and land cover fixed, steeper never means safer.

    Same spirit as test_scs_runoff_is_monotonic_and_bounded in the flood tests.
    """
    slopes = np.array([[0, 2, 5, 8, 10, 12, 15, 18, 22, 25, 30, 40, 60]],
                      dtype="float32")
    hydro = _flat_hydro(slopes.shape)
    for ant, inten in [(0, 0), (50, 30), (150, 80), (300, 200)]:
        res = ls.compute_susceptibility(slopes, hydro, ant, inten, cfg["landslide"])
        s = res["susceptibility"][0]
        assert np.all(np.diff(s) >= 0), (
            "susceptibility decreased with steeper slope at antecedent {} mm, "
            "intensity {} mm: {}".format(ant, inten, s.tolist()))


def test_flat_terrain_is_never_high_susceptibility(cfg):
    """No amount of rain may manufacture landslide hazard on flat ground."""
    flat = np.zeros((12, 12), dtype="float32")
    hydro = _flat_hydro(flat.shape, "bare_soil")   # the most susceptible cover
    for ant, inten in [(0, 0), (200, 150), (1000, 1000), (5000, 5000)]:
        res = ls.compute_susceptibility(flat, hydro, ant, inten, cfg["landslide"])
        assert res["susceptibility"].max() == ls.CLASS_NEGLIGIBLE, (
            "flat terrain classified above negligible at antecedent {} mm, "
            "intensity {} mm".format(ant, inten))


def test_dry_conditions_produce_no_elevated_susceptibility(cfg):
    """Regression test: a rainfall-triggered advisory must not fire when dry.

    This locks in a real bug found during the build. The first version combined
    the terrain class with the rainfall trigger ADDITIVELY and then clipped to
    the terrain ceiling. For any land cover with weight 1.0 the clip always
    bound, so the output sat at the terrain ceiling even at ZERO rainfall -- on
    the real Kolhapur DEM that produced 21 cells of elevated susceptibility on a
    completely dry day. Verified to fail against that version.

    The fix made the rainfall trigger multiplicative (TRIGGER_FACTOR), so dry
    weather de-rates rather than passing through.
    """
    grid_shape = (40, 40)
    # Steep terrain AND the most susceptible land cover: the worst case for
    # a false alarm, which is exactly where the old rule broke.
    steep = np.full(grid_shape, 45.0, dtype="float32")
    bare = _flat_hydro(grid_shape, "bare_soil")
    res = ls.compute_susceptibility(steep, bare, 0.0, 0.0, cfg["landslide"])
    assert res["trigger_level"] == 0
    assert res["susceptibility"].max() < ls.CLASS_HIGH, (
        "dry weather must not yield High susceptibility even on steep bare slopes")


def test_susceptibility_is_non_decreasing_in_rainfall(cfg):
    """More rain can never make a slope safer, holding terrain fixed."""
    steep = np.full((20, 20), 30.0, dtype="float32")
    bare = _flat_hydro(steep.shape, "bare_soil")
    prev = -1
    for ant, inten in [(0, 0), (120, 70), (250, 150), (500, 400)]:
        res = ls.compute_susceptibility(steep, bare, ant, inten, cfg["landslide"])
        m = int(res["susceptibility"].max())
        assert m >= prev, (
            "susceptibility fell from {} to {} as rainfall rose".format(prev, m))
        prev = m


def test_gentle_terrain_never_reaches_high_regardless_of_rainfall(cfg):
    """Rainfall may promote within the terrain ceiling, never beyond it."""
    gentle = np.full((10, 10), 12.0, dtype="float32")   # 'low' slope class
    hydro = _flat_hydro(gentle.shape, "bare_soil")
    res = ls.compute_susceptibility(gentle, hydro, 5000.0, 5000.0, cfg["landslide"])
    assert res["susceptibility"].max() <= ls.CLASS_LOW


def test_rainfall_trigger_level_ordering(cfg):
    t = cfg["landslide"]["rainfall_trigger"]
    dry, _ = ls.rainfall_trigger_level(0, 0, t)
    mid, _ = ls.rainfall_trigger_level(float(t["antecedent_5day_mm_moderate"]), 0, t)
    wet, _ = ls.rainfall_trigger_level(float(t["antecedent_5day_mm_high"]), 0, t)
    assert dry == 0 and mid == 1 and wet == 2
    # Either channel alone is sufficient.
    burst, _ = ls.rainfall_trigger_level(0, float(t["intensity_24h_mm_high"]), t)
    assert burst == 2


def test_water_bodies_are_never_landslide_hazard(cfg):
    slopes = np.full((6, 6), 40.0, dtype="float32")   # steep
    hydro = _flat_hydro(slopes.shape, "water")
    res = ls.compute_susceptibility(slopes, hydro, 300.0, 200.0, cfg["landslide"])
    assert res["susceptibility"].max() == ls.CLASS_NEGLIGIBLE


def test_susceptibility_output_is_on_the_analysis_grid(cfg):
    """Same grid-alignment discipline as every other raster in the pipeline."""
    grid = build_grid(cfg)
    slopes = np.zeros(grid.shape, dtype="float32")
    hydro = _flat_hydro(grid.shape)
    res = ls.compute_susceptibility(slopes, hydro, 100.0, 100.0, cfg["landslide"])
    assert res["susceptibility"].shape == grid.shape
    assert res["susceptibility"].shape == (grid.height, grid.width)


def test_summary_areas_sum_to_the_full_aoi(cfg):
    grid = build_grid(cfg)
    slopes = np.random.default_rng(0).uniform(0, 40, grid.shape).astype("float32")
    hydro = _flat_hydro(grid.shape)
    res = ls.compute_susceptibility(slopes, hydro, 150.0, 80.0, cfg["landslide"])
    summary = ls.summarise(res["susceptibility"], hydro, grid.cell_area_m2,
                           list(cfg["landslide"]["class_labels"]))
    total_cells = sum(v["cells"] for v in summary["per_class"].values())
    assert total_cells == grid.width * grid.height
    total_pct = sum(v["pct_of_aoi"] for v in summary["per_class"].values())
    assert total_pct == pytest.approx(100.0, abs=0.01)


def test_slope_class_rejects_unordered_thresholds():
    bad = {"negligible": 0.0, "low": 25.0, "moderate": 15.0, "high": 30.0}
    with pytest.raises(ValueError):
        ls.slope_class(np.zeros((3, 3), dtype="float32"), bad)

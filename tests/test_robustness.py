"""Failure-path and robustness tests added by the polish pass.

Everything here is ADDITIVE and exercises paths the existing suites do not:
malformed configuration, absent pipeline inputs, out-of-range API parameters,
and the extreme ends of the advisory input ranges.

None of these tests touch production logic or assert against any computed
result. They assert that the system FAILS WELL -- clear, actionable, and
without corrupting anything -- which is a separate property from being correct,
and one the project had no coverage for.

A note on scope: the flood model's skill scores, the terrain measurements and
both advisories' "unvalidated" status are treated as frozen. Nothing here
re-derives or re-checks a number; where a test touches a computed value it only
asserts a structural invariant (finite, bounded, present), never a magnitude.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrsac_twin.common.config import Config, load_config  # noqa: E402
from mrsac_twin.common.inputs import (  # noqa: E402
    MissingInputError,
    require_any,
    require_dir,
    require_file,
    run_stage,
)
from mrsac_twin.layer3_features import landslide_susceptibility as ls  # noqa: E402
from mrsac_twin.layer3_features.lulc import HYDRO_ORDER  # noqa: E402
from mrsac_twin.layer4_model import reservoir  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ===========================================================================
# Configuration: malformed, missing and tampered
# ===========================================================================
def test_missing_config_file_raises_clear_error(tmp_path):
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError) as exc:
        load_config(missing)
    assert "nope.yaml" in str(exc.value), "the error must name the file it wanted"


def test_malformed_yaml_is_rejected(tmp_path):
    bad = tmp_path / "broken.yaml"
    bad.write_text("aoi: {unclosed: [1, 2\n  grid: oops\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_config(bad)


def test_config_missing_a_required_block_fails_at_use_site(tmp_path):
    """A config that parses but omits a block must not fail silently later.

    ``Config`` is a thin wrapper, so a missing block surfaces as a KeyError at
    the point of use rather than at load. This test pins that behaviour so a
    future refactor cannot quietly turn it into a None that propagates.
    """
    partial = tmp_path / "partial.yaml"
    partial.write_text(yaml.safe_dump({"paths": {"data_raw": "data/raw"}}),
                       encoding="utf-8")
    cfg = load_config(partial)
    with pytest.raises(KeyError):
        _ = cfg["hydrology"]


def test_unknown_event_name_lists_the_valid_ones(cfg):
    with pytest.raises(KeyError) as exc:
        cfg.event("kolhapur_1999")
    msg = str(exc.value)
    for known in cfg.event_names:
        assert known in msg, "the error should list the events that DO exist"


# ---- the honesty flags ----------------------------------------------------
def test_advisory_honesty_flags_are_false_in_the_shipped_config(cfg):
    """Both advisory modules must declare themselves unvalidated.

    These flags are the machine-readable form of the README's central claim.
    """
    assert cfg["reservoirs"]["verified"] is False
    assert cfg["landslide"]["validated"] is False
    assert ls.VALIDATED is False
    assert reservoir.ADVISORY_ONLY is True


def test_honesty_flags_cannot_be_flipped_by_running_the_modules(cfg):
    """No code path may mutate the config's honesty flags at runtime.

    The flags could in principle be flipped by a human editing
    config/kolhapur.yaml -- that is a deliberate, reviewable act. What must NOT
    be possible is for them to drift to true as a side effect of using the
    modules. ``load_config`` is memoised, so a mutation would persist for the
    whole process and silently relabel every subsequent output as validated.
    """
    reservoir.build_advisory("radhanagari", cfg, 200.0, 300.0, "t", 0, 90.0)
    slopes = np.full((8, 8), 30.0, dtype="float32")
    hydro = np.full(slopes.shape, HYDRO_ORDER.index("bare_soil"), dtype="int8")
    ls.compute_susceptibility(slopes, hydro, 300.0, 200.0, cfg["landslide"])

    reloaded = load_config()
    assert reloaded["reservoirs"]["verified"] is False
    assert reloaded["landslide"]["validated"] is False


def test_every_advisory_output_declares_itself_unvalidated(cfg):
    """Structural check on the shipped JSON products, if they have been built."""
    for event in cfg.event_names:
        d = cfg.dir("processed", "advisories", event)
        res = d / "reservoir_advisory.json"
        lnd = d / "landslide_summary.json"
        if res.exists():
            j = json.loads(res.read_text(encoding="utf-8"))
            assert j["validated"] is False
            assert j["advisory_only"] is True
            assert j["headline_caveat"].strip()
        if lnd.exists():
            j = json.loads(lnd.read_text(encoding="utf-8"))
            assert j["validated"] is False
            assert j["headline_caveat"].strip()
            assert "skill" not in json.dumps(j.get("summary", {})).lower(), (
                "an unvalidated product must not carry anything skill-shaped")


# ===========================================================================
# Missing pipeline inputs
# ===========================================================================
def test_require_file_names_the_producing_stage(tmp_path):
    with pytest.raises(MissingInputError) as exc:
        require_file(tmp_path / "absent.tif", what="a raster",
                     produced_by="python scripts/03_features.py")
    msg = str(exc.value)
    assert "absent.tif" in msg, "must name the missing path"
    assert "03_features.py" in msg, "must name the command that creates it"
    assert "Run that first" in msg


def test_require_file_returns_the_path_when_present(tmp_path):
    p = tmp_path / "there.tif"
    p.write_bytes(b"x")
    assert require_file(p, what="x", produced_by="y") == p


def test_require_file_hint_is_included(tmp_path):
    with pytest.raises(MissingInputError) as exc:
        require_file(tmp_path / "gone.tif", what="ground truth",
                     produced_by="scripts/03_features.py",
                     hint="2019 has no Sentinel-1 coverage")
    assert "2019 has no Sentinel-1 coverage" in str(exc.value)


def test_require_dir_rejects_empty_directory(tmp_path):
    empty = tmp_path / "d"
    empty.mkdir()
    with pytest.raises(MissingInputError):
        require_dir(empty, what="scenes", produced_by="scripts/01_ingest.py",
                    pattern="*.tif")
    (empty / "a.tif").write_bytes(b"x")
    assert require_dir(empty, what="scenes", produced_by="x", pattern="*.tif") == empty


def test_require_any_lists_all_candidates(tmp_path):
    with pytest.raises(MissingInputError) as exc:
        require_any([tmp_path / "a.tif", tmp_path / "b.tif"],
                    what="either raster", produced_by="scripts/03_features.py")
    msg = str(exc.value)
    assert "a.tif" in msg and "b.tif" in msg


def test_run_stage_converts_missing_input_to_exit_code_2():
    """A missing input is an operating condition, not a crash: exit 2, no traceback."""
    import logging

    log = logging.getLogger("test.stage")

    def main_missing():
        raise MissingInputError("Missing thing:\n    /x\n  This is produced by: y")

    assert run_stage(main_missing, log) == 2


def test_run_stage_passes_through_success():
    import logging

    assert run_stage(lambda: 0, logging.getLogger("test.stage")) == 0


def test_run_stage_does_not_swallow_real_bugs():
    """An unexpected exception must still surface -- that traceback IS information."""
    import logging

    def main_buggy():
        raise ZeroDivisionError("a real bug")

    with pytest.raises(ZeroDivisionError):
        run_stage(main_buggy, logging.getLogger("test.stage"))


# ===========================================================================
# Advisory input extremes
# ===========================================================================
ZERO_AND_EXTREME = [0.0, 1e-9, 1000.0, 5000.0]


def test_reservoir_survives_zero_and_extreme_rainfall(cfg):
    """No input in the plausible-to-absurd range may produce a nonsense release."""
    dam = cfg["reservoirs"]["dams"]["radhanagari"]
    for rain in ZERO_AND_EXTREME:
        for ant in (0.0, 5000.0):
            for pct in (0.0, 50.0, 100.0):
                a = reservoir.build_advisory(
                    "radhanagari", cfg, rain, ant, "t", 0, pct)
                assert np.isfinite(a.recommended_release_m3s)
                assert np.isfinite(a.projected_storage_mcm)
                assert 0.0 <= a.recommended_release_m3s <= float(
                    dam["downstream_safe_conveyance_m3s"]) + 1e-6
                assert float(dam["dead_storage_mcm"]) - 1e-6 <= a.projected_storage_mcm
                assert a.projected_storage_mcm <= float(dam["gross_storage_mcm"]) + 1e-6


def test_reservoir_rejects_an_unknown_dam(cfg):
    with pytest.raises(KeyError):
        reservoir.build_advisory("no_such_dam", cfg, 100.0, 100.0, "t", 0, 70.0)


def test_landslide_survives_zero_and_extreme_rainfall(cfg):
    slopes = np.array([[0.0, 5.0, 15.0, 30.0, 60.0, 89.0]], dtype="float32")
    hydro = np.full(slopes.shape, HYDRO_ORDER.index("bare_soil"), dtype="int8")
    for ant in ZERO_AND_EXTREME:
        for inten in ZERO_AND_EXTREME:
            res = ls.compute_susceptibility(slopes, hydro, ant, inten,
                                            cfg["landslide"])
            s = res["susceptibility"]
            assert s.min() >= ls.CLASS_NEGLIGIBLE
            assert s.max() <= ls.CLASS_HIGH
            assert np.all(np.diff(s[0]) >= 0), "monotonicity must hold at any rainfall"
            assert s[0][0] == ls.CLASS_NEGLIGIBLE, "flat cell must stay negligible"


def test_landslide_handles_a_degenerate_single_cell_grid(cfg):
    slopes = np.array([[0.0]], dtype="float32")
    hydro = np.array([[HYDRO_ORDER.index("cropland")]], dtype="int8")
    res = ls.compute_susceptibility(slopes, hydro, 100.0, 100.0, cfg["landslide"])
    assert res["susceptibility"].shape == (1, 1)


def test_landslide_summary_is_consistent_on_an_all_water_grid(cfg):
    """Water is never a landslide hazard, so every cell must land in class 0."""
    slopes = np.full((10, 10), 45.0, dtype="float32")
    hydro = np.full(slopes.shape, HYDRO_ORDER.index("water"), dtype="int8")
    res = ls.compute_susceptibility(slopes, hydro, 500.0, 500.0, cfg["landslide"])
    summary = ls.summarise(res["susceptibility"], hydro, 900.0,
                           list(cfg["landslide"]["class_labels"]))
    assert summary["elevated_cells"] == 0
    assert summary["any_elevated_on_inhabited_land"] is False


# ===========================================================================
# Credentials hygiene
# ===========================================================================
def test_credentials_helper_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("MRSAC_TEST_USERNAME", raising=False)
    monkeypatch.delenv("MRSAC_TEST_PASSWORD", raising=False)
    user, pwd = Config.credentials("MRSAC_TEST")
    assert user is None and pwd is None


def test_dotenv_contains_no_real_credentials():
    """`.env` must hold placeholders only. It is gitignored, but verify anyway.

    The README states no credentials are required for any part of the pipeline.
    If this ever fails, someone has put a real secret in a file that is one
    ``git add -f`` away from being published.
    """
    env = ROOT / ".env"
    if not env.exists():
        pytest.skip(".env not present")
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        assert value.strip() in ("", '""', "''"), (
            "{} in .env appears to hold a real value; the pipeline needs none "
            "and this file must stay placeholder-only".format(key.strip()))

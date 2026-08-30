"""Layer-5 API contract tests, added by the polish pass.

Runs the FastAPI app in-process through ``TestClient`` -- no server, no port,
no network. The tests cover the API's *contract*, not the values it serves:

  * unknown event names 404 with guidance rather than a confusing "run stage X
    for an event that does not exist";
  * out-of-range query parameters 422 rather than 500;
  * every endpoint is documented in the generated OpenAPI schema;
  * the honesty fields (``validated``, ``advisory_only``, ``headline_caveat``)
    are present on every advisory response.

Endpoints whose data has not been generated yet return 404, and that is a valid
outcome here -- these tests assert "404 or 200 with the right shape", never
"the pipeline must have been run first". They therefore pass on a fresh clone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrsac_twin.layer5_api.app import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def known_event():
    from mrsac_twin.common.config import load_config

    return load_config().event_names[-1]


# ---------------------------------------------------------------------------
# Always-available endpoints
# ---------------------------------------------------------------------------
def test_health_reports_every_layer(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    for key in ("status", "grid", "pipeline_outputs", "nowcasts_available",
                "advisories_available", "disclaimer"):
        assert key in j, "missing /health field: " + key
    # The two Phase-1b modules must be represented, per event.
    for flags in j["advisories_available"].values():
        assert "reservoir" in flags and "landslide" in flags


def test_health_disclaimer_is_present(client):
    assert "not for public emergency use" in client.get("/health").json()["disclaimer"].lower()


def test_events_lists_configured_events(client, known_event):
    j = client.get("/events").json()
    assert known_event in j
    assert "ground_truth_available" in j[known_event]


def test_provenance_separates_real_from_stand_in(client):
    j = client.get("/provenance").json()
    for key in ("real_observed", "synthetic_stand_ins", "unvalidated_proxies",
                "not_available_at_all"):
        assert key in j, "missing /provenance section: " + key
    assert "reservoir_release_advisory" in j["unvalidated_proxies"]
    assert "landslide_susceptibility" in j["unvalidated_proxies"]


# ---------------------------------------------------------------------------
# Unknown events -> 404 with actionable detail
# ---------------------------------------------------------------------------
UNKNOWN_EVENT_ROUTES = [
    "/nowcast/{}",
    "/nowcast/{}/raster",
    "/alerts/{}",
    "/stations/{}",
    "/reservoir/{}",
    "/landslide/{}",
    "/landslide/{}/raster",
]


@pytest.mark.parametrize("route", UNKNOWN_EVENT_ROUTES)
def test_unknown_event_returns_404_naming_the_valid_events(client, route):
    r = client.get(route.format("definitely_not_an_event"))
    assert r.status_code == 404, "expected 404, got {} for {}".format(r.status_code, route)
    detail = r.json()["detail"]
    assert "Unknown event" in detail
    assert "kolhapur" in detail.lower(), "the 404 should list the real event names"


# ---------------------------------------------------------------------------
# Bad parameters -> 422, never 500
# ---------------------------------------------------------------------------
BAD_PARAMS = [
    ("/nowcast/{}/raster", {"lead_h": -1}),
    ("/nowcast/{}/raster", {"lead_h": 9999}),
    ("/nowcast/{}/raster", {"max_size": 1}),
    ("/nowcast/{}/raster", {"max_size": 999999}),
    ("/landslide/{}/raster", {"max_size": 0}),
    ("/landslide/{}/raster", {"max_size": 100000}),
]


@pytest.mark.parametrize("route,params", BAD_PARAMS)
def test_out_of_range_parameters_return_422(client, known_event, route, params):
    r = client.get(route.format(known_event), params=params)
    assert r.status_code == 422, (
        "expected 422 for {} {}, got {}".format(route, params, r.status_code))


@pytest.mark.parametrize("route", ["/nowcast/{}/raster", "/landslide/{}/raster"])
def test_non_integer_parameter_returns_422(client, known_event, route):
    r = client.get(route.format(known_event), params={"max_size": "big"})
    assert r.status_code == 422


def test_no_endpoint_returns_500_for_a_missing_product(client):
    """Absent data must be 404, never an unhandled 500."""
    for route in UNKNOWN_EVENT_ROUTES:
        r = client.get(route.format("kolhapur_2019"))
        assert r.status_code != 500, "500 from {}".format(route)
        assert r.status_code in (200, 404)


# ---------------------------------------------------------------------------
# Advisory honesty fields travel with the payload
# ---------------------------------------------------------------------------
def test_reservoir_response_declares_itself_unvalidated(client, known_event):
    r = client.get("/reservoir/{}".format(known_event))
    if r.status_code == 404:
        pytest.skip("reservoir advisory not generated in this working tree")
    j = r.json()
    assert j["validated"] is False
    assert j["advisory_only"] is True
    assert j["headline_caveat"].strip()
    for dam in j["dams"].values():
        assert dam["synthetic_inputs"], "each dam must name its stand-in inputs"
        assert dam["validated"] is False


def test_landslide_response_declares_itself_unvalidated(client, known_event):
    r = client.get("/landslide/{}".format(known_event))
    if r.status_code == 404:
        pytest.skip("landslide advisory not generated in this working tree")
    j = r.json()
    assert j["validated"] is False
    assert j["headline_caveat"].strip()
    assert "validation_note" in j


def test_landslide_raster_uses_maximum_downsampling(client, known_event):
    """A hazard layer must not be averaged away when downsampled for display."""
    r = client.get("/landslide/{}/raster".format(known_event), params={"max_size": 64})
    if r.status_code == 404:
        pytest.skip("landslide raster not generated in this working tree")
    j = r.json()
    assert "maximum" in j["downsample_method"]
    assert j["validated"] is False


# ---------------------------------------------------------------------------
# OpenAPI completeness -- /docs must read as a full reference
# ---------------------------------------------------------------------------
def test_every_endpoint_has_a_summary_and_tag(client):
    spec = client.get("/openapi.json").json()
    undocumented = []
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            if not op.get("summary") or not op.get("tags"):
                undocumented.append("{} {}".format(method.upper(), path))
    assert not undocumented, "undocumented endpoints: {}".format(undocumented)


def test_openapi_description_warns_about_low_skill(client):
    spec = client.get("/openapi.json").json()
    desc = spec["info"]["description"].lower()
    assert "not for public emergency use" in desc
    assert "skill is low" in desc, (
        "the API's own description must carry the headline caveat")


def test_openapi_tag_groups_are_declared(client):
    spec = client.get("/openapi.json").json()
    names = {t["name"] for t in spec.get("tags", [])}
    assert {"service", "nowcast", "advisories", "evidence"} <= names

"""RTDAS stand-in -- Report Section 4 Layer 1, Section 11 "Data-access dependency".

==========================================================================
  EVERYTHING THIS MODULE PRODUCES IS SYNTHETIC. IT IS NOT MRSAC DATA.
==========================================================================

The real system's primary real-time input is RTDAS: 249 telemetric ground
stations across the Krishna-Bhima basin reporting rainfall, water level and
weather every 15-30 minutes. That feed is INTERNAL to MRSAC / the Water
Resources Department and is not available to this Phase-1 build (Report S6:
"Internal -- request access via internship supervisor").

Rather than block the pipeline, this module manufactures a stand-in feed that
matches the *schema and cadence* RTDAS would deliver, so that Layers 2-6 are
written against the interface they will really consume. When RTDAS access is
granted, this module is replaced by a real API client and nothing downstream
changes -- that is the whole point of the report's layered design.

WHAT IS REAL vs WHAT IS INVENTED HERE
-------------------------------------
REAL     : the daily rainfall TOTALS, which come from IMD's observed 0.25 deg
           gridded product for the actual event dates.
INVENTED : (a) the sub-daily shape used to split each daily total into hourly
               values -- a fixed, seeded, published-form design hyetograph;
           (b) the spatial scatter across individual station locations;
           (c) the river-stage series, which is a conceptual linear-reservoir
               response to catchment rainfall, NOT a gauge reading and NOT
               referenced to the WRD datum.

Consequences, which must be stated in any presentation of this work:
  * Sub-daily rainfall TIMING in the nowcast is not observationally grounded.
  * The river-stage KPI and its Warning/Critical thresholds are a demonstration
    of the alerting mechanism, not a real-world stage forecast.
  * Every record carries ``synthetic=True`` and every station id is prefixed
    ``SYN-``, so synthetic values cannot silently leak into a result that is
    presented as observed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.config import Config, load_config
from ..common.logging_utils import get_logger

log = get_logger("layer1.rtdas_stub")

SYNTHETIC = True  # module-level flag; imported by the API/dashboard for banners

# A normalised 24-hour design hyetograph. Fractions sum to 1.0.
# Shape: a front-loaded monsoon burst with a secondary late-afternoon
# orographic peak, which is the qualitative pattern reported for Western Ghats
# monsoon spells. It is a DESIGN curve, not an observation.
DESIGN_HYETOGRAPH = np.array(
    [0.020, 0.018, 0.020, 0.028, 0.045, 0.070, 0.090, 0.085, 0.070, 0.052,
     0.038, 0.030, 0.026, 0.026, 0.030, 0.040, 0.055, 0.068, 0.062, 0.048,
     0.036, 0.028, 0.022, 0.013]
)
DESIGN_HYETOGRAPH = DESIGN_HYETOGRAPH / DESIGN_HYETOGRAPH.sum()

# Representative station locations in and around the Kolhapur AOI.
# Names are real places; the COORDINATES ARE APPROXIMATE and the readings are
# synthetic. These are NOT the true RTDAS station registry.
STATION_TEMPLATE = [
    ("SYN-KOP-01", "Rajaram Bandhara", 74.245, 16.690, "river_stage"),
    ("SYN-KOP-02", "Sutarwadi", 74.216, 16.671, "river_stage"),
    ("SYN-KOP-03", "Kolhapur city (Shahupuri)", 74.238, 16.708, "rainfall"),
    ("SYN-KOP-04", "Rajaram ward", 74.211, 16.731, "rainfall"),
    ("SYN-KOP-05", "Ruikar Colony", 74.276, 16.679, "rainfall"),
    ("SYN-KOP-06", "Kadamwadi", 74.288, 16.722, "rainfall"),
    ("SYN-KOP-07", "Panchganga upstream", 74.262, 16.745, "river_stage"),
    ("SYN-KOP-08", "Ichalkaranji direction", 74.294, 16.657, "rainfall"),
]


def station_registry(cfg: Config | None = None) -> pd.DataFrame:
    """The synthetic station table, in the shape an RTDAS registry would take."""
    cfg = cfg or load_config()
    df = pd.DataFrame(
        STATION_TEMPLATE, columns=["station_id", "name", "lon", "lat", "kind"]
    )
    df["synthetic"] = SYNTHETIC
    df["source"] = "SYNTHETIC STAND-IN (RTDAS not available)"
    return df


def disaggregate_to_hourly(
    daily: pd.DataFrame, seed: int = 42, jitter: float = 0.18
) -> pd.DataFrame:
    """Split observed IMD daily totals into an hourly series.

    ``daily`` must have a DatetimeIndex and a ``rain_mm`` column.

    The daily TOTAL is preserved exactly (the real, observed quantity); only its
    distribution within the day is invented. A small seeded multiplicative
    jitter avoids every storm having an identical silhouette, which would look
    artificial on the dashboard chart.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for day, row in daily.iterrows():
        total = float(row["rain_mm"])
        if not np.isfinite(total) or total < 0:
            total = 0.0
        weights = DESIGN_HYETOGRAPH * (1.0 + rng.normal(0, jitter, 24))
        weights = np.clip(weights, 0.0, None)
        weights = weights / weights.sum() if weights.sum() > 0 else DESIGN_HYETOGRAPH
        hourly = weights * total  # daily total preserved exactly
        # Kept as an explicit hour-by-hour loop rather than a comprehension:
        # this is the exact point where a real DAILY observation is spread over
        # 24 synthetic hours, and it is the line a reviewer will want to read
        # closely. Legibility beats the micro-optimisation here -- the function
        # runs once per event over ~59 days.
        for h in range(24):
            rows.append(  # noqa: PERF401
                (pd.Timestamp(day) + pd.Timedelta(hours=h), float(hourly[h])))

    out = pd.DataFrame(rows, columns=["timestamp", "rain_mm"]).set_index("timestamp")
    out["rain_mm"] = out["rain_mm"].astype("float32")
    # Rolling accumulations -- the "rainfall-runoff features" of Report Layer 3.
    out["rain_1h"] = out["rain_mm"]
    out["rain_3h"] = out["rain_mm"].rolling(3, min_periods=1).sum().astype("float32")
    out["rain_6h"] = out["rain_mm"].rolling(6, min_periods=1).sum().astype("float32")
    out["rain_24h"] = out["rain_mm"].rolling(24, min_periods=1).sum().astype("float32")
    out["rain_72h"] = out["rain_mm"].rolling(72, min_periods=1).sum().astype("float32")
    out["synthetic_timing"] = True
    return out


def simulate_river_stage(hourly: pd.DataFrame, cfg: Config | None = None) -> pd.Series:
    """Conceptual river-stage proxy at the Rajaram Bandhara gauge.

    !! THIS IS NOT A GAUGE READING AND NOT A CALIBRATED FORECAST. !!

    A two-store linear reservoir: rainfall fills a fast (surface) store and a
    slow (baseflow) store, each draining exponentially; total outflow is mapped
    to a stage through a power-law rating curve. Parameters are plausible for a
    catchment of this size but are NOT fitted to any observed hydrograph,
    because no observed Panchganga stage series was available for this build.

    Its only legitimate use here is to demonstrate that the alerting mechanism
    (Report S5: threshold + trend rules) works end to end.
    """
    cfg = cfg or load_config()
    warn = float(cfg["alerts"]["river_stage"]["warning_level_m"])

    rain = hourly["rain_mm"].to_numpy(dtype="float64")
    n = len(rain)
    k_fast, k_slow = 8.0, 120.0   # store residence times, hours
    split_fast = 0.45             # fraction of rainfall entering the fast store

    fast = np.zeros(n)
    slow = np.zeros(n)
    s_f = s_s = 0.0
    for i in range(n):
        s_f = s_f * np.exp(-1.0 / k_fast) + split_fast * rain[i]
        s_s = s_s * np.exp(-1.0 / k_slow) + (1 - split_fast) * rain[i]
        fast[i], slow[i] = s_f, s_s

    q = fast / k_fast + slow / k_slow          # outflow, mm/h equivalent
    # Rating curve anchored so that the dry-season floor sits ~4 m below the
    # configured warning level. The anchor is a presentation choice, not a datum.
    base = warn - 4.0
    stage = base + 1.35 * np.power(np.clip(q, 0, None), 0.62)

    s = pd.Series(stage.astype("float32"), index=hourly.index, name="river_stage_m")
    s.attrs["synthetic"] = True
    s.attrs["note"] = "Conceptual linear-reservoir proxy. NOT a WRD gauge reading."
    return s


def build_station_feed(
    daily_rain: pd.DataFrame, cfg: Config | None = None, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce the full stand-in RTDAS feed for an event period.

    Returns ``(catchment_hourly, station_long)`` where:
      * ``catchment_hourly`` is the AOI-mean hourly series plus accumulations
        and the synthetic stage -- what the model actually consumes.
      * ``station_long`` is a tidy per-station, per-timestamp table in the
        shape the dashboard's station markers and the API's /stations endpoint
        expect.
    """
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)

    hourly = disaggregate_to_hourly(daily_rain, seed=seed)
    hourly["river_stage_m"] = simulate_river_stage(hourly, cfg)

    stations = station_registry(cfg)
    records = []
    for _, st in stations.iterrows():
        # Per-station multiplier: spatial rainfall variability across the AOI.
        # Purely invented; IMD's single 0.25 deg cell contains no such detail.
        factor = float(np.clip(rng.normal(1.0, 0.15), 0.6, 1.5))
        for ts, row in hourly.iterrows():
            if st["kind"] == "rainfall":
                value, unit = float(row["rain_mm"]) * factor, "mm/h"
            else:
                value, unit = float(row["river_stage_m"]) + (factor - 1.0) * 0.4, "m"
            records.append(
                {
                    "station_id": st["station_id"],
                    "name": st["name"],
                    "lon": st["lon"],
                    "lat": st["lat"],
                    "kind": st["kind"],
                    "timestamp": ts,
                    "value": value,
                    "unit": unit,
                    "synthetic": True,
                }
            )
    station_long = pd.DataFrame.from_records(records)
    log.warning(
        "Generated SYNTHETIC RTDAS stand-in: %d hourly steps x %d stations. "
        "Daily rainfall totals are real (IMD); sub-daily timing and river stage are NOT.",
        len(hourly),
        len(stations),
    )
    return hourly, station_long

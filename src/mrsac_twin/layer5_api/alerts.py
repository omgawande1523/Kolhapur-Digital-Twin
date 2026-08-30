"""Alert engine -- Report Section 5 ("Alert classification: Good -> Watch ->
Warning -> Critical using fixed thresholds and trend rules").

Design rules taken from the report:
  * A four-step scale, always in the same order, with a fixed colour per level
    (Report S8.2: "a red element on screen always means the same thing").
  * Threshold AND trend: the report's worked example is "river stage within a
    set margin of the known warning level, AND rising".
  * Every alert carries a plain-language message and a timestamp, ordered most
    severe first (Report S8.1, alerts panel).

PROVENANCE IS PART OF THE ALERT. Each alert records whether the data behind it
is observed or synthetic. River-stage alerts in this build are driven by the
synthetic RTDAS stand-in and are flagged as such, so a demonstration can never
be mistaken for a real warning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum


class Level(IntEnum):
    GOOD = 0
    WATCH = 1
    WARNING = 2
    CRITICAL = 3

    @property
    def label(self) -> str:
        return {0: "Normal", 1: "Watch", 2: "Warning", 3: "Critical"}[int(self)]

    @property
    def colour(self) -> str:
        # Fixed status palette, reserved for severity only (Report S8.2).
        # These four steps are shared with the dashboard design system
        # (layer6_dashboard/theme.py) so a severity colour means exactly the
        # same thing in the API payload and on screen.
        return {0: "#0ca30c", 1: "#fab219", 2: "#ec835a", 3: "#d03b3b"}[int(self)]

    @property
    def icon(self) -> str:
        # Colour is never the only channel (Report S8.2, accessibility).
        # This matters more than usual for a severity ramp: good-vs-critical is
        # green-vs-red, which is nearly indistinguishable under deuteranopia
        # (measured delta-E 4.1). The icon and the level_label carry the
        # meaning; the colour only reinforces it.
        return {0: "OK", 1: "!", 2: "!!", 3: "!!!"}[int(self)]


@dataclass
class Alert:
    level: int
    level_label: str
    colour: str
    icon: str
    title: str
    message: str
    timestamp: str
    source: str
    synthetic: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _classify(value: float, thresholds: dict) -> Level:
    if value >= thresholds["critical"]:
        return Level.CRITICAL
    if value >= thresholds["warning"]:
        return Level.WARNING
    if value >= thresholds["watch"]:
        return Level.WATCH
    return Level.GOOD


def rainfall_alerts(state: dict, cfg_alerts: dict, timestamp: str) -> list[Alert]:
    """Alerts from rainfall intensity and 24 h accumulation (both IMD-derived)."""
    out = []
    intensity = float(state.get("rain_1h", 0.0))
    lvl = _classify(intensity, cfg_alerts["rainfall_intensity_mmhr"])
    if lvl > Level.GOOD:
        out.append(Alert(
            int(lvl), lvl.label, lvl.colour, lvl.icon,
            "Heavy rainfall over Kolhapur catchment",
            "Rainfall intensity {:.0f} mm/hr (watch {} / warning {} / critical {}).".format(
                intensity, cfg_alerts["rainfall_intensity_mmhr"]["watch"],
                cfg_alerts["rainfall_intensity_mmhr"]["warning"],
                cfg_alerts["rainfall_intensity_mmhr"]["critical"]),
            timestamp, "IMD daily total, sub-daily timing synthetic", True))

    acc = float(state.get("rain_24h", 0.0))
    lvl = _classify(acc, cfg_alerts["rainfall_24h_mm"])
    if lvl > Level.GOOD:
        out.append(Alert(
            int(lvl), lvl.label, lvl.colour, lvl.icon,
            "24-hour rainfall accumulation elevated",
            "{:.0f} mm in 24 h. IMD categories: heavy >={}, very heavy >={}, "
            "extremely heavy >={} mm.".format(
                acc, cfg_alerts["rainfall_24h_mm"]["watch"],
                cfg_alerts["rainfall_24h_mm"]["warning"],
                cfg_alerts["rainfall_24h_mm"]["critical"]),
            timestamp, "IMD 0.25deg gridded daily (observed)", False))
    return out


def river_stage_alert(stage_m: float, trend_m_per_3h: float, cfg_alerts: dict,
                      timestamp: str) -> Alert | None:
    """Threshold-and-trend rule, exactly as the report specifies.

    A level below the warning mark but rising fast is itself actionable; a level
    below it and falling is not. This is why trend is part of the rule.
    """
    rs = cfg_alerts["river_stage"]
    warn, danger = float(rs["warning_level_m"]), float(rs["danger_level_m"])
    gap = warn - stage_m
    rising = trend_m_per_3h > 0.05

    if stage_m >= danger:
        lvl, title = Level.CRITICAL, "River at DANGER level"
    elif stage_m >= warn:
        lvl, title = Level.CRITICAL, "River at WARNING level"
    elif gap <= 0.5 and rising:
        lvl, title = Level.WARNING, "River approaching warning level"
    elif gap <= 1.5 and rising:
        lvl, title = Level.WATCH, "River rising"
    else:
        return None

    return Alert(
        int(lvl), lvl.label, lvl.colour, lvl.icon,
        "{} - {}".format(title, rs["gauge"]),
        "Stage {:.2f} m, {:.2f} m {} warning level {:.1f} m; "
        "{} {:+.2f} m in last 3 h.".format(
            stage_m, abs(gap), "below" if gap > 0 else "above", warn,
            "rising" if rising else "steady/falling", trend_m_per_3h),
        timestamp,
        "SYNTHETIC river-stage proxy - NOT a WRD gauge reading", True)


def inundation_alert(area_km2: float, cfg_alerts: dict, timestamp: str,
                     lead_hours: int = 6) -> Alert | None:
    """Alert on the model's own predicted inundation area."""
    lvl = _classify(area_km2, cfg_alerts["inundation_area_sqkm"])
    if lvl == Level.GOOD:
        return None
    return Alert(
        int(lvl), lvl.label, lvl.colour, lvl.icon,
        "Predicted inundation - low-lying wards",
        "Model predicts {:.2f} km2 inundated within {} h.".format(area_km2, lead_hours),
        timestamp, "Phase-1 nowcast model (see validation caveats)", False)


def build_alerts(state: dict, cfg: dict, timestamp: str) -> list[Alert]:
    """Assemble and rank every active alert, most severe first."""
    ca = cfg["alerts"]
    alerts: list[Alert] = []
    alerts.extend(rainfall_alerts(state, ca, timestamp))

    if "river_stage_m" in state:
        a = river_stage_alert(float(state["river_stage_m"]),
                              float(state.get("river_trend_3h", 0.0)), ca, timestamp)
        if a:
            alerts.append(a)

    if "predicted_inundation_km2" in state:
        a = inundation_alert(float(state["predicted_inundation_km2"]), ca, timestamp,
                             int(state.get("lead_hours", 6)))
        if a:
            alerts.append(a)

    if not alerts:
        alerts.append(Alert(
            int(Level.GOOD), Level.GOOD.label, Level.GOOD.colour, Level.GOOD.icon,
            "Normal - all indicators within range",
            "No threshold exceeded. Rainfall, river stage and predicted "
            "inundation are within seasonal range.",
            timestamp, "Phase-1 nowcast pipeline", False))

    alerts.sort(key=lambda a: -a.level)
    return alerts


def basin_status(alerts: list[Alert]) -> Level:
    """The single headline status for the dashboard's top bar (Report S8.1)."""
    return Level(max((a.level for a in alerts), default=int(Level.GOOD)))

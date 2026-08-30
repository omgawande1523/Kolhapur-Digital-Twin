"""Web-GIS decision-support dashboard -- Report Section 8 / Figure 3.

Implements the mockup's layout and, more importantly, its design rules:

  * Top status bar carrying the single headline basin status (S8.1).
  * Left navigation plus map-layer toggles (S8.1).
  * Four-KPI row: rainfall intensity, river stage, predicted peak inundation,
    model confidence -- "so users are told, not left to guess, how much to
    trust the number" (S8.1).
  * Map panel as the largest element, flood extent shaded by depth (S8.1).
  * Nowcast horizon slider to scrub through the next six hours (S8.1).
  * Alerts panel: plain language, timestamped, most severe first (S8.1).
  * Time-series chart with an explicit "now" marker dividing observed from
    forecast (S8.1).
  * Fixed four-step status palette used ONLY for severity, and every alert
    pairs colour with an icon and a text label, so colour is never the sole
    carrier of meaning (S8.2, accessibility).

Visual language lives in ``theme.py``: flat, minimalist, no gradients anywhere,
hairline rules instead of shadows, two validated data colours, one fixed
severity scale.

ONE DELIBERATE DEPARTURE FROM FIGURE 3. The mockup overlays rainfall and river
stage on a single chart with two y-axes. That is drawn here as **stacked small
multiples sharing one x-axis** instead. Two measures on two arbitrary scales
invite false readings of where the lines cross. Report S8.1's actual
requirement -- the two series "together on one view, with a clear 'now' marker
separating observed history from forecast" -- is met by shared-axis panels with
a single "now" rule through both, without the dual-axis distortion.

EVERY NUMBER ON THIS PAGE COMES FROM PIPELINE OUTPUT.
There are no hard-coded KPIs. If a stage has not been run the dashboard says
so and tells you which command to run, rather than displaying a plausible
invented value. Synthetic quantities are labelled inline, at the point of use.

Run:
    streamlit run src/mrsac_twin/layer6_dashboard/streamlit_app.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid, read_raster  # noqa: E402
from mrsac_twin.layer6_dashboard import theme  # noqa: E402

st.set_page_config(page_title="Kolhapur Flood Nowcasting — MRSAC Phase 1",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(theme.stylesheet(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data access -- prefer the Layer-5 API, fall back to reading files directly
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def load_product(event: str, api_url: str | None) -> tuple[dict | None, str, str | None]:
    """Fetch the nowcast product, preferring the Layer-5 API.

    Returns ``(product, source_label, api_problem)``.

    The dashboard is designed to work with the API *or* straight off disk, so an
    unreachable API is a degraded mode rather than a failure. But it must not be
    a SILENT degraded mode: an earlier version swallowed the exception, so a
    user who had typed an API URL saw local file output with no hint that their
    API was down. ``api_problem`` carries a short human-readable reason so the
    page can say so plainly.
    """
    api_problem: str | None = None
    if api_url:
        try:
            import requests

            r = requests.get(
                "{}/nowcast/{}".format(api_url.rstrip("/"), event), timeout=10)
            if r.ok:
                return r.json(), "Layer-5 API", None
            if r.status_code == 404:
                api_problem = ("API reachable, but it has no nowcast for '{}' "
                               "(HTTP 404). Run scripts/05_nowcast.py.".format(event))
            else:
                api_problem = "API returned HTTP {}.".format(r.status_code)
        except Exception as exc:  # noqa: BLE001 - any transport failure degrades the same way
            api_problem = "Could not reach the API at {} ({}).".format(
                api_url, type(exc).__name__)

    cfg = load_config()
    p = cfg.dir("processed", "nowcast", event) / "nowcast.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")), "Local pipeline output", api_problem
    return None, "none", api_problem


@st.cache_data(ttl=60)
def load_depth(event: str, lead_h: int) -> np.ndarray | None:
    cfg = load_config()
    grid = build_grid(cfg)
    p = cfg.dir("processed", "nowcast", event) / "depth_lead_{:02d}h.tif".format(lead_h)
    if not p.exists():
        return None
    return read_raster(p, grid)


@st.cache_data(ttl=60)
def load_layer(event: str, name: str) -> np.ndarray | None:
    cfg = load_config()
    grid = build_grid(cfg)
    for d in (cfg.dir("processed", "features", event),
              cfg.dir("processed", "features", "static")):
        p = d / "{}.tif".format(name)
        if p.exists():
            return read_raster(p, grid)
    return None


@st.cache_data(ttl=60)
def load_stations(event: str, at: str) -> pd.DataFrame | None:
    cfg = load_config()
    p = cfg.path("interim", "stations_{}.csv".format(event))
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["timestamp"])
    ts = pd.Timestamp(at)
    idx = (df["timestamp"] - ts).abs().groupby(df["station_id"]).idxmin()
    return df.loc[idx]


@st.cache_data(ttl=60)
def load_advisory(event: str, name: str) -> dict | None:
    """Load a Phase-1b advisory product, or None if stage 8 has not run."""
    cfg = load_config()
    p = cfg.dir("processed", "advisories", event) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(ttl=60)
def load_landslide_raster(event: str) -> np.ndarray | None:
    cfg = load_config()
    grid = build_grid(cfg)
    p = cfg.dir("processed", "advisories", event) / "landslide_susceptibility.tif"
    return read_raster(p, grid) if p.exists() else None


@st.cache_data(ttl=60)
def load_validation() -> dict | None:
    cfg = load_config()
    p = cfg.path("processed", "validation_report.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def raster_to_png_overlay(depth: np.ndarray, classes: list[float],
                          ramp: list[str] | None = None,
                          alphas: tuple[int, int, int] = (205, 225, 240)) -> str:
    """Encode a depth raster as a transparent PNG data URI for the map.

    Three ordinal depth classes matching the legend: <0.3 m, 0.3-1.5 m, >1.5 m,
    drawn from a single-hue light-to-dark ramp. Dry cells are fully transparent
    so the basemap shows through.
    """
    from PIL import Image

    ramp = ramp or theme.DEPTH_RAMP
    lo, hi = classes[0], classes[1]
    rgba = np.zeros((*depth.shape, 4), dtype=np.uint8)
    d = np.nan_to_num(depth, nan=0.0)
    for band, (hexv, alpha) in zip(
        (d > 0.001, d >= lo, d >= hi), zip(ramp, alphas)
    ):
        r, g, b = (int(hexv[i:i + 2], 16) for i in (1, 3, 5))
        rgba[band] = [r, g, b, alpha]
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def mask_to_png_overlay(mask: np.ndarray, hexv: str, alpha: int = 190) -> str:
    from PIL import Image

    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    r, g, b = (int(hexv[i:i + 2], 16) for i in (1, 3, 5))
    rgba[mask > 0.5] = [r, g, b, alpha]
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _scores_frame(scores: dict) -> pd.DataFrame:
    """Render a metrics dict as a readable table, headline metrics first."""
    rows = []
    for name, s in scores.items():
        rows.append({
            "Model": name,
            "CSI / IoU": None if s.get("csi") is None else round(s["csi"], 4),
            "POD": None if s.get("pod") is None else round(s["pod"], 4),
            "FAR": None if s.get("far") is None else round(s["far"], 4),
            "F1": None if s.get("f1") is None else round(s["f1"], 4),
            "MCC": None if s.get("mcc") is None else round(s["mcc"], 4),
            "Predicted km²": round((s.get("tp", 0) + s.get("fp", 0)) * 900 / 1e6, 3),
            "TP": s.get("tp"), "FP": s.get("fp"), "FN": s.get("fn"),
        })
    return pd.DataFrame(rows)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
cfg = load_config()
grid = build_grid(cfg)

# ---- Sidebar: navigation + layer toggles (Report S8.1) -------------------
with st.sidebar:
    html('<div class="eyebrow">MRSAC · Digital Twin</div>'
         '<div style="font-size:15px;font-weight:600;color:{ink};'
         'margin:2px 0 1px">Kolhapur Flood Nowcasting</div>'
         '<div style="font-size:11px;color:{ink3}">Phase 1 · '
         'Pluvial proof-of-concept</div>'.format(ink=theme.INK, ink3=theme.INK_3))
    st.markdown("---")

    page = st.radio(
        "View",
        ["Overview", "Reservoir advisory", "Rainfall & sensors", "Validation",
         "Data provenance"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    html('<div class="eyebrow" style="margin-bottom:6px">Event</div>')
    event = st.selectbox("Event", cfg.event_names, index=len(cfg.event_names) - 1,
                         label_visibility="collapsed")

    html('<div class="eyebrow" style="margin:14px 0 6px">Map layers</div>')
    show_flood = st.toggle("Predicted flood extent", value=True)
    show_truth = st.toggle("Observed SAR flood", value=False)
    show_perm = st.toggle("Permanent water", value=False)
    show_stations = st.toggle("Stations (synthetic)", value=True)
    show_landslide = st.toggle("Landslide susceptibility (proxy)", value=False)

    st.markdown("---")
    html('<div class="eyebrow" style="margin-bottom:6px">Data source</div>')
    api_url = st.text_input("API base URL", value="", placeholder="http://127.0.0.1:8000",
                            label_visibility="collapsed")

product, source, api_problem = load_product(event, api_url or None)

# An unreachable API is a degraded mode, not a crash -- but say so out loud.
if api_problem:
    html(theme.callout(
        "<b>Layer-5 API unavailable — showing local pipeline output instead.</b><br>"
        "{}<br><br>Start it with <code>python scripts/run_api.py</code>, or clear "
        "the API field in the sidebar to use local files deliberately. Every "
        "number on this page is identical either way; only the delivery path "
        "differs.".format(api_problem)))

if product is None:
    html(theme.callout(
        "<b>No nowcast product for “{}”.</b><br><br>This dashboard displays only "
        "real pipeline output, so there is nothing to show until the pipeline has "
        "run. Generate it with:<br>"
        "<code>python scripts/01_ingest.py</code><br>"
        "<code>python scripts/03_features.py</code><br>"
        "<code>python scripts/05_nowcast.py --event {}</code>".format(event, event),
        kind="critical"))
    st.stop()

# ---- Top status bar (Report S8.1) ---------------------------------------
status = product["basin_status"]
html(
    '<div class="statusbar">'
    '<div style="display:flex;align-items:center;gap:16px">'
    '<div><div class="eyebrow">Kolhapur · Panchganga catchment</div>'
    '<div style="font-size:17px;font-weight:600;color:{ink};letter-spacing:-.01em">'
    'Pluvial Flood Nowcast</div></div>{chip}</div>{meta}</div>'.format(
        ink=theme.INK,
        chip=theme.status_chip(status["level"], status["label"]),
        meta=theme.meta_block([
            ("Nowcast time", product["timestamp"]),
            ("Event", event.replace("kolhapur_", "Kolhapur ")),
            ("Source", source),
        ]),
    )
)

html(theme.callout(
    "<b>Prototype for internal MRSAC evaluation — not for public emergency use.</b> "
    "Back-tested skill is low; see the Validation page.", kind="critical"))

# =========================================================================
if page == "Overview":
    k = product["kpis"]
    cols = st.columns(4, gap="small")
    specs = [
        ("Rainfall intensity · 1h", k["rainfall_intensity_mmhr"], "mm/hr", True),
        ("River stage · Rajaram Bandhara", k["river_stage_m"], "m", True),
        ("Predicted peak inundation", k["predicted_peak_inundation_km2"], "km²", False),
        ("Model confidence · measured CSI", k["model_confidence"], "", False),
    ]
    for col, (label, kd, unit, syn) in zip(cols, specs):
        with col:
            html(theme.kpi(label, kd["value"], unit, kd["sub"],
                           kd["provenance"], synthetic=syn))

    conf = k["model_confidence"]
    if conf["value"] is not None and conf["value"] < 0.1:
        html(theme.callout(
            "<b>Measured back-test skill is very low (CSI {:.4f}).</b> This is the "
            "real, honestly-reported result, not a placeholder. The predicted extent "
            "below should be read as an illustration of the pipeline, not as a "
            "usable flood forecast. The Validation page explains why."
            .format(conf["value"]), kind="critical"))
    else:
        st.write("")

    left, right = st.columns([1.55, 1], gap="medium")

    # ---- Map panel (largest element, Report S8.1) -----------------------
    with left, st.container(border=True):
        html(theme.section("Nowcast map", "Kolhapur city · 30 m grid"))

        leads = product["lead_times_h"]
        lead = st.select_slider(
            "Nowcast horizon", options=leads, value=leads[0],
            format_func=lambda h: "Now" if h == 0 else "+{}h".format(h))

        import folium
        from streamlit_folium import st_folium

        w, s, e, n = product["grid"]["bounds_wgs84"]
        m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=13,
                       tiles="CartoDB positron", control_scale=True)

        if show_perm:
            perm = load_layer(event, "permanent_water")
            if perm is not None:
                folium.raster_layers.ImageOverlay(
                    image=mask_to_png_overlay(perm, theme.DEPTH_RAMP[2], 150),
                    bounds=[[s, w], [n, e]], opacity=0.9,
                    name="Permanent water").add_to(m)

        if show_truth:
            truth = load_layer(event, "flood_truth")
            if truth is not None:
                folium.raster_layers.ImageOverlay(
                    image=mask_to_png_overlay(truth, theme.STATUS[3]["hex"], 200),
                    bounds=[[s, w], [n, e]], opacity=0.9,
                    name="Observed SAR flood").add_to(m)
            else:
                html('<div class="kpi-foot" style="border:0;padding-top:0">'
                     'No SAR ground truth exists for this event.</div>')

        if show_flood:
            depth = load_depth(event, lead)
            if depth is not None:
                folium.raster_layers.ImageOverlay(
                    image=raster_to_png_overlay(depth, product["depth_classes_m"]),
                    bounds=[[s, w], [n, e]], opacity=0.9,
                    name="Predicted inundation").add_to(m)

        if show_landslide:
            lsr = load_landslide_raster(event)
            if lsr is not None:
                # Susceptibility is an ordinal HAZARD severity, so it borrows
                # the fixed status scale rather than the water ramp -- a blue
                # overlay here would read as "water", which it is not.
                from PIL import Image

                rgba = np.zeros((*lsr.shape, 4), dtype=np.uint8)
                for cls, hexv, alpha in ((1, theme.STATUS[1]["hex"], 170),
                                         (2, theme.STATUS[2]["hex"], 200),
                                         (3, theme.STATUS[3]["hex"], 230)):
                    r, g, bb = (int(hexv[i:i + 2], 16) for i in (1, 3, 5))
                    rgba[lsr == cls] = [r, g, bb, alpha]
                buf = io.BytesIO()
                Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
                folium.raster_layers.ImageOverlay(
                    image="data:image/png;base64,"
                          + base64.b64encode(buf.getvalue()).decode(),
                    bounds=[[s, w], [n, e]], opacity=0.9,
                    name="Landslide susceptibility (proxy)").add_to(m)
            else:
                html('<div class="kpi-foot" style="border:0;padding-top:0">'
                     'No landslide layer yet &mdash; run '
                     '<code>python scripts/08_advisories.py</code>.</div>')

        if show_stations:
            stns = load_stations(event, product["timestamp"])
            if stns is not None:
                warn = cfg["alerts"]["river_stage"]["warning_level_m"]
                for r in stns.itertuples():
                    critical = (r.kind == "river_stage" and r.value >= warn - 1.0)
                    col = theme.STATUS[3]["hex"] if critical else theme.STATUS[0]["hex"]
                    folium.CircleMarker(
                        [r.lat, r.lon], radius=5, weight=2,
                        color=col, fill=True, fill_color=col, fill_opacity=1.0,
                        popup=folium.Popup(
                            "<div style='font-family:{f};font-size:12px'>"
                            "<b>{name}</b><br>{kind} = {val:.2f} {unit}<br>"
                            "<span style='color:#8b949e'>Synthetic — not RTDAS</span>"
                            "</div>".format(f=theme.FONT_STACK, name=r.name,
                                            kind=r.kind, val=r.value, unit=r.unit),
                            max_width=260),
                    ).add_to(m)

        folium.LayerControl(collapsed=True).add_to(m)
        st_folium(m, height=430, use_container_width=True, returned_objects=[])

        # Data-driven legend. A swatch for a depth class that contains no
        # cells at this lead time would imply water that is not there, so each
        # class reports its actual area and empty classes say so explicitly.
        lo, hi = product["depth_classes_m"]
        depth_now = load_depth(event, lead)
        cell_km2 = grid.cell_area_m2 / 1e6
        if depth_now is not None:
            d = np.nan_to_num(depth_now, nan=0.0)
            bands = [
                (theme.DEPTH_RAMP[0], "&lt; {} m".format(lo),
                 int(((d > 0.001) & (d < lo)).sum())),
                (theme.DEPTH_RAMP[1], "{}–{} m".format(lo, hi),
                 int(((d >= lo) & (d < hi)).sum())),
                (theme.DEPTH_RAMP[2], "&gt; {} m".format(hi), int((d >= hi).sum())),
            ]
            items = [
                (hexv, "{} &middot; {}".format(
                    lab, "none" if n == 0 else "{:.2f} km²".format(n * cell_km2)))
                for hexv, lab, n in bands
            ]
        else:
            items = []
        items += [
            (theme.STATUS[0]["hex"], "Station normal"),
            (theme.STATUS[3]["hex"], "Station near/above warning"),
        ]
        if show_landslide:
            lsum = load_advisory(event, "landslide_summary.json")
            if lsum:
                per = lsum["summary"]["per_class"]
                for cls, label in ((1, "Low"), (2, "Moderate"), (3, "High")):
                    n = per.get(label, {}).get("cells", 0)
                    items.append((
                        theme.STATUS[cls]["hex"],
                        "Landslide {} &middot; {}".format(
                            label,
                            "none" if n == 0 else "{:.4f} km²".format(
                                per[label]["area_km2"])),
                    ))
        html(theme.legend(items))
        if show_landslide:
            html(theme.callout(
                "<b>Landslide layer is an unvalidated proxy.</b> A heuristic "
                "overlay of slope, land cover and rainfall — not a slope-stability "
                "model, and not scored against any landslide inventory. This AOI "
                "has a maximum slope of 17.7° and no cells above 20°, so "
                "near-zero susceptibility is the correct result for Kolhapur city; "
                "the district's real landslide terrain is in the Western Ghats, "
                "outside this grid.", kind="critical"))

    # ---- Alerts panel (Report S8.1) -------------------------------------
    with right, st.container(border=True):
        html(theme.section("Active alerts", "{} active · most severe first".format(
            len(product["alerts"]))))
        for a in product["alerts"]:
            html(theme.alert_card(a))

    # ---- Time-series: stacked small multiples, one shared x-axis --------
    # Rainfall (mm/h) and river stage (m) are different measures on different
    # scales. Drawing them on two y-axes would let the reader "see" crossings
    # that are pure artefacts of two arbitrary scalings, so they get one panel
    # each, sharing a single x-axis and a single NOW rule.
    with st.container(border=True):
        html(theme.section(
            "Rainfall, river stage and predicted inundation",
            "48 h observed · {} h forecast".format(max(product["lead_times_h"]))))

        ser = product["series"]
        df = pd.DataFrame({
            "t": pd.to_datetime(ser["timestamps"]),
            "rain_mm": ser["rain_mm"],
            "river_stage_m": ser["river_stage_m"],
        })
        now_t = pd.Timestamp(product["timestamp"])
        fa = ser["forecast_area_km2"]
        area_df = pd.DataFrame({
            "t": [now_t + pd.Timedelta(hours=int(h)) for h in fa],
            "km2": list(fa.values()),
        }).sort_values("t")

        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09,
            row_heights=[0.34, 0.34, 0.32],
            subplot_titles=("Rainfall  (mm/h)", "River stage  (m)",
                            "Predicted inundation  (km²)"),
        )
        fig.add_trace(go.Bar(
            x=df["t"], y=df["rain_mm"], name="Rainfall",
            marker_color=theme.SERIES_RAIN, marker_line_width=0,
            hovertemplate="%{x|%d %b %H:%M}<br>%{y:.2f} mm/h<extra></extra>"),
            row=1, col=1)

        obs = df[df["t"] <= now_t]
        fut = df[df["t"] >= now_t]
        fig.add_trace(go.Scatter(
            x=obs["t"], y=obs["river_stage_m"], name="Observed", mode="lines",
            line=dict(color=theme.SERIES_WATER, width=2),
            hovertemplate="%{x|%d %b %H:%M}<br>%{y:.2f} m<extra></extra>"),
            row=2, col=1)
        fig.add_trace(go.Scatter(
            x=fut["t"], y=fut["river_stage_m"], name="Forecast", mode="lines",
            line=dict(color=theme.SERIES_WATER, width=2, dash="2px,3px"),
            hovertemplate="%{x|%d %b %H:%M}<br>%{y:.2f} m<extra></extra>"),
            row=2, col=1)
        fig.add_hline(
            y=cfg["alerts"]["river_stage"]["warning_level_m"],
            line_dash="2px,3px", line_width=1, line_color=theme.STATUS[3]["hex"],
            row=2, col=1, annotation_text="warning level",
            annotation_font=dict(size=9.5, color=theme.INK_3),
            annotation_position="top right")

        fig.add_trace(go.Scatter(
            x=area_df["t"], y=area_df["km2"], name="Inundation",
            mode="lines+markers",
            line=dict(color=theme.SERIES_WATER, width=2, dash="2px,3px"),
            marker=dict(size=6, color=theme.SERIES_WATER),
            hovertemplate="%{x|%d %b %H:%M}<br>%{y:.3f} km²<extra></extra>"),
            row=3, col=1)

        # One "now" rule through all three panels (Report S8.1).
        for r in (1, 2, 3):
            fig.add_vline(x=now_t.to_pydatetime(), line_width=1,
                          line_dash="3px,3px", line_color=theme.INK_2,
                          row=r, col=1)
        fig.add_annotation(x=now_t, yref="paper", y=1.05, text="NOW",
                           showarrow=False,
                           font=dict(size=9.5, color=theme.INK_2,
                                     family=theme.FONT_STACK))

        theme.apply_chart_style(fig, height=480, showlegend=False)
        fig.update_xaxes(showline=False, showticklabels=False, ticks="", row=1, col=1)
        fig.update_xaxes(showline=False, showticklabels=False, ticks="", row=2, col=1)
        for ann in fig.layout.annotations:
            if ann.text.startswith(("Rainfall", "River", "Predicted")):
                ann.font = dict(size=10.5, color=theme.INK_3,
                                family=theme.FONT_STACK)
                ann.x, ann.xanchor = 0, "left"
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        html('<div class="kpi-foot" style="border:0;padding-top:0;margin-top:0">'
             'Shown as separate shared-axis panels rather than one dual-axis '
             'chart, so the two scales cannot be misread against each other. '
             'The vertical rule marks the nowcast instant. '
             '<span class="tag-syn">Synthetic</span>'
             'River stage is a modelled proxy, not a gauge reading.</div>')

# =========================================================================
elif page == "Reservoir advisory":
    adv = load_advisory(event, "reservoir_advisory.json")
    if adv is None:
        html(theme.callout(
            "<b>No reservoir advisory for “{}”.</b> Generate it with "
            "<code>python scripts/08_advisories.py --event {}</code>."
            .format(event, event), kind="critical"))
        st.stop()

    # The illustrative notice is deliberately given the same weight as the
    # low-skill notice on the Overview page: this module is further from
    # operational reality than the flood nowcast, not closer.
    html(theme.callout(
        "<b>Illustrative decision support — real-time reservoir telemetry is not "
        "available.</b> Storage, inflow and gate-outflow records for this dam are "
        "held by MKVDC / Water Resources Dept and were not obtainable for this "
        "build. Every figure below is either derived from observed rainfall or is "
        "a clearly-named stand-in. <b>Do not use any number here to operate a "
        "gate.</b>", kind="critical"))

    for d in adv["dams"].values():
        with st.container(border=True):
            html(theme.section(
                d["dam"],
                "advisory only · not validated · {}".format(adv["timestamp"])))

            loc = d["dam_location"]
            if not loc["inside_modelled_aoi"]:
                html(theme.callout(
                    "<b>This dam is outside the modelled domain.</b> It sits about "
                    "{} km from the {} km² AOI this project simulates, so its "
                    "catchment is not in the grid. Inflow is estimated by applying "
                    "the <b>real observed IMD rainfall</b> to a <b>configured</b> "
                    "catchment area using the same SCS-CN method as the flood "
                    "model — it is not routed from this project's DEM."
                    .format(loc["distance_to_aoi_km"],
                            round(grid.width * grid.height * grid.cell_area_m2 / 1e6))))

            # -- headline recommendation --------------------------------
            action = d["recommended_action"]
            level = {"hold": 0, "gradual release": 1, "high release": 2}.get(action, 0)
            html(
                '<div style="display:flex;align-items:center;gap:10px;margin:2px 0 14px">'
                '<span class="status-dot" style="background:{col}"></span>'
                '<span style="font-size:20px;font-weight:600;color:{ink};'
                'letter-spacing:-.01em">{act}</span>'
                '<span class="eyebrow">recommended action</span></div>'.format(
                    col=theme.STATUS[level]["hex"], ink=theme.INK,
                    act=action.title()))

            cols = st.columns(4, gap="small")
            with cols[0]:
                html(theme.kpi("Current storage", d["current_storage_pct"], "%",
                               "{:.1f} of {:.1f} Mm³ live".format(
                                   d["current_storage_mcm"], d["live_storage_mcm"]),
                               "No telemetry — seasonal rule-curve target",
                               synthetic=True))
            with cols[1]:
                html(theme.kpi("Forecast inflow", d["forecast_inflow_m3s"], "m³/s",
                               "{:.2f} Mm³ over {} h".format(
                                   d["forecast_inflow_volume_mcm"],
                                   cfg["advisory"]["inflow_horizon_h"]),
                               "From observed IMD rainfall via SCS-CN"))
            with cols[2]:
                html(theme.kpi("Recommended release", d["recommended_release_m3s"],
                               "m³/s",
                               "cap {:.0f} m³/s downstream safe conveyance".format(
                                   d["downstream_capacity_m3s"]),
                               "Rule-based recommendation — illustrative"))
            with cols[3]:
                html(theme.kpi("Projected storage", d["projected_storage_pct"], "%",
                               "{:.1f} Mm³ after {} h".format(
                                   d["projected_storage_mcm"],
                                   cfg["advisory"]["inflow_horizon_h"]),
                               "Mass balance: storage + inflow − release"))

            html('<div class="eyebrow" style="margin:16px 0 6px">'
                 'Why this recommendation</div>')
            html(theme.callout(
                "<b>Bound by:</b> {}<br><br>{}<br><br><b>Gates:</b> {}".format(
                    d["binding_constraint"], d["reason"],
                    d["gates_recommendation"])))

            # -- constraint ladder --------------------------------------
            html('<div class="eyebrow" style="margin:16px 0 6px">'
                 'Constraint ladder</div>')
            ladder = pd.DataFrame([
                {"Constraint": "Downstream safe conveyance (config estimate)",
                 "Value m³/s": d["downstream_capacity_m3s"]},
                {"Constraint": "Dam maximum outflow (config estimate)",
                 "Value m³/s": d["max_outflow_m3s"]},
                {"Constraint": "Recommended release", "Value m³/s":
                 d["recommended_release_m3s"]},
                {"Constraint": "Forecast inflow", "Value m³/s":
                 d["forecast_inflow_m3s"]},
            ])
            st.dataframe(ladder, width="stretch", hide_index=True)

            html(theme.callout(
                "<b>No downstream hydraulic simulation exists.</b> This project "
                "models pluvial flooding only and has no river routing, so the "
                "requirement that a release must not worsen downstream flooding "
                "is enforced as a <i>constraint</i>, not a simulation: a hard cap "
                "at the configured safe-conveyance figure, plus a refusal to "
                "increase release while the basin nowcast is at Warning or above. "
                "Downstream alert level at this instant: <b>{}</b>."
                .format(d["downstream_alert_level"])))

            # -- honesty block ------------------------------------------
            html('<div class="eyebrow" style="margin:16px 0 6px">'
                 'What is real, and what is a stand-in</div>')
            prov = pd.DataFrame(
                [{"Input": x, "Status": "Observed / real"} for x in d["real_inputs"]]
                + [{"Input": x, "Status": "Stand-in"} for x in d["synthetic_inputs"]]
            )
            st.dataframe(prov, width="stretch", hide_index=True)

            html('<div class="kpi-foot" style="border:0">{}</div>'.format(
                d["validation_note"]))

# =========================================================================
elif page == "Rainfall & sensors":
    with st.container(border=True):
        html(theme.section("Observed rainfall", "IMD 0.25 deg gridded daily"))
        html(theme.callout(
            "Daily rainfall totals are <b>real observed data</b> (IMD Pune gridded "
            "product). The hourly distribution and every station reading are "
            "<b>synthetic stand-ins</b> for MRSAC's RTDAS network, which was not "
            "available for this build."))

        daily = pd.read_csv(cfg.path("interim", "rain_daily_{}.csv".format(event)),
                            index_col=0, parse_dates=True)
        import plotly.graph_objects as go

        figr = go.Figure(go.Bar(
            x=daily.index, y=daily["rain_mm"], marker_color=theme.SERIES_RAIN,
            marker_line_width=0,
            hovertemplate="%{x|%d %b %Y}<br>%{y:.1f} mm<extra></extra>"))
        theme.apply_chart_style(figr, height=250)
        figr.update_yaxes(title_text="mm / day")
        st.plotly_chart(figr, width="stretch", config={"displayModeBar": False})

        c1, c2, c3 = st.columns(3, gap="small")
        with c1:
            html(theme.kpi("Peak daily rainfall",
                           "{:.1f}".format(daily["rain_mm"].max()), "mm",
                           str(daily["rain_mm"].idxmax().date()),
                           "IMD gridded daily, observed"))
        with c2:
            html(theme.kpi("Total over window",
                           "{:.0f}".format(daily["rain_mm"].sum()), "mm",
                           "{} days".format(len(daily)),
                           "IMD gridded daily, observed"))
        with c3:
            html(theme.kpi("IMD cells over AOI", int(daily["n_cells"].iloc[0]), "",
                           "0.25 deg is about 27 km per cell",
                           "The whole AOI falls inside one cell"))

    stns = load_stations(event, product["timestamp"])
    if stns is not None:
        with st.container(border=True):
            html(theme.section("Station readings at nowcast time",
                               "Synthetic RTDAS stand-in"))
            st.dataframe(
                stns[["station_id", "name", "kind", "value", "unit", "timestamp"]]
                .rename(columns={"station_id": "Station", "name": "Name",
                                 "kind": "Type", "value": "Value",
                                 "unit": "Unit", "timestamp": "Time"}),
                width="stretch", hide_index=True)

# =========================================================================
elif page == "Validation":
    vr = load_validation()
    if vr is None:
        html(theme.callout(
            "<b>No validation report yet.</b> Run "
            "<code>python scripts/06_validate.py</code>.", kind="critical"))
        st.stop()

    for ev_name, ev in vr["events"].items():
        pretty = ev_name.replace("kolhapur_", "Kolhapur ")
        with st.container(border=True):
            if not ev.get("scored"):
                html(theme.section(pretty, "Not scored"))
                html(theme.callout(
                    "<b>This event cannot be scored.</b> {}".format(ev.get("reason")),
                    kind="critical"))
                sim = ev.get("illustrative_simulation")
                if sim:
                    html('<div class="kpi-foot" style="border:0">Illustrative '
                         'forward simulation only, there is no ground truth to '
                         'compare against.</div>')
                    st.json(sim, expanded=False)
                continue

            html(theme.section(pretty, "Scored at {}".format(
                ev.get("validation_timestamp", ""))))

            diag = ev.get("scope_diagnosis", {})
            if diag:
                html(theme.callout(
                    "<b>Scope diagnosis.</b> {}% of the observed water lies within "
                    "the river corridor, and {}% of it is on built-up land."
                    "<br><br>{}".format(
                        diag.get("in_fluvial_corridor_pct"),
                        diag.get("pct_on_built_up"),
                        diag.get("interpretation", "")), kind="critical"))

            html('<div class="eyebrow" style="margin:12px 0 6px">'
                 'A &middot; Full AOI, all observed water (fluvial + pluvial)</div>')
            st.dataframe(_scores_frame(ev["scores"]), width="stretch",
                         hide_index=True)

            if ev.get("scores_pluvial_domain"):
                html('<div class="eyebrow" style="margin:18px 0 6px">'
                     'B &middot; Pluvial domain only, river corridor excluded</div>')
                st.dataframe(_scores_frame(ev["scores_pluvial_domain"]),
                             width="stretch", hide_index=True)

            if ev.get("ml"):
                html('<div class="eyebrow" style="margin:18px 0 6px">'
                     'ML correction layer</div>')
                html(theme.callout(ev["ml"].get("caveat", "")))
                st.json(ev["ml"], expanded=False)

    if "sensitivity" in vr:
        s = vr["sensitivity"]
        with st.container(border=True):
            html(theme.section("Rainfall sensitivity of the back-test",
                               "Is the low score a rainfall artefact?"))
            html(theme.callout("<b>Verdict.</b> {}".format(s["verdict"])))
            st.dataframe(pd.DataFrame(s["sweep"]), width="stretch",
                         hide_index=True)

# =========================================================================
else:
    with st.container(border=True):
        html(theme.section("Data provenance", "What is real, what is a stand-in"))
        prov = product["data_provenance"]
        rows = "".join(
            '<tr><td style="padding:9px 16px 9px 0;font-size:12px;color:{ink};'
            'font-weight:500;white-space:nowrap;border-bottom:1px solid {line};'
            'vertical-align:top">{k}</td>'
            '<td style="padding:9px 0;font-size:12px;color:{ink2};'
            'border-bottom:1px solid {line}">{v}</td></tr>'.format(
                ink=theme.INK, ink2=theme.INK_2, line=theme.LINE,
                k=k.replace("_", " ").title(), v=v)
            for k, v in prov.items()
        )
        html('<table style="width:100%;border-collapse:collapse">'
             '{}</table>'.format(rows))

    cfgp = cfg.path("processed", "features_summary.json")
    if cfgp.exists():
        with st.container(border=True):
            html(theme.section("Feature-stack summary", "Stage 3 output"))
            st.json(json.loads(cfgp.read_text(encoding="utf-8")), expanded=False)

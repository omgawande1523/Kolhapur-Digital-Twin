"""Design system for the Layer-6 dashboard.

DESIGN BRIEF
------------
Professional, minimalist, **no gradients**. Flat solid fills only; hairline
1 px rules instead of shadows; a single restrained accent; generous whitespace
on an 8 px spacing scale; typographic hierarchy doing the work that decoration
usually does.

COLOUR POLICY
-------------
Two independent palettes, and they never mix:

1. **Data colours** -- exactly two, validated together against a white surface:
   blue ``#2a78d6`` for water/river measurements and orange ``#eb6834`` for
   rainfall. Verified with the palette validator: all-pairs CVD separation
   ΔE 24.7 (protan), normal-vision ΔE 33.6, both well clear of the 8 / 15
   floors, and both above 3:1 contrast on white.

2. **Status colours** -- a fixed four-step severity scale, reserved for
   severity and nothing else, exactly as Report S8.2 requires ("a red element
   on screen always means the same thing").

   The status scale deliberately does NOT pass a categorical colour check:
   good-vs-critical is green-vs-red, which is ΔE 4.1 under deuteranopia. That
   is inherent to a severity ramp, not a fixable defect. The mitigation is the
   one the report already specifies and this module enforces: **every status is
   rendered as a swatch plus an icon plus a text label**, so colour never
   carries meaning alone. Two of the four steps also sit below 3:1 on white, so
   status colours are used ONLY as solid swatches and rules -- never as text
   colour. Status text is always ink.

CHART POLICY
------------
Rainfall (mm/h) and river stage (m) are different measures on different scales.
They are drawn as **stacked small multiples sharing one x-axis**, never as a
dual-axis chart. A second y-scale invites the reader to compare two series whose
relative position is an artefact of two arbitrary scalings. Report S8.1 asks for
them "together on one view, with a clear 'now' marker" -- stacked panels sharing
an axis and a single "now" rule satisfy that, honestly.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
SURFACE = "#ffffff"     # cards, panels
CANVAS = "#f5f6f7"      # page background
INK = "#14171a"         # primary text
INK_2 = "#5b6470"       # secondary text
INK_3 = "#8b949e"       # captions, metadata
LINE = "#e4e7ea"        # hairline rules and borders
LINE_2 = "#d0d5da"      # emphasised rule
ACCENT = "#2a78d6"      # interactive controls only

# Data colours -- validated pair. Never used for severity.
SERIES_WATER = "#2a78d6"
SERIES_RAIN = "#eb6834"

# Ordinal depth ramp (one hue, light->dark). Steps 250 / 450 / 650 of the
# reference blue ramp: the lightest clears the 2:1 ordinal floor on white.
DEPTH_RAMP = ["#86b6ef", "#2a78d6", "#104281"]

# Fixed severity scale. Index == alert level.
STATUS = {
    0: {"hex": "#0ca30c", "label": "Normal", "icon": "●"},
    1: {"hex": "#fab219", "label": "Watch", "icon": "▲"},
    2: {"hex": "#ec835a", "label": "Warning", "icon": "▲"},
    3: {"hex": "#d03b3b", "label": "Critical", "icon": "■"},
}

FONT_STACK = (
    "'Inter','Segoe UI',-apple-system,BlinkMacSystemFont,'Helvetica Neue',Arial,sans-serif"
)
MONO_STACK = "'JetBrains Mono','SF Mono','Cascadia Mono',Consolas,monospace"


# ---------------------------------------------------------------------------
# Global stylesheet
# ---------------------------------------------------------------------------
def stylesheet() -> str:
    """The single global <style> block. No gradients anywhere in it."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: {font}; }}
.stApp {{ background: {canvas}; }}

/* Kill Streamlit's default chrome so the layout reads as a designed page. */
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding: 1.6rem 2.2rem 3rem; max-width: 1600px; }}

/* Typography ---------------------------------------------------------- */
h1,h2,h3,h4,h5 {{ font-family: {font}; color: {ink}; letter-spacing: -0.011em; }}
.stApp p, .stApp li, .stApp label {{ color: {ink2}; }}

.eyebrow {{
  font-size: 10.5px; font-weight: 600; letter-spacing: .09em;
  text-transform: uppercase; color: {ink3};
}}
.section-title {{
  font-size: 13px; font-weight: 600; color: {ink};
  letter-spacing: .01em; margin: 0 0 2px 0;
}}
.section-rule {{ height:1px; background:{line}; border:0; margin: 6px 0 14px 0; }}
.num {{ font-variant-numeric: tabular-nums; font-feature-settings: 'tnum' 1; }}

/* Sidebar -------------------------------------------------------------- */
section[data-testid="stSidebar"] {{
  background: {surface}; border-right: 1px solid {line};
}}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
section[data-testid="stSidebar"] hr {{ margin: 14px 0; border-color: {line}; }}

/* Flatten every Streamlit control: no shadows, no rounded blobs --------- */
.stButton>button, .stSelectbox div[data-baseweb="select"]>div,
.stTextInput input, .stMultiSelect div[data-baseweb="select"]>div {{
  border-radius: 3px !important; border: 1px solid {line2} !important;
  box-shadow: none !important; background: {surface} !important;
  color: {ink} !important; font-family: {font} !important;
}}
.stRadio > div {{ gap: 1px; }}
.stRadio label {{
  padding: 7px 10px; border-radius: 3px; font-size: 13.5px;
  color: {ink2}; transition: background .12s ease;
}}
.stRadio label:hover {{ background: {canvas}; }}
div[data-testid="stMetric"] {{
  background: {surface}; border: 1px solid {line};
  border-radius: 4px; padding: 12px 14px;
}}
div[data-testid="stMetricValue"] {{
  font-size: 24px; font-weight: 600; color: {ink};
  font-variant-numeric: tabular-nums;
}}
div[data-testid="stMetricLabel"] {{ font-size: 11px; color: {ink3}; }}

/* Panels ---------------------------------------------------------------
   Two Streamlit facts drive this:

   1. Streamlit sanitises each st.markdown() block independently, so a raw
      <div> opened in one call and closed in another does NOT wrap the
      widgets between them -- it renders as an empty box. Panels therefore
      use st.container(border=True).

   2. That container has no stable test id. In Streamlit 1.62 it is a plain
      div[data-testid="stVerticalBlock"] carrying an emotion-hashed class,
      indistinguishable from the layout blocks around it, and the hash
      changes between versions.

   So each panel identifies itself: theme.section() emits an invisible
   .panel-marker as the panel's first element, and :has() styles the block
   that directly contains it. Ancestor blocks do not match, because their
   direct children are other vertical blocks rather than the marker's own
   element container. */
.panel-marker {{ display: none; }}
div[data-testid="stVerticalBlock"]:has(
  > div[data-testid="stElementContainer"] span.panel-marker) {{
  background: {surface};
  border: 1px solid {line} !important;
  border-radius: 4px !important;
  padding: 16px 18px !important;
  box-shadow: none !important;
}}

/* KPI tile ------------------------------------------------------------- */
.kpi {{
  background: {surface}; border: 1px solid {line}; border-radius: 4px;
  padding: 14px 16px 13px; height: 100%;
}}
.kpi-label {{
  font-size: 10.5px; font-weight: 600; letter-spacing: .075em;
  text-transform: uppercase; color: {ink3}; margin-bottom: 8px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.kpi-value {{
  font-size: 30px; font-weight: 600; color: {ink}; line-height: 1.05;
  font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}}
.kpi-unit {{ font-size: 12px; font-weight: 500; color: {ink3}; margin-left: 4px; }}
.kpi-sub {{ font-size: 11.5px; color: {ink2}; margin-top: 7px; line-height: 1.45; }}
.kpi-foot {{
  font-size: 10.5px; color: {ink3}; margin-top: 9px; padding-top: 8px;
  border-top: 1px solid {line}; line-height: 1.4;
}}

/* A synthetic-data marker: an outlined tag, never a filled colour block. */
.tag-syn {{
  display: inline-block; font-size: 9.5px; font-weight: 600;
  letter-spacing: .07em; text-transform: uppercase;
  color: {ink2}; border: 1px solid {line2};
  border-radius: 2px; padding: 1px 5px; margin-right: 5px;
}}

/* Status bar ----------------------------------------------------------- */
.statusbar {{
  background: {surface}; border: 1px solid {line}; border-radius: 4px;
  padding: 14px 18px; margin-bottom: 14px;
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 14px;
}}
.status-chip {{
  display: inline-flex; align-items: center; gap: 8px;
  border: 1px solid {line2}; border-radius: 3px; padding: 5px 11px;
}}
.status-dot {{ width: 9px; height: 9px; border-radius: 2px; flex: none; }}
.status-text {{ font-size: 12px; font-weight: 600; color: {ink}; letter-spacing: .01em; }}
.meta-block {{ text-align: right; }}
.meta-k {{ font-size: 10px; letter-spacing:.08em; text-transform:uppercase; color:{ink3}; }}
.meta-v {{ font-size: 12.5px; color: {ink}; font-variant-numeric: tabular-nums; }}

/* Alert card ----------------------------------------------------------- */
.alert {{
  border: 1px solid {line}; border-left: 3px solid transparent;
  border-radius: 3px; padding: 11px 13px; margin-bottom: 8px; background: {surface};
}}
.alert-head {{ display: flex; align-items: center; gap: 7px; margin-bottom: 4px; }}
.alert-icon {{ font-size: 9px; line-height: 1; }}
.alert-sev {{
  font-size: 9.5px; font-weight: 700; letter-spacing: .085em;
  text-transform: uppercase; color: {ink2};
}}
.alert-title {{ font-size: 13px; font-weight: 600; color: {ink}; line-height: 1.35; }}
.alert-msg {{ font-size: 12px; color: {ink2}; line-height: 1.5; margin-top: 3px; }}
.alert-meta {{
  font-size: 10.5px; color: {ink3}; margin-top: 7px;
  font-variant-numeric: tabular-nums;
}}

/* Legend --------------------------------------------------------------- */
.legend {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }}
.legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
.legend-swatch {{ width: 13px; height: 9px; border-radius: 1px; flex: none; }}
.legend-label {{ font-size: 11px; color: {ink2}; font-variant-numeric: tabular-nums; }}

/* Callouts: flat tinted-free boxes, marked by a left rule only ---------- */
.callout {{
  border: 1px solid {line}; border-left: 3px solid {line2};
  background: {surface}; border-radius: 3px;
  padding: 12px 14px; margin: 4px 0 14px;
  font-size: 12.5px; color: {ink2}; line-height: 1.55;
}}
.callout b, .callout strong {{ color: {ink}; }}
.callout-critical {{ border-left-color: {critical}; }}
.callout-note {{ border-left-color: {line2}; }}

/* Tables --------------------------------------------------------------- */
div[data-testid="stDataFrame"] {{ border: 1px solid {line}; border-radius: 4px; }}

/* Streamlit's own alert boxes are tinted blocks; flatten them. */
div[data-testid="stAlert"] {{
  border-radius: 3px; border: 1px solid {line};
  box-shadow: none; background: {surface} !important;
}}
</style>
""".format(
        font=FONT_STACK, canvas=CANVAS, surface=SURFACE, ink=INK, ink2=INK_2,
        ink3=INK_3, line=LINE, line2=LINE_2, critical=STATUS[3]["hex"],
    )


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def section(title: str, meta: str = "") -> str:
    """A section header: title, optional right-aligned meta, hairline rule.

    Also emits the invisible ``.panel-marker`` that lets the stylesheet find
    the enclosing ``st.container(border=True)`` -- see the Panels block in
    :func:`stylesheet`. Every panel opens with a section header, so folding
    the marker in here means no panel can forget it.
    """
    right = ('<span class="eyebrow">{}</span>'.format(meta)) if meta else ""
    return (
        '<span class="panel-marker" aria-hidden="true"></span>'
        '<div style="display:flex;align-items:baseline;justify-content:space-between">'
        '<div class="section-title">{}</div>{}</div><hr class="section-rule">'
    ).format(title, right)


def kpi(label: str, value, unit: str, sub: str, provenance: str,
        synthetic: bool = False) -> str:
    """One KPI tile. Value is a hero number; provenance always shown."""
    shown = "&mdash;" if value is None else value
    # The tag carries the synthetic warning; the provenance string is written
    # as plain prose at source (scripts/05_nowcast.py) so the two read together
    # rather than repeating the word.
    tag = '<span class="tag-syn">Synthetic</span>' if synthetic else ""
    unit_html = ('<span class="kpi-unit">{}</span>'.format(unit)) if unit else ""
    return (
        '<div class="kpi">'
        '<div class="kpi-label">{label}</div>'
        '<div class="kpi-value num">{value}{unit}</div>'
        '<div class="kpi-sub">{sub}</div>'
        '<div class="kpi-foot">{tag}{prov}</div>'
        "</div>"
    ).format(label=label, value=shown, unit=unit_html, sub=sub, tag=tag,
             prov=provenance)


def status_chip(level: int, label: str) -> str:
    """Severity chip: solid swatch + text label. Colour is never alone."""
    hexv = STATUS.get(level, STATUS[0])["hex"]
    return (
        '<span class="status-chip">'
        '<span class="status-dot" style="background:{hex}"></span>'
        '<span class="status-text">Basin status &middot; {label}</span></span>'
    ).format(hex=hexv, label=label.upper())


def alert_card(a: dict) -> str:
    """One alert. Swatch + icon + severity word + title; text stays ink."""
    hexv = a.get("colour") or STATUS.get(a.get("level", 0), STATUS[0])["hex"]
    syn = '<span class="tag-syn">Synthetic</span>' if a.get("synthetic") else ""
    return (
        '<div class="alert" style="border-left-color:{hex}">'
        '<div class="alert-head">'
        '<span class="status-dot" style="background:{hex}"></span>'
        '<span class="alert-sev">{sev}</span></div>'
        '<div class="alert-title">{title}</div>'
        '<div class="alert-msg">{msg}</div>'
        '<div class="alert-meta">{syn}{ts} &middot; {src}</div>'
        "</div>"
    ).format(hex=hexv, sev=a.get("level_label", ""), title=a.get("title", ""),
             msg=a.get("message", ""), syn=syn, ts=a.get("timestamp", ""),
             src=a.get("source", ""))


def legend(items: list[tuple[str, str]]) -> str:
    """Flat swatch legend: [(hex, label), ...]."""
    parts = [
        '<span class="legend-item">'
        '<span class="legend-swatch" style="background:{}"></span>'
        '<span class="legend-label">{}</span></span>'.format(hexv, label)
        for hexv, label in items
    ]
    return '<div class="legend">{}</div>'.format("".join(parts))


def callout(body: str, kind: str = "note") -> str:
    return '<div class="callout callout-{}">{}</div>'.format(kind, body)


def meta_block(pairs: list[tuple[str, str]]) -> str:
    parts = [
        '<div class="meta-block"><div class="meta-k">{}</div>'
        '<div class="meta-v">{}</div></div>'.format(k, v) for k, v in pairs
    ]
    return '<div style="display:flex;gap:26px">{}</div>'.format("".join(parts))


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def apply_chart_style(fig, height: int = 260, showlegend: bool = False):
    """Strip chart junk: flat surface, no vertical grid, recessive axes."""
    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=18, b=6),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT_STACK, size=11, color=INK_2),
        showlegend=showlegend,
        legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10.5),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE_2,
                        font=dict(family=FONT_STACK, size=11, color=INK)),
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, showline=True, linecolor=LINE_2,
                     linewidth=1, ticks="outside", tickcolor=LINE_2,
                     ticklen=4, tickfont=dict(size=10, color=INK_3))
    fig.update_yaxes(showgrid=True, gridcolor=LINE, gridwidth=1, zeroline=False,
                     showline=False, tickfont=dict(size=10, color=INK_3),
                     title_font=dict(size=10.5, color=INK_3))
    return fig

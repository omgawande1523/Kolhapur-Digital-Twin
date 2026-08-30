/* ===========================================================================
   Kolhapur Digital Twin — custom web client
   ---------------------------------------------------------------------------
   A second client for the SAME FastAPI backend that powers the Streamlit
   dashboard. No framework, no build step, no chart library: every chart is
   hand-built SVG. The one third-party dependency is Leaflet, vendored locally
   under web/vendor/, used only for the map -- the Streamlit client already
   uses it via folium, so this is continuity rather than a new dependency.

   THE ONE NON-NEGOTIABLE RULE IN THIS FILE
   ----------------------------------------
   Every honesty label the Streamlit client shows must appear here with EQUAL
   visual prominence — same critical-callout treatment, never demoted to a
   tooltip, a muted footnote, or a collapsed section:

     * the prototype / not-for-emergency-use disclaimer
     * the measured low back-test skill (CSI), stated as a number
     * `validated: false` and `advisory_only` on both advisories
     * each advisory's `headline_caveat` and `validation_note`
     * the landslide `terrain_finding`
     * `synthetic_inputs` vs `real_inputs`, side by side, never hidden
     * per-KPI provenance strings and Synthetic tags

   Severity colour is ALWAYS accompanied by an icon and a text label, per the
   accessibility rule documented in theme.py: two of the four severity steps
   sit below 3:1 contrast, so colour may never carry meaning alone.

   Nothing here computes or alters a number. This is a rendering layer over
   data the API has already produced.
   =========================================================================== */

'use strict';

/* --------------------------------------------------------------- constants */
const API = ''; // same origin: the UI is mounted at /ui on the API itself

// Severity scale — identical values to theme.py's STATUS dict.
const STATUS = [
  { hex: '#0ca30c', label: 'Normal',   icon: '#i-check' },
  { hex: '#fab219', label: 'Watch',    icon: '#i-alert' },
  { hex: '#ec835a', label: 'Warning',  icon: '#i-alert' },
  { hex: '#d03b3b', label: 'Critical', icon: '#i-alert' }
];
const DEPTH_RAMP = ['#86b6ef', '#2a78d6', '#104281'];
const SERIES_WATER = '#2a78d6';
const SERIES_RAIN  = '#eb6834';

const state = {
  event: null,
  events: {},
  nowcast: null,
  lead: 0,
  rasterCache: {}
};

/* ------------------------------------------------------------------ utils */
const $  = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

function esc(s) {
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function num(v, dp) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  if (typeof v !== 'number') return esc(v);
  return dp === undefined ? String(v) : v.toFixed(dp);
}

function icon(id, cls) {
  return '<svg class="ic ' + (cls || '') + '"><use href="' + id + '"/></svg>';
}

/** A callout. `sev` 0-3 selects the severity treatment; null = plain note. */
function callout(sevIdx, title, bodyHtml) {
  const critical = sevIdx !== null && sevIdx !== undefined;
  const s = critical ? STATUS[sevIdx] : null;
  const head = critical
    ? '<div class="callout-head">' +
        '<span class="sev-swatch" style="background:' + s.hex + '"></span>' +
        icon(s.icon) +
        '<span class="callout-sev">' + esc(title) + '</span>' +
      '</div>'
    : (title
        ? '<div class="callout-head">' + icon('#i-info') +
          '<span class="callout-sev">' + esc(title) + '</span></div>'
        : '');
  return '<div class="callout ' + (critical ? 'callout-critical' : 'callout-note') + '">' +
         head + '<div class="callout-body">' + bodyHtml + '</div></div>';
}

/** Fetch JSON, surfacing a styled banner (never a blank page) on failure. */
async function getJSON(path) {
  const r = await fetch(API + path, { headers: { Accept: 'application/json' } });
  if (!r.ok) {
    let detail = 'HTTP ' + r.status;
    try {
      const j = await r.json();
      if (j && j.detail) {
        detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
      }
    } catch (e) { /* non-JSON error body; the status code is enough */ }
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

function showApiError(msg) {
  const box = $('#api-error');
  $('#api-error-body').innerHTML =
    '<b>The dashboard could not reach the backend.</b><br>' + esc(msg) +
    '<br><br>Start it with <code>python scripts/run_api.py</code>. ' +
    'This client is a view over that API — it holds no data of its own, so ' +
    'there is deliberately nothing to show until the API answers.';
  box.hidden = false;
}
function clearApiError() { $('#api-error').hidden = true; }

/** Render a message into a container instead of leaving it blank. */
function emptyState(el, msg) {
  el.innerHTML = '<div class="empty-state">' + esc(msg) + '</div>';
}

/* ------------------------------------------------------------------ theme */
function initTheme() {
  const btn = $('#theme-toggle');
  const sync = () => {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    btn.setAttribute('aria-pressed', String(dark));
  };
  sync();
  btn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    const next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('mrsac-theme', next); } catch (e) { /* private mode */ }
    sync();
    // The basemap tiles and the painted overlay are pixels, not styled CSS,
    // so both must be swapped and repainted on a theme change.
    if (state.nowcast) { setTiles(); drawMap(); }
  });
}

/* ----------------------------------------------------------------- router */
const PAGES = ['overview', 'rainfall', 'reservoir', 'landslide', 'validation', 'provenance'];

function route() {
  const hash = (location.hash || '#overview').slice(1);
  const page = PAGES.indexOf(hash) >= 0 ? hash : 'overview';
  PAGES.forEach(p => { $('#page-' + p).hidden = (p !== page); });
  $$('.nav-item').forEach(a => a.classList.toggle('active', a.dataset.page === page));
  const loader = LOADERS[page];
  if (loader) loader();
  window.scrollTo(0, 0);
}

/* =========================================================================
   OVERVIEW
   ========================================================================= */
function kpiTile(label, k, synthetic) {
  const val = (k.value === null || k.value === undefined) ? '—' : k.value;
  const unit = k.unit ? '<span class="kpi-unit">' + esc(k.unit) + '</span>' : '';
  const tag = synthetic ? '<span class="tag-syn">Synthetic</span>' : '';
  return '<div class="kpi">' +
    '<div class="kpi-label">' + esc(label) + '</div>' +
    '<div class="kpi-value num">' + esc(val) + unit + '</div>' +
    '<div class="kpi-sub">' + esc(k.sub || '') + '</div>' +
    '<div class="kpi-foot">' + tag + esc(k.provenance || '') + '</div>' +
    '</div>';
}

async function loadOverview() {
  if (!state.event) return;
  let p;
  try {
    p = await getJSON('/nowcast/' + encodeURIComponent(state.event));
    clearApiError();
  } catch (e) {
    if (e.status === 404) {
      $('#ov-kpis').innerHTML = '';
      $('#ov-disclaimer').innerHTML = callout(3, 'No nowcast for this event',
        '<b>' + esc(e.message) + '</b><br>Generate it with ' +
        '<code>python scripts/05_nowcast.py --event ' + esc(state.event) + '</code>.');
      $('#ov-skill').innerHTML = '';
      $('#ov-alerts').innerHTML = '';
      $('#ov-leadchart').innerHTML = '';
      $('#map-empty').hidden = false;
      $('#map-empty').textContent = 'No nowcast raster for this event.';
      return;
    }
    showApiError(e.message);
    return;
  }
  state.nowcast = p;

  // --- header meta -------------------------------------------------------
  const st = p.basin_status || { level: 0, label: 'Normal' };
  const s = STATUS[st.level] || STATUS[0];
  $('#ov-meta').innerHTML =
    '<div><div class="meta-k">Basin status</div><div class="meta-v">' +
      '<span class="status-chip">' +
        '<span class="sev-swatch" style="background:' + s.hex + '"></span>' +
        icon(s.icon) +
        '<span class="status-text">' + esc(st.label) + '</span></span></div></div>' +
    '<div><div class="meta-k">Nowcast time</div><div class="meta-v">' + esc(p.timestamp) + '</div></div>' +
    '<div><div class="meta-k">Event</div><div class="meta-v">' + esc(p.event) + '</div></div>';

  // --- the disclaimer, at full prominence --------------------------------
  $('#ov-disclaimer').innerHTML = callout(3, 'Prototype — not for public emergency use',
    esc(p.disclaimer));

  // --- the measured low-skill notice, as a number ------------------------
  const conf = (p.kpis && p.kpis.model_confidence) || {};
  if (typeof conf.value === 'number' && conf.value < 0.1) {
    $('#ov-skill').innerHTML = callout(3, 'Measured back-test skill is very low',
      '<b>CSI ' + conf.value.toFixed(4) + '.</b> This is the real, ' +
      'honestly-reported result, not a placeholder. The predicted extent below ' +
      'should be read as an illustration of the pipeline, not as a usable flood ' +
      'forecast. The <a href="#validation" style="text-decoration:underline">' +
      'Validation page</a> shows the full table and explains why.');
  } else {
    $('#ov-skill').innerHTML = '';
  }

  // --- KPI row -----------------------------------------------------------
  const k = p.kpis || {};
  $('#ov-kpis').innerHTML =
    kpiTile('Rainfall intensity · 1h', k.rainfall_intensity_mmhr || {}, true) +
    kpiTile('River stage · Rajaram Bandhara', k.river_stage_m || {}, true) +
    kpiTile('Predicted peak inundation', k.predicted_peak_inundation_km2 || {}, false) +
    kpiTile('Model confidence · measured CSI', conf, false);

  // --- alerts ------------------------------------------------------------
  const alerts = p.alerts || [];
  $('#alert-count').textContent = alerts.length + ' active · most severe first';
  $('#ov-alerts').innerHTML = alerts.length ? alerts.map(a => {
    const sv = STATUS[a.level] || STATUS[0];
    const syn = a.synthetic ? '<span class="tag-syn">Synthetic</span>' : '';
    return '<div class="alert" style="border-left-color:' + sv.hex + '">' +
      '<div class="alert-head">' +
        '<span class="sev-swatch" style="background:' + sv.hex + '"></span>' +
        icon(sv.icon) +
        '<span class="alert-sev">' + esc(a.level_label) + '</span></div>' +
      '<div class="alert-title">' + esc(a.title) + '</div>' +
      '<div class="alert-msg">' + esc(a.message) + '</div>' +
      '<div class="alert-meta">' + syn + '<span>' + esc(a.timestamp) +
        ' · ' + esc(a.source) + '</span></div></div>';
  }).join('') : '<div class="empty-state">No active alerts.</div>';

  // --- lead-time buttons + map ------------------------------------------
  const leads = p.lead_times_h || [0];
  $('#lead-buttons').innerHTML = leads.map(h =>
    '<button class="lead-btn' + (h === state.lead ? ' active' : '') +
    '" data-lead="' + h + '" type="button">' + (h === 0 ? 'Now' : '+' + h + 'h') +
    '</button>').join('');
  $$('#lead-buttons .lead-btn').forEach(b => {
    b.addEventListener('click', () => {
      state.lead = Number(b.dataset.lead);
      $$('#lead-buttons .lead-btn').forEach(x =>
        x.classList.toggle('active', Number(x.dataset.lead) === state.lead));
      loadMap();
    });
  });
  loadMap();

  // --- lead-time bar chart ----------------------------------------------
  const fa = (p.series && p.series.forecast_area_km2) || {};
  const pts = Object.keys(fa).map(h => ({ h: Number(h), v: fa[h] }))
                    .sort((a, b) => a.h - b.h);
  $('#ov-leadchart').innerHTML = pts.length
    ? barChart(pts.map(d => ({ label: d.h === 0 ? 'Now' : '+' + d.h + 'h', value: d.v })),
               SERIES_WATER, 'km²')
    : '<div class="empty-state">No frame data.</div>';

  $('#foot-src').textContent = 'Live from the Layer-5 API · generated ' + (p.generated || '');
}

/* ------------------------------------------------------------------- map
   A REAL map, not a floating pixel field.

   The first version painted the depth raster onto a bare canvas with no
   basemap. The data was correct, but with only ~950 wet cells out of 132,818
   (0.7% of the grid — genuinely sparse) the result was disconnected specks on
   an empty background: geographically meaningless to look at.

   This uses Leaflet with the SAME CartoDB basemap the Streamlit client uses
   (positron in light, dark_matter in dark), and georeferences the depth raster
   onto it with the `bounds_wgs84` the API already returns. The flood cells now
   sit on the Panchganga, the streets and the ward outlines, which is what makes
   a sparse pattern legible.

   The raster is requested at max_size=400, which returns downsample_factor 1 —
   the full 371x358 analysis grid, not a halved one.
   --------------------------------------------------------------------- */
let LMAP = null, LTILE = null, LLABELS = null, LFLOOD = null, LSTATIONS = null;

// Basemap: Esri's Light/Dark Gray Canvas.
//
// The Streamlit client uses CartoDB positron via folium, and that was the first
// choice here for continuity. It had to be dropped: CartoDB now gates its
// basemaps, and every tile comes back stamped "API KEY REQUIRED" across the
// image. Verified directly -- the tile returns HTTP 200, so it fails silently
// rather than erroring, which is exactly the kind of thing only looking at the
// render catches.
//
// Esri's Gray Canvas is keyless, is a deliberately muted cartographic style
// that suits a flat minimal design, and ships a matched light/dark pair -- so
// the basemap follows the theme toggle instead of staying light in dark mode.
// Attribution is required and is rendered in the map's attribution control.
const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/';
const ESRI_ATTR =
  'Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap ' +
  'contributors, and the GIS user community';
// Esri splits its Gray Canvas into a base and a separate labels ("Reference")
// layer, so place names need the second request. Labels are drawn in a custom
// pane ABOVE the flood overlay -- otherwise the overlay hides the very street
// and ward names that make a sparse flood pattern readable.
const TILES = {
  light: {
    url:    ESRI + 'World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    labels: ESRI + 'World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
    attr:   ESRI_ATTR
  },
  dark: {
    url:    ESRI + 'World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    labels: ESRI + 'World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
    attr:   ESRI_ATTR
  }
};

function currentTheme() {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function ensureMap(bounds) {
  if (typeof L === 'undefined') return null;   // vendored Leaflet missing
  if (LMAP) return LMAP;
  const w = bounds[0], s = bounds[1], e = bounds[2], n = bounds[3];

  LMAP = L.map('leaf-map', {
    zoomControl: true,
    attributionControl: true,
    scrollWheelZoom: false   // page scrolling wins; zoom via the +/- control
  });
  LMAP.fitBounds([[s, w], [n, e]]);
  // Pane order: tiles (200) < flood overlay (400) < labels (450) < markers (600)
  LMAP.createPane('labels');
  LMAP.getPane('labels').style.zIndex = 450;
  LMAP.getPane('labels').style.pointerEvents = 'none';
  L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(LMAP);
  setTiles();
  return LMAP;
}

function setTiles() {
  if (!LMAP) return;
  const t = TILES[currentTheme()];
  if (LTILE) { LMAP.removeLayer(LTILE); LTILE = null; }
  if (LLABELS) { LMAP.removeLayer(LLABELS); LLABELS = null; }
  const box = $('#lyr-basemap');
  if (box && !box.checked) return;

  LTILE = L.tileLayer(t.url, { attribution: t.attr, maxZoom: 19 });
  let failed = 0;
  LTILE.on('tileerror', function () {
    // Offline or blocked: say so rather than leaving an unexplained void.
    if (++failed === 3 && $('#map-note')) {
      $('#map-note').innerHTML = callout(null, 'Basemap tiles unavailable',
        'The flood overlay is still correctly georeferenced and drawn to scale, ' +
        'but the street basemap could not be fetched (no network, or tiles ' +
        'blocked). Everything else on this page is served locally.');
    }
  });
  LTILE.addTo(LMAP);
  LLABELS = L.tileLayer(t.labels, { maxZoom: 19, pane: 'labels' });
  LLABELS.addTo(LMAP);
}

async function loadMap() {
  const key = state.event + ':' + state.lead;
  if (!state.rasterCache[key]) {
    try {
      // max_size 400 -> downsample_factor 1 -> the full analysis grid.
      const r = await getJSON('/nowcast/' + encodeURIComponent(state.event) +
                              '/raster?lead_h=' + state.lead + '&max_size=400');
      state.rasterCache[key] = r;
    } catch (e) {
      $('#map-empty').hidden = false;
      $('#map-empty').textContent = 'No raster at this lead time (' + e.message + ').';
      return;
    }
  }
  drawMap();
  loadStationMarkers();
}

/** Paint the depth matrix to an offscreen canvas and return a PNG data URI. */
function rasterToPNG(r) {
  const rows = r.data.length, cols = r.data[0].length;
  const cv = document.createElement('canvas');
  cv.width = cols; cv.height = rows;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  const cls = r.depth_classes_m || [0.3, 1.5];
  const ramp = DEPTH_RAMP.map(hexToRGB);
  const counts = [0, 0, 0];

  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const v = r.data[y][x];
      const i = (y * cols + x) * 4;
      if (v > 0.001) {
        const b = v >= cls[1] ? 2 : (v >= cls[0] ? 1 : 0);
        counts[b]++;
        img.data[i] = ramp[b][0];
        img.data[i + 1] = ramp[b][1];
        img.data[i + 2] = ramp[b][2];
        img.data[i + 3] = 235;
      } else {
        img.data[i + 3] = 0;        // dry stays fully transparent
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return { url: cv.toDataURL('image/png'), counts: counts, cls: cls };
}

function drawMap() {
  const key = state.event + ':' + state.lead;
  const r = state.rasterCache[key];
  if (!r || !r.data || !r.data.length) {
    $('#map-empty').hidden = false;
    $('#map-empty').textContent = 'No raster data.';
    return;
  }
  $('#map-empty').hidden = true;

  const b = r.bounds_wgs84;
  const w = b[0], s = b[1], e = b[2], n = b[3];
  const map = ensureMap(b);
  const painted = rasterToPNG(r);

  if (!map) {
    // Leaflet unavailable: degrade to the plain raster rather than showing
    // nothing, and say why.
    $('#leaf-map').innerHTML =
      '<img src="' + painted.url + '" style="width:100%;image-rendering:pixelated" ' +
      'alt="Predicted inundation depth">';
    $('#map-note').innerHTML = callout(null, 'Basemap library unavailable',
      'Showing the depth raster without geographic context because ' +
      'vendor/leaflet.js did not load.');
  } else {
    if (LFLOOD) { map.removeLayer(LFLOOD); LFLOOD = null; }
    const fbox = $('#lyr-flood');
    if (!fbox || fbox.checked) {
      LFLOOD = L.imageOverlay(painted.url, [[s, w], [n, e]], {
        opacity: 1, className: 'flood-overlay', interactive: false
      }).addTo(map);
    }
    setTimeout(function () { map.invalidateSize(); }, 60);
  }

  // Data-driven legend: an empty class says "none" rather than showing a
  // swatch for water that is not there.
  const cls = painted.cls;
  const labels = ['< ' + cls[0] + ' m', cls[0] + '–' + cls[1] + ' m', '> ' + cls[1] + ' m'];
  let leg = DEPTH_RAMP.map(function (hex, i) {
    return '<span class="legend-item"><span class="legend-swatch" style="background:' +
      hex + '"></span><span class="legend-label">' + labels[i] + ' · ' +
      (painted.counts[i] === 0 ? 'none' : painted.counts[i] + ' cells') +
      '</span></span>';
  }).join('');
  leg += '<span class="legend-item"><span class="legend-swatch" style="background:' +
    STATUS[0].hex + ';border-radius:50%"></span>' +
    '<span class="legend-label">Station normal</span></span>' +
    '<span class="legend-item"><span class="legend-swatch" style="background:' +
    STATUS[3].hex + ';border-radius:50%"></span>' +
    '<span class="legend-label">Station near/above warning</span></span>';
  $('#map-legend').innerHTML = leg;

  $('#map-meta').textContent =
    'lead +' + r.lead_h + 'h · ' + r.flooded_km2.toFixed(3) + ' km² · max ' +
    r.max_depth_m.toFixed(2) + ' m · ' + r.shape[0] + '×' + r.shape[1] +
    ' cells at 30 m';
}

/** Real station positions from /stations, drawn as circle markers. */
async function loadStationMarkers() {
  if (!LMAP) return;
  if (LSTATIONS) { LMAP.removeLayer(LSTATIONS); LSTATIONS = null; }
  const sbox = $('#lyr-stations');
  if (sbox && !sbox.checked) return;

  let st;
  try { st = await getJSON('/stations/' + encodeURIComponent(state.event)); }
  catch (e) { return; }

  const warn = 43.0;   // config warning level, as used by the Streamlit map
  LSTATIONS = L.layerGroup();
  (st.stations || []).forEach(function (r) {
    const critical = (r.kind === 'river_stage' && r.value >= warn - 1.0);
    const col = critical ? STATUS[3].hex : STATUS[0].hex;
    L.circleMarker([r.lat, r.lon], {
      radius: 5, weight: 2, color: col, fillColor: col, fillOpacity: 1
    }).bindPopup(
      '<b>' + esc(r.name) + '</b><br>' + esc(r.kind) + ' = ' +
      Number(r.value).toFixed(2) + ' ' + esc(r.unit) +
      '<br><span style="color:#8b949e">Synthetic — not RTDAS</span>'
    ).addTo(LSTATIONS);
  });
  LSTATIONS.addTo(LMAP);
}

function hexToRGB(h) {
  h = h.replace('#', '').trim();
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/* =========================================================================
   HAND-BUILT SVG CHARTS  (no chart library)
   ========================================================================= */
function barChart(items, colour, unit) {
  const W = 900, H = 150, padL = 46, padR = 12, padT = 10, padB = 26;
  const max = Math.max(...items.map(d => d.value), 0.0001);
  const iw = W - padL - padR, ih = H - padT - padB;
  const bw = iw / items.length;

  let g = '';
  for (let i = 0; i <= 3; i++) {
    const y = padT + ih - (ih * i / 3);
    g += '<line class="grid" x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '"/>' +
         '<text class="tick" x="' + (padL - 6) + '" y="' + (y + 3) + '" text-anchor="end">' +
         (max * i / 3).toFixed(2) + '</text>';
  }
  const bars = items.map((d, i) => {
    const h = Math.max((d.value / max) * ih, 1);
    const x = padL + i * bw + bw * 0.18;
    const y = padT + ih - h;
    return '<rect x="' + x + '" y="' + y + '" width="' + (bw * 0.64) + '" height="' + h +
           '" fill="' + colour + '"><title>' + esc(d.label) + ': ' +
           d.value.toFixed(3) + ' ' + unit + '</title></rect>' +
           '<text class="tick" x="' + (x + bw * 0.32) + '" y="' + (H - 8) +
           '" text-anchor="middle">' + esc(d.label) + '</text>';
  }).join('');

  return '<div class="chart-block"><svg class="chart" viewBox="0 0 ' + W + ' ' + H +
         '" preserveAspectRatio="none" role="img">' + g + bars +
         '<line class="axis" x1="' + padL + '" y1="' + (padT + ih) + '" x2="' + (W - padR) +
         '" y2="' + (padT + ih) + '"/></svg></div>';
}

/**
 * Stacked small multiples sharing one x-axis, with a single NOW rule.
 * Deliberately NOT a dual-axis chart — see the chart policy in theme.py.
 */
function stackedSeries(times, series, nowIndex) {
  const W = 900, padL = 48, padR = 14, rowH = 118, gap = 26, padT = 16, padB = 26;
  const n = times.length;
  const iw = W - padL - padR;
  const H = padT + series.length * rowH + (series.length - 1) * gap + padB;
  const xAt = i => padL + (n <= 1 ? 0 : (i / (n - 1)) * iw);

  let out = '';
  series.forEach((s, si) => {
    const top = padT + si * (rowH + gap);
    const ih = rowH - 22;
    const vals = s.values.filter(v => typeof v === 'number' && !Number.isNaN(v));
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (s.kind === 'bar') lo = 0;
    if (s.warn !== undefined) { hi = Math.max(hi, s.warn); lo = Math.min(lo, s.warn); }
    if (hi === lo) hi = lo + 1;
    const pad = (hi - lo) * 0.12;
    hi += pad; lo -= (s.kind === 'bar' ? 0 : pad);
    const yAt = v => top + 18 + ih - ((v - lo) / (hi - lo)) * ih;

    out += '<text class="tick" x="' + padL + '" y="' + (top + 8) +
           '" style="font-size:10.5px">' + esc(s.title) + '</text>';
    for (let i = 0; i <= 2; i++) {
      const val = lo + (hi - lo) * i / 2;
      const y = yAt(val);
      out += '<line class="grid" x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) +
             '" y2="' + y + '"/><text class="tick" x="' + (padL - 6) + '" y="' + (y + 3) +
             '" text-anchor="end">' + val.toFixed(s.dp === undefined ? 1 : s.dp) + '</text>';
    }
    if (s.warn !== undefined) {
      const wy = yAt(s.warn);
      out += '<line class="warnline" x1="' + padL + '" y1="' + wy + '" x2="' + (W - padR) +
             '" y2="' + wy + '"/><text class="tick" x="' + (W - padR) + '" y="' + (wy - 4) +
             '" text-anchor="end">warning level</text>';
    }

    if (s.kind === 'bar') {
      const bw = Math.max(iw / n * 0.7, 1);
      out += s.values.map((v, i) =>
        '<rect x="' + (xAt(i) - bw / 2) + '" y="' + yAt(v) + '" width="' + bw +
        '" height="' + Math.max(yAt(lo) - yAt(v), 0) + '" fill="' + s.colour +
        '"><title>' + esc(times[i]) + ': ' + v.toFixed(2) + '</title></rect>').join('');
    } else {
      // Observed portion solid, forecast portion dashed.
      const seg = (from, to, dash) => {
        const d = [];
        for (let i = from; i <= to; i++) {
          if (typeof s.values[i] !== 'number') continue;
          d.push((d.length ? 'L' : 'M') + xAt(i) + ' ' + yAt(s.values[i]));
        }
        return d.length ? '<path d="' + d.join(' ') + '" fill="none" stroke="' + s.colour +
               '" stroke-width="2" stroke-linejoin="round"' +
               (dash ? ' stroke-dasharray="3 3"' : '') + '/>' : '';
      };
      const ni = (nowIndex === undefined || nowIndex === null) ? n - 1 : nowIndex;
      out += seg(0, ni, false) + seg(ni, n - 1, true);
    }

    if (nowIndex !== undefined && nowIndex !== null && nowIndex >= 0) {
      const nx = xAt(nowIndex);
      out += '<line class="nowline" x1="' + nx + '" y1="' + (top + 14) + '" x2="' + nx +
             '" y2="' + (top + 18 + ih) + '"/>';
      if (si === 0) out += '<text class="nowlbl" x="' + (nx + 4) + '" y="' + (top + 12) + '">NOW</text>';
    }
    out += '<line class="axis" x1="' + padL + '" y1="' + (top + 18 + ih) + '" x2="' +
           (W - padR) + '" y2="' + (top + 18 + ih) + '"/>';
  });

  // Shared x labels
  const step = Math.max(1, Math.floor(n / 6));
  for (let i = 0; i < n; i += step) {
    out += '<text class="tick" x="' + xAt(i) + '" y="' + (H - 8) + '" text-anchor="middle">' +
           esc(String(times[i]).slice(5, 16)) + '</text>';
  }
  return '<svg class="chart" viewBox="0 0 ' + W + ' ' + H + '" role="img">' + out + '</svg>';
}

/* =========================================================================
   RAINFALL & SENSORS
   ========================================================================= */
async function loadRainfall() {
  if (!state.event) return;
  const host = $('#rf-charts');
  let p = state.nowcast;
  try {
    if (!p || p.event !== state.event) p = await getJSON('/nowcast/' + encodeURIComponent(state.event));
    clearApiError();
  } catch (e) {
    if (e.status === 404) { emptyState(host, 'No nowcast for this event yet.'); return; }
    showApiError(e.message); return;
  }
  state.nowcast = p;

  $('#rf-caveat').innerHTML = callout(null, 'What is observed and what is modelled',
    'Daily rainfall totals are <b>real observed data</b> (IMD Pune 0.25° gridded). ' +
    'The hourly distribution and every station reading are <b>synthetic stand-ins</b> ' +
    'for MRSAC’s RTDAS network, which was not available for this build. ' +
    'River stage is a modelled linear-reservoir proxy, <b>not a WRD gauge reading</b>.');

  const ser = p.series || {};
  const times = ser.timestamps || [];
  const fa = ser.forecast_area_km2 || {};
  const areaSeries = new Array(times.length).fill(null);
  const nowIdx = (ser.now_index === undefined) ? times.length - 1 : ser.now_index;
  Object.keys(fa).forEach(h => {
    const i = nowIdx + Number(h);
    if (i >= 0 && i < times.length) areaSeries[i] = fa[h];
  });

  $('#rf-window').textContent = times.length + ' hourly steps · NOW at index ' + nowIdx;
  host.innerHTML = times.length ? stackedSeries(times, [
    { title: 'Rainfall  (mm/h)',  values: ser.rain_mm || [],       colour: SERIES_RAIN,  kind: 'bar',  dp: 1 },
    { title: 'River stage  (m)',  values: ser.river_stage_m || [], colour: SERIES_WATER, kind: 'line', dp: 1,
      warn: 43.0 },
    { title: 'Predicted inundation  (km²)', values: areaSeries,    colour: SERIES_WATER, kind: 'line', dp: 2 }
  ], nowIdx) : '<div class="empty-state">No series data.</div>';

  // --- stations ----------------------------------------------------------
  try {
    const s = await getJSON('/stations/' + encodeURIComponent(state.event));
    $('#rf-station-note').textContent = s.synthetic ? 'Synthetic RTDAS stand-in' : '';
    const rows = (s.stations || []).map(r =>
      '<tr><td>' + esc(r.station_id) + '</td><td>' + esc(r.name) + '</td><td>' +
      esc(r.kind) + '</td><td class="n">' + num(r.value, 2) + '</td><td>' +
      esc(r.unit) + '</td><td>' + esc(r.timestamp) + '</td></tr>').join('');
    $('#rf-stations').innerHTML =
      callout(1, 'Synthetic readings',
        '<b>' + esc(s.warning) + '</b> Station names and coordinates are real ' +
        'places; every value below is generated. IDs are prefixed <code>SYN-</code> ' +
        'so a synthetic reading cannot be mistaken for an observation.') +
      '<div class="tbl-wrap"><table class="tbl"><thead><tr>' +
      '<th>Station</th><th>Name</th><th>Type</th><th class="n">Value</th>' +
      '<th>Unit</th><th>Time</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
  } catch (e) {
    emptyState($('#rf-stations'), 'Station feed unavailable (' + e.message + ').');
  }
}

/* =========================================================================
   RESERVOIR ADVISORY
   ========================================================================= */
async function loadReservoir() {
  if (!state.event) return;
  const host = $('#res-body');
  let r;
  try { r = await getJSON('/reservoir/' + encodeURIComponent(state.event)); clearApiError(); }
  catch (e) {
    $('#res-caveat').innerHTML = '';
    emptyState(host, e.status === 404
      ? 'No reservoir advisory for this event. Run: python scripts/08_advisories.py --event ' + state.event
      : 'Could not load the advisory (' + e.message + ').');
    if (e.status !== 404) showApiError(e.message);
    return;
  }

  // Headline caveat at the same prominence as the low-skill notice.
  $('#res-caveat').innerHTML =
    callout(3, 'Illustrative — not an operational system',
      '<b>' + esc(r.headline_caveat) + '</b>') +
    callout(3, 'Not validated · no skill score',
      esc(r.validation_note) +
      '<br><br><span class="tag-syn">validated: ' + String(r.validated) + '</span>' +
      '<span class="tag-syn">advisory_only: ' + String(r.advisory_only) + '</span>' +
      '<span class="tag-syn">config_verified: ' + String(r.config_verified) + '</span>');

  const dams = r.dams || {};
  host.innerHTML = Object.keys(dams).map(key => {
    const d = dams[key];
    const loc = d.dam_location || {};
    const actIdx = { 'hold': 0, 'gradual release': 1, 'high release': 2 }[d.recommended_action] || 0;
    const sv = STATUS[actIdx];

    const outside = loc.inside_modelled_aoi === false
      ? callout(null, 'This dam is outside the modelled domain',
          'It sits about <b>' + esc(loc.distance_to_aoi_km) + ' km</b> from the 120 km² ' +
          'AOI this project simulates, so its catchment is not in the grid. Inflow is ' +
          'estimated by applying <b>real observed IMD rainfall</b> to a <b>configured</b> ' +
          'catchment area using the same SCS-CN method as the flood model — it is not ' +
          'routed from this project’s DEM.')
      : '';

    const kpis =
      '<div class="kpi-grid">' +
      kpiTile('Current storage', { value: d.current_storage_pct, unit: '%',
        sub: num(d.current_storage_mcm, 1) + ' of ' + num(d.live_storage_mcm, 1) + ' Mm³ live',
        provenance: 'No telemetry — seasonal rule-curve target' }, true) +
      kpiTile('Forecast inflow', { value: d.forecast_inflow_m3s, unit: 'm³/s',
        sub: num(d.forecast_inflow_volume_mcm, 2) + ' Mm³ over the horizon',
        provenance: 'From observed IMD rainfall via SCS-CN' }, false) +
      kpiTile('Recommended release', { value: d.recommended_release_m3s, unit: 'm³/s',
        sub: 'cap ' + num(d.downstream_capacity_m3s, 0) + ' m³/s downstream safe conveyance',
        provenance: 'Rule-based recommendation — illustrative' }, false) +
      kpiTile('Projected storage', { value: d.projected_storage_pct, unit: '%',
        sub: num(d.projected_storage_mcm, 1) + ' Mm³ after the horizon',
        provenance: 'Mass balance: storage + inflow − release' }, false) +
      '</div>';

    const ladder =
      '<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Constraint</th>' +
      '<th class="n">Value m³/s</th></tr></thead><tbody>' +
      '<tr><td>Downstream safe conveyance (config estimate)</td><td class="n">' + num(d.downstream_capacity_m3s, 1) + '</td></tr>' +
      '<tr><td>Dam maximum outflow (config estimate)</td><td class="n">' + num(d.max_outflow_m3s, 1) + '</td></tr>' +
      '<tr class="row-em"><td>Recommended release</td><td class="n">' + num(d.recommended_release_m3s, 1) + '</td></tr>' +
      '<tr><td>Forecast inflow</td><td class="n">' + num(d.forecast_inflow_m3s, 1) + '</td></tr>' +
      '</tbody></table></div>';

    // synthetic_inputs / real_inputs as two visible columns, never a tooltip.
    const dual =
      '<div class="dual">' +
        '<div class="dual-col"><h4>' + icon('#i-alert') + 'Stand-in inputs</h4><ul class="dual-list">' +
        (d.synthetic_inputs || []).map(x => '<li><span class="bullet">—</span><span>' + esc(x) + '</span></li>').join('') +
        '</ul></div>' +
        '<div class="dual-col"><h4>' + icon('#i-check') + 'Real observed inputs</h4><ul class="dual-list">' +
        (d.real_inputs || []).map(x => '<li><span class="bullet">—</span><span>' + esc(x) + '</span></li>').join('') +
        '</ul></div>' +
      '</div>';

    return '<section class="panel">' +
      '<div class="panel-head"><h3 class="panel-title">' + esc(d.dam) + '</h3>' +
      '<span class="eyebrow">advisory only · not validated · ' + esc(d.timestamp) + '</span></div>' +
      outside +
      '<div class="hero-action">' +
        '<span class="sev-swatch" style="background:' + sv.hex + '"></span>' +
        icon(sv.icon) +
        '<span class="hero-word">' + esc(d.recommended_action) + '</span>' +
        '<span class="eyebrow">recommended action</span></div>' +
      kpis +
      '<h4 class="chart-title" style="margin-top:var(--s4)">WHY THIS RECOMMENDATION</h4>' +
      callout(null, '', '<b>Bound by:</b> ' + esc(d.binding_constraint) + '<br><br>' +
        esc(d.reason) + '<br><br><b>Gates:</b> ' + esc(d.gates_recommendation)) +
      '<h4 class="chart-title">CONSTRAINT LADDER</h4>' + ladder +
      callout(null, 'No downstream hydraulic simulation exists',
        'This project models pluvial flooding only and has no river routing, so the ' +
        'requirement that a release must not worsen downstream flooding is enforced as a ' +
        '<i>constraint</i>, not a simulation: a hard cap at the configured safe-conveyance ' +
        'figure, plus a refusal to increase release while the basin nowcast is at Warning ' +
        'or above. Downstream alert level at this instant: <b>' +
        esc(d.downstream_alert_level) + '</b>.') +
      '<h4 class="chart-title" style="margin-top:var(--s5)">WHAT IS REAL, AND WHAT IS A STAND-IN</h4>' +
      dual +
      '<p class="fineprint">' + esc(d.validation_note) + '</p>' +
      '</section>';
  }).join('');
}

/* =========================================================================
   LANDSLIDE
   ========================================================================= */
async function loadLandslide() {
  if (!state.event) return;
  const host = $('#ls-body');
  let l;
  try { l = await getJSON('/landslide/' + encodeURIComponent(state.event)); clearApiError(); }
  catch (e) {
    $('#ls-caveat').innerHTML = '';
    emptyState(host, e.status === 404
      ? 'No landslide advisory for this event. Run: python scripts/08_advisories.py --event ' + state.event
      : 'Could not load the layer (' + e.message + ').');
    if (e.status !== 404) showApiError(e.message);
    return;
  }

  $('#ls-caveat').innerHTML =
    callout(3, 'Unvalidated proxy — not a slope-stability model',
      '<b>' + esc(l.headline_caveat) + '</b>') +
    callout(3, 'Cannot be scored', esc(l.validation_note) +
      '<br><br><span class="tag-syn">validated: ' + String(l.validated) + '</span>') +
    // The terrain finding is the single most important thing on this page.
    callout(3, 'Measured terrain finding', '<b>' + esc(l.terrain_finding) + '</b>');

  const per = (l.summary && l.summary.per_class) || {};
  const rows = (l.class_labels || []).map(lab => {
    const c = per[lab] || {};
    const idx = (l.class_labels || []).indexOf(lab);
    const sv = STATUS[Math.min(idx, 3)];
    return '<tr><td><span class="legend-item">' +
      '<span class="sev-swatch" style="background:' + sv.hex + '"></span>' +
      '<span>' + esc(lab) + '</span></span></td>' +
      '<td class="n">' + num(c.cells) + '</td>' +
      '<td class="n">' + num(c.area_km2, 4) + '</td>' +
      '<td class="n">' + num(c.pct_of_aoi, 3) + '</td>' +
      '<td class="n">' + num(c.cells_on_built_up) + '</td></tr>';
  }).join('');

  const ti = l.terrain_inputs || {};
  const ri = l.rainfall_inputs || {};

  host.innerHTML =
    '<section class="panel">' +
      '<div class="panel-head"><h3 class="panel-title">Susceptibility classes</h3>' +
      '<span class="eyebrow">' + esc(l.timestamp) + '</span></div>' +
      '<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Class</th>' +
      '<th class="n">Cells</th><th class="n">Area km²</th><th class="n">% of AOI</th>' +
      '<th class="n">Cells on built-up</th></tr></thead><tbody>' + rows + '</tbody></table></div>' +
      '<p class="fineprint">Elevated on inhabited land: <b>' +
        esc(String(l.summary && l.summary.any_elevated_on_inhabited_land)) + '</b>.</p>' +
    '</section>' +
    '<section class="panel">' +
      '<div class="panel-head"><h3 class="panel-title">Inputs and method</h3></div>' +
      '<div class="dual">' +
        '<div class="dual-col"><h4>' + icon('#i-slope') + 'Terrain (real)</h4><ul class="dual-list">' +
          '<li><span class="bullet">—</span><span>' + esc(ti.slope_source) + '</span></li>' +
          '<li><span class="bullet">—</span><span>Median slope ' + num(ti.slope_median_deg, 2) + '°</span></li>' +
          '<li><span class="bullet">—</span><span>Maximum slope ' + num(ti.slope_max_deg, 2) + '°</span></li>' +
          '<li><span class="bullet">—</span><span>Cells ≥ 20°: <b>' + num(ti.cells_ge_20deg) + '</b></span></li>' +
          '<li><span class="bullet">—</span><span>' + esc(ti.landcover_source) + '</span></li>' +
        '</ul></div>' +
        '<div class="dual-col"><h4>' + icon('#i-drop') + 'Rainfall trigger (real totals)</h4><ul class="dual-list">' +
          '<li><span class="bullet">—</span><span>24 h: ' + num(ri.rain_24h_mm, 2) + ' mm</span></li>' +
          '<li><span class="bullet">—</span><span>Antecedent 5-day: ' + num(ri.antecedent_5day_mm, 2) + ' mm</span></li>' +
          '<li><span class="bullet">—</span><span>Trigger level: ' + num(ri.trigger_level) + '</span></li>' +
          '<li><span class="bullet">—</span><span>' + esc(ri.trigger_explanation) + '</span></li>' +
          '<li><span class="bullet">—</span><span>' + esc(ri.source) + '</span></li>' +
        '</ul></div>' +
      '</div>' +
      '<p class="fineprint"><b>Method.</b> ' + esc(l.method) + '</p>' +
    '</section>';
}

/* =========================================================================
   VALIDATION
   ========================================================================= */
function scoreTable(scores) {
  const cols = [['csi', 'CSI / IoU', 4], ['pod', 'POD', 4], ['far', 'FAR', 4],
                ['f1', 'F1', 4], ['mcc', 'MCC', 4], ['frequency_bias', 'Bias', 2]];
  const head = '<tr><th>Model</th>' + cols.map(c => '<th class="n">' + c[1] + '</th>').join('') +
               '<th class="n">TP</th><th class="n">FP</th><th class="n">FN</th></tr>';
  const rows = Object.keys(scores).map(name => {
    const s = scores[name] || {};
    const em = name.indexOf('physics') === 0 ? ' class="row-em"' : '';
    return '<tr' + em + '><td>' + esc(name) + '</td>' +
      cols.map(c => '<td class="n">' +
        (typeof s[c[0]] === 'number' ? s[c[0]].toFixed(c[2]) : '—') + '</td>').join('') +
      '<td class="n">' + num(s.tp) + '</td><td class="n">' + num(s.fp) +
      '</td><td class="n">' + num(s.fn) + '</td></tr>';
  }).join('');
  return '<div class="tbl-wrap"><table class="tbl"><thead>' + head +
         '</thead><tbody>' + rows + '</tbody></table></div>';
}

async function loadValidation() {
  const host = $('#val-body');
  let v;
  try { v = await getJSON('/validation'); clearApiError(); }
  catch (e) {
    emptyState(host, e.status === 404
      ? 'No validation report yet. Run: python scripts/06_validate.py'
      : 'Could not load validation (' + e.message + ').');
    if (e.status !== 404) showApiError(e.message);
    return;
  }

  let html = '';
  Object.keys(v.events || {}).forEach(name => {
    const ev = v.events[name];
    html += '<section class="panel"><div class="panel-head">' +
      '<h3 class="panel-title">' + esc(name) + '</h3><span class="eyebrow">' +
      (ev.scored ? 'scored at ' + esc(ev.validation_timestamp) : 'not scored') +
      '</span></div>';

    if (!ev.scored) {
      html += callout(3, 'This event cannot be scored', '<b>' + esc(ev.reason) + '</b>');
      if (ev.illustrative_simulation) {
        html += '<p class="fineprint">Illustrative forward simulation only — there is ' +
                'no ground truth to compare against.</p>';
      }
      html += '</section>';
      return;
    }

    const d = ev.scope_diagnosis || {};
    if (d.interpretation) {
      html += callout(3, 'Scope diagnosis',
        '<b>' + num(d.in_fluvial_corridor_pct, 1) + '%</b> of the observed water lies ' +
        'within the river corridor, and <b>' + num(d.pct_on_built_up, 1) + '%</b> of it ' +
        'is on built-up land.<br><br>' + esc(d.interpretation));
    }
    html += '<h4 class="chart-title">A · FULL AOI — ALL OBSERVED WATER (FLUVIAL + PLUVIAL)</h4>' +
            scoreTable(ev.scores || {});
    if (ev.scores_pluvial_domain) {
      html += '<h4 class="chart-title" style="margin-top:var(--s5)">' +
              'B · PLUVIAL DOMAIN ONLY — RIVER CORRIDOR EXCLUDED</h4>' +
              scoreTable(ev.scores_pluvial_domain);
    }
    if (ev.ml && ev.ml.caveat) {
      html += callout(3, 'ML correction layer', esc(ev.ml.caveat) +
        '<br><br>Out-of-fold CSI <b>' + num(ev.ml.out_of_fold_csi, 4) + '</b> · ' +
        'training observations: <b>' + num(ev.ml.n_training_observations) + '</b>.');
    }
    html += '</section>';
  });

  if (v.sensitivity) {
    const s = v.sensitivity;
    html += '<section class="panel"><div class="panel-head">' +
      '<h3 class="panel-title">Rainfall sensitivity of the back-test</h3>' +
      '<span class="eyebrow">is the low score a rainfall artefact?</span></div>' +
      callout(3, 'Verdict', '<b>' + esc(s.verdict) + '</b>') +
      '<div class="tbl-wrap"><table class="tbl"><thead><tr>' +
      '<th class="n">Rain 24h mm</th><th class="n">Antecedent mm</th>' +
      '<th class="n">Runoff mm</th><th class="n">Pred km²</th>' +
      '<th class="n">Full CSI</th><th class="n">Full POD</th>' +
      '<th class="n">Pluvial CSI</th></tr></thead><tbody>' +
      (s.sweep || []).map(r =>
        '<tr><td class="n">' + num(r.rain_24h_mm, 1) + '</td><td class="n">' +
        num(r.antecedent_5day_mm, 1) + '</td><td class="n">' + num(r.runoff_mm, 2) +
        '</td><td class="n">' + num(r.pred_km2, 3) + '</td><td class="n">' +
        num(r.full_csi, 4) + '</td><td class="n">' + num(r.full_pod, 4) +
        '</td><td class="n">' + num(r.pluvial_csi, 4) + '</td></tr>').join('') +
      '</tbody></table></div></section>';
  }
  host.innerHTML = html;
}

/* =========================================================================
   PROVENANCE
   ========================================================================= */
const PROV_SECTIONS = [
  ['real_observed', 'Real, observed data', '#i-check', null],
  ['synthetic_stand_ins', 'Synthetic stand-ins', '#i-alert', 1],
  ['unvalidated_proxies', 'Unvalidated proxies', '#i-alert', 3],
  ['substituted_for_mrsac_internal', 'Substituted for MRSAC-internal data', '#i-layers', null],
  ['not_available_at_all', 'Not available at all', '#i-flag', 3]
];

async function loadProvenance() {
  const host = $('#prov-body');
  let p;
  try { p = await getJSON('/provenance'); clearApiError(); }
  catch (e) { emptyState(host, 'Could not load provenance (' + e.message + ').');
              showApiError(e.message); return; }

  let html = p.disclaimer ? callout(3, 'Disclaimer', '<b>' + esc(p.disclaimer) + '</b>') : '';
  PROV_SECTIONS.forEach(([key, title, ic, sev]) => {
    const obj = p[key];
    if (!obj) return;
    const rows = Object.keys(obj).map(k => {
      const swatch = sev !== null
        ? '<span class="sev-swatch" style="background:' + STATUS[sev].hex +
          ';display:inline-block;margin-right:7px;vertical-align:middle"></span>' : '';
      return '<tr><td style="white-space:nowrap">' + swatch +
        esc(k.replace(/_/g, ' ')) + '</td><td>' + esc(obj[k]) + '</td></tr>';
    }).join('');
    html += '<section class="panel"><div class="panel-head">' +
      '<h3 class="panel-title">' + icon(ic) + ' ' + esc(title) + '</h3>' +
      '<span class="eyebrow">' + Object.keys(obj).length + ' entries</span></div>' +
      '<div class="tbl-wrap"><table class="tbl"><tbody>' + rows + '</tbody></table></div>' +
      '</section>';
  });
  host.innerHTML = html;
}

/* ------------------------------------------------------------------ boot */
const LOADERS = {
  overview: loadOverview,
  rainfall: loadRainfall,
  reservoir: loadReservoir,
  landslide: loadLandslide,
  validation: loadValidation,
  provenance: loadProvenance
};

async function boot() {
  initTheme();

  // Event list comes from the API — never a hardcoded event name.
  try {
    const ev = await getJSON('/events');
    state.events = ev;
    const names = Object.keys(ev);
    const sel = $('#event-select');
    sel.innerHTML = names.map(n =>
      '<option value="' + esc(n) + '">' + esc(ev[n].label || n) + '</option>').join('');
    // Default to an event that actually has a nowcast, if one does.
    const withNowcast = names.filter(n => ev[n].nowcast_available);
    state.event = (withNowcast.length ? withNowcast[withNowcast.length - 1]
                                      : names[names.length - 1]);
    sel.value = state.event;
    sel.addEventListener('change', () => {
      state.event = sel.value;
      state.nowcast = null;
      state.rasterCache = {};
      state.lead = 0;
      route();
    });
    clearApiError();
  } catch (e) {
    showApiError(e.message);
    $('#event-select').innerHTML = '<option>unavailable</option>';
    return;
  }

  ['lyr-flood', 'lyr-stations', 'lyr-basemap'].forEach(function (id) {
    const el = $('#' + id);
    if (!el) return;
    el.addEventListener('change', function () {
      if (id === 'lyr-basemap') { setTiles(); }
      else { drawMap(); loadStationMarkers(); }
    });
  });

  window.addEventListener('hashchange', route);
  route();
}

document.addEventListener('DOMContentLoaded', boot);

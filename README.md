# Kolhapur Pluvial-Flood Nowcasting Digital Twin — Phase 1

Implementation of the MRSAC internship report *"Pluvial-Flood Nowcasting
Digital-Twin Module for Kolhapur City"*. The code follows the report's
seven-layer architecture (Report §4) and its dashboard design (§8).

> **PROTOTYPE FOR INTERNAL MRSAC EVALUATION — NOT FOR PUBLIC EMERGENCY USE.**
> It is not a substitute for the state's official warning systems.

---

## For a reviewer with five minutes

**What this is.** A working Phase-1 implementation of the MRSAC internship
report's pluvial-flood nowcasting digital twin for Kolhapur city — all seven
architectural layers, running end to end on real, open, keyless data.

**The one honest result.** The pipeline works; **the flood model's measured
skill is low, and the ML correction layer makes it worse.** Those are the real
back-tested numbers, not tuned ones. Three diagnosed reasons, each evidenced
rather than asserted: a scope/observability mismatch (the only obtainable
ground truth measures *fluvial* flooding, which this pluvial module is scoped
to exclude), a rainfall-sensitivity sweep proving the score is not an artefact
of synthetic timing, and far thinner data than the report assumed — **one**
usable SAR observation in total. Two further modules (reservoir release,
landslide susceptibility) are built as **explicitly labelled unvalidated
proxies**, because neither has ground truth here either.

**Two commands to see it working:**

```bash
pytest tests/ -q                                                 # 95 tests
streamlit run src/mrsac_twin/layer6_dashboard/streamlit_app.py   # the dashboard
```

The dashboard opens on the Overview page, which states the low skill score in
red at the top — that is deliberate, not an oversight.

**Where to look next.** *Headline result* (below) has the numbers and the three
findings. *Data availability* records what was verified against the live
Copernicus catalogue rather than assumed. *What is real vs. what is a stand-in*
is the provenance table. *Known caveats* at the very bottom is the list to read
before quoting anything from this project.

An honestly-reported negative result with a diagnosed cause is the deliverable
here. Report §9.5 asks for exactly that.

---

## Read this first: the headline result

The pipeline runs end to end on **real, open, freely-available data** and
produces a working nowcast, API and dashboard.

**Its measured forecast skill against the one obtainable ground truth is very
low, and the ML correction layer makes it worse.** Those are the real numbers,
reproducible with `python scripts/06_validate.py`. Nothing here is tuned to
look good.

| Model | CSI / IoU | POD | FAR |
|---|---|---|---|
| Baseline: assume no flood | 0.0000 | 0.000 | — |
| Baseline: runoff threshold ≥10 mm | **0.1083** | 0.276 | 0.849 |
| Baseline: HAND ≤ 1 m (static terrain, no rainfall) | 0.0318 | 0.833 | 0.968 |
| Physics (SCS-CN + CA routing) | 0.0039 | 0.006 | 0.990 |
| Physics + ConvLSTM correction (spatial CV) | 0.0008 | 0.004 | 0.999 |

Against Report §9.2's three success criteria:

| Criterion | Verdict |
|---|---|
| (a) pipeline runs end-to-end on real data | **Met** |
| (b) beats a naive baseline | **Not met** — the naive runoff-threshold baseline wins |
| (c) ML correction improves on physics alone | **Not met** — it degrades it |

**Why this is still a useful result, and how to present it.** The investigation
of *why* skill is low produced three findings that are themselves the
deliverable, and each is evidenced, not asserted:

1. **Scope/observability mismatch.** 62.6 % of the SAR-observed water lies
   within 90 m of permanent water, and **0.0 %** of it is on built-up land. The
   observed flood is *fluvial* — the Panchganga spreading onto floodplain
   cropland — which Report §2.1 explicitly places **out of scope**. The model
   predicts *pluvial* urban ponding (34 % of its prediction is on built-up
   land), which is precisely what Sentinel-1 is worst at detecting, because
   flooded buildings produce double-bounce brightening rather than dark water.
   **The model and the only obtainable ground truth are measuring different
   phenomena.**
2. **The result is not a rainfall artefact.** `scripts/07_sensitivity.py`
   sweeps the rainfall input across its whole plausible range. The best CSI
   achievable under *any* rainfall input is **0.0341**, versus **0.0318** for a
   static terrain baseline that uses no rainfall at all. Whatever skill exists
   comes from terrain, not from rainfall or routing.
3. **The data is thinner than the report assumed.** Report §11 anticipates two
   training events. In reality there is **one usable SAR observation, total**
   (see below). A ConvLSTM fitted to a single spatial pattern cannot generalise,
   and measurably does not.

An honestly-reported negative result with a diagnosed cause is a legitimate
Phase-1 proof-of-concept outcome, and Report §9.5 asks for exactly this
("Report the comparison honestly, including where the model does poorly").

---

## Phase-1b additions: two advisory modules (both unvalidated)

Two decision-support modules were added alongside the flood nowcast. **Neither
is validated, neither carries a skill score, and neither can be scored with the
data in this pipeline** — for the same reason the 2019 flood event cannot be
scored: the ground truth does not exist here.

| Module | What it answers | Status |
|---|---|---|
| **Reservoir release advisory** (`layer4_model/reservoir.py`) | Given the nowcast, roughly how much should Radhanagari Dam release now, and should the gates stay shut? | **Illustration of the rule, not an operational system.** No MKVDC/WRD telemetry exists here |
| **Landslide susceptibility proxy** (`layer3_features/landslide_susceptibility.py`) | Which areas are at elevated rainfall-triggered landslide risk right now? | **Unvalidated heuristic proxy, not a slope-stability model.** No GSI inventory, no InSAR |

Two structural findings emerged while building them, and both are more useful
than the modules themselves:

1. **Radhanagari Dam is ~45 km outside the modelled AOI.** Its catchment is not
   in the 120 km² grid at all, so no per-cell runoff exists for it. Inflow is
   therefore estimated by applying the *real observed IMD rainfall* to a
   *configured* catchment area through hydro.py's existing SCS-CN method — the
   rainfall is real, the catchment geometry is a config figure. This is not
   fixable by better code; it needs either a larger domain or real telemetry.
2. **This AOI contains essentially no landslide terrain.** Measured from the
   project's own SRTM DEM: median slope 1.87°, maximum **17.73°**, and **zero**
   cells at or above 20°. Shallow-landslide thresholds start near 20–25°, so the
   proxy correctly reports near-zero high susceptibility no matter how hard it
   rains. Kolhapur city is floodplain; the district's real landslide risk sits in
   the Western Ghats ~40 km west, outside this grid. The AOI was drawn for
   flooding, and it shows.

Both modules were built the way the rest of this repo handles missing data: the
mechanism, the API contract, the UI and the tests are real and exercised; every
stand-in input is named individually in the output (`synthetic_inputs`); and
nothing claims a confidence it has not earned.

---

## Data availability: what was verified, not assumed

Everything below was checked against the live Copernicus catalogue during the
build.

| Finding | Consequence |
|---|---|
| **No Sentinel-1 exists over Kolhapur during the 2019 monsoon.** No GRD, no SLC, Jun–Sep 2019. Earliest 2019 GRD is **2019-10-07**, two months after the flood. | **The 2019 event cannot be validated at all.** It is simulated forward for illustration and never scored. |
| The only S1 pass between 18–31 Jul 2021 is **2021-07-22 06:25 IST**. | Only **one** ground-truth observation exists, and it falls **two days before** the 24 Jul rainfall peak. The model is scored *at that instant*, not at the peak. |
| No Sentinel-2 scene during the 2021 flood has usable clear cover (2.8 % clear on 3 Jul; the 2019 flood-window scene is 5.5 % clear). | Confirms Report §11's monsoon-cloud limitation **by measurement**. Optical is unusable when it matters; SAR carries the signal. |
| IMD's 0.25° grid puts the whole AOI in **one** cell. | IMD gives a basin-scale *daily* constraint, not the sub-km sub-hourly field a pluvial nowcast needs. This is the gap RTDAS fills. |

---

## What is real vs. what is a stand-in

Also served live at `GET /provenance`, so the distinction travels with the data.

### Real, observed data
| Layer | Source | Notes |
|---|---|---|
| DEM | SRTM 1-arcsec (30 m) | via the keyless AWS Terrain Tiles open mirror |
| Land cover | **ESA WorldCover 10 m v200 (2021)** | validated product; 37 % cropland, 29 % built-up |
| Rainfall (daily) | **IMD Pune 0.25° gridded** | the report's named source; real totals |
| Sentinel-1 | **RTC gamma0, terrain-corrected** | 6 same-orbit scenes, Jun–Aug 2021 |
| Sentinel-2 | L2A surface reflectance | 5 scenes; mostly cloud-blocked |
| Flood ground truth | Sentinel-1 pre/post differencing | 2021 only |
| Slope driving the landslide proxy | SRTM 30 m, via the project DEM | real terrain; the *interpretation* of it is a proxy |
| Rainfall driving the reservoir inflow estimate | IMD 0.25° gridded daily | real totals, fed through hydro.py's SCS-CN |

### Synthetic stand-ins — clearly flagged everywhere they surface
| Item | Why | Impact |
|---|---|---|
| **RTDAS station feed** | MRSAC's 249-station network is internal and was not available | Station IDs are prefixed `SYN-`, every record carries `synthetic=True` |
| **Sub-daily rainfall timing** | IMD publishes only daily totals | Daily totals are preserved **exactly** (asserted by test); only the within-day *shape* is invented |
| **River stage** | No observed Panchganga series was obtainable | A conceptual linear-reservoir proxy. **Not a gauge reading, not a WRD datum, not calibrated.** Used only to demonstrate the alerting mechanism |
| **Reservoir storage / inflow / outflow** | No MKVDC/WRD telemetry — the access gap this README already records | Storage is a seasonal rule-curve target, not a reading. Capacity, catchment area, max outflow and downstream safe conveyance are **unverified config estimates** (`reservoirs.verified: false`). Named individually in each advisory's `synthetic_inputs` |

### Substituted for MRSAC-internal data
`SRTM 30 m` stands in for MRSAC's DEM/UAV terrain; `ESA WorldCover` stands in for
MRSAC's LULC. Both are drop-in replaceable — see *Moving to MRSAC data* below.

---

## Where the implementation is simplified vs. the report

Each is documented in the module that implements it.

| Report specifies | Built here | Where |
|---|---|---|
| **HEC-RAS 2D / LISFLOOD-FP** shallow-water solver | SCS Curve Number runoff + cellular-automaton fill-and-spill routing | `layer4_model/hydro.py` |
| ESA SNAP SAR preprocessing chain | Pre-processed **RTC gamma0** (the finished output of that chain, from a documented processor) | `layer1_sources/mpc.py` |
| ConvLSTM trained on 2019 **and** 2021 | ConvLSTM residual correction fitted to **one** observed extent, scored by spatial block cross-validation | `layer4_model/ml_correction.py` |
| Live IEMS integration | Documented REST/JSON API designed for it | `layer5_api/app.py` |
| Landslide / cross-hazard modules | Now built as **unvalidated proxies**, not fully modelled — see the two rows below | `layer3_features/landslide_susceptibility.py`, `layer4_model/reservoir.py` |
| InSAR + GSI-inventory landslide model (Report §13) | Heuristic index overlay of slope × land cover × rainfall. **No factor of safety, no cohesion, no pore pressure, no soil depth.** Not scoreable — no inventory exists here | `layer3_features/landslide_susceptibility.py` |
| Reservoir operation with live MKVDC telemetry | Rule-based release **illustration** driven by observed rainfall over a *configured* catchment. The dam sits ~45 km **outside** the modelled AOI | `layer4_model/reservoir.py` |

**No momentum, no structures, no storm drains, no upstream river routing.** The
hydraulic model cannot represent culverts, bunds, the Rajaram Bandhara weir, or
the urban drainage network — all of which strongly control real urban pluvial
flooding.

---

## Setup

Requires **Python 3.12**. (Python 3.15 has no wheels for `rasterio`/`torch`.)

```bash
cd D:\MRSAC
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Credentials — none are required
The whole pipeline runs with **no accounts at all**. Every source used is
keyless.

`.env` is optional, for two things:

```ini
# Optional. Only needed to download raw Level-1 GRD from the Copernicus Data
# Space Ecosystem (the report's named source). Free: https://dataspace.copernicus.eu/
CDSE_USERNAME=your.email@example.com
CDSE_PASSWORD=your-password

# Optional. For the canonical, citable SRTMGL1 product instead of the AWS mirror.
# Free: https://portal.opentopography.org/myopentopo
OPENTOPOGRAPHY_API_KEY=
```

CDSE **catalogue search works without an account** — only downloading imagery
needs one, and the pipeline does not depend on that path.

---

## Running the pipeline

```bash
python scripts/01_ingest.py        # Layer 1-2: fetch + align to the common grid
python scripts/03_features.py      # Layer 3: terrain, land cover, water, ground truth
python scripts/06_validate.py      # Layer 4: back-test with real skill metrics
python scripts/07_sensitivity.py   # is the low score a rainfall artefact? (no)
python scripts/05_nowcast.py       # Layer 5: one nowcast cycle + alerts
python scripts/08_advisories.py    # Layer 3-4: reservoir + landslide advisories
python scripts/run_api.py          # Layer 5: REST API on :8000
streamlit run src/mrsac_twin/layer6_dashboard/streamlit_app.py   # Layer 6
pytest tests/ -q                   # 95 tests
ruff check src/ scripts/ tests/    # linter; must come back clean
```

Stage 1 takes a few minutes (only the ~120 km² AOI window of each scene is
transferred, not whole 1.7 GB products). Everything after it runs in seconds.

### Stage reference

| Stage | Report layer | Produces |
|---|---|---|
| `01_ingest.py` | 1–2 | Aligned GeoTIFFs, rainfall CSVs, `ingest_manifest.json` |
| `03_features.py` | 3 | Terrain/LULC/water stack, **`flood_truth.tif`**, `features_summary.json` |
| `05_nowcast.py` | 4–5 | Depth rasters per lead time, KPIs, alerts, `nowcast.json` |
| `06_validate.py` | 4 | `validation_report.json` — the real skill scores |
| `07_sensitivity.py` | — | `sensitivity_report.json` |
| `08_advisories.py` | 3–4 | `reservoir_advisory.json`, `landslide_summary.json`, `landslide_susceptibility.tif` — **both unvalidated advisories** |
| `run_api.py` | 5 | REST/JSON API |
| `streamlit_app.py` | 6 | Control-room dashboard |

### API endpoints
`/health` · `/events` · `/nowcast/{event}` · `/nowcast/{event}/raster?lead_h=6`
· `/alerts/{event}` · `/stations/{event}` · `/validation` · `/provenance`
· `/reservoir/{event}` · `/landslide/{event}` · `/landslide/{event}/raster`

Every endpoint carries an OpenAPI summary, tag and documented error responses,
so `http://127.0.0.1:8000/docs` reads as a complete reference. Endpoints are
grouped as **service**, **nowcast**, **advisories** and **evidence**; the
`evidence` group (`/validation`, `/provenance`) is the one to read first.

Error contract: an unknown event returns **404** naming the events that do
exist; an out-of-range query parameter returns **422**, never a 500. Both are
covered by `tests/test_api.py`.

The two advisory endpoints return `validated: false` and a `headline_caveat`
in every response, so a consumer cannot mistake either for an operational
product.

---

## Two clients, one API

There are two front ends over the same FastAPI backend. Both read the same
endpoints and show the same numbers; neither holds data of its own.

| Client | Command | Notes |
|---|---|---|
| **Streamlit dashboard** | `streamlit run src/mrsac_twin/layer6_dashboard/streamlit_app.py` | The proven original. Unchanged. |
| **Custom web client** | already served at **http://127.0.0.1:8000/ui** once `run_api.py` is up | Hand-built HTML/CSS/JS — no framework, no build step. Mounted as static files on the API's own port, so there is no second process and no CORS. |

The web client lives in `src/mrsac_twin/layer6_dashboard/web/`
(`index.html` · `styles.css` · `app.js`) and adds a light/dark toggle
persisted in `localStorage`. Its palette is **inherited verbatim from
`theme.py`**, not reinvented: the same validated `#2a78d6` / `#eb6834` data
pair, the same depth ramp, the same four-step severity scale. Both data
colours were re-measured against the dark surface `#16191d` and clear the 3:1
floor unchanged (3.99:1 and 5.51:1), so the identical hex values are used in
both themes — a colour means the same thing whichever way the toggle is set.

Every honesty label carries across at equal prominence: the low-skill CSI
notice, `validated: false`, `advisory_only`, each advisory's
`headline_caveat`, the landslide terrain finding, and the
`synthetic_inputs` / `real_inputs` lists rendered as two visible columns
rather than hidden in a tooltip. Screenshots of every page in both themes:
[`docs/screenshots/web/`](docs/screenshots/web/).

## Dashboard design

The Layer-6 dashboard is a flat, minimalist interface with **no gradients
anywhere** — hairline 1 px rules instead of shadows, a strict 8 px spacing
scale, and typographic hierarchy doing the work decoration usually does. The
design system lives in `src/mrsac_twin/layer6_dashboard/theme.py`; the base
Streamlit theme is `.streamlit/config.toml`.

Screenshots: [`docs/screenshots/`](docs/screenshots/)

**Colour is split into two palettes that never mix.**

*Data colours* — exactly two, validated together against a white surface with
the palette validator: blue `#2a78d6` (water/river) and orange `#eb6834`
(rainfall). All-pairs CVD separation ΔE 24.7, normal-vision ΔE 33.6, both above
3:1 contrast — clear of the ΔE 8 / 15 floors.

*Status colours* — the fixed four-step severity scale required by Report §8.2,
reserved for severity and nothing else. It deliberately does **not** pass a
categorical colour check: good-vs-critical is green-vs-red, ΔE 4.1 under
deuteranopia. That is inherent to a severity ramp, not a fixable defect, so the
mitigation the report already specifies is enforced in code — every status
renders as **swatch + icon + text label**, and because two of the four steps sit
below 3:1 on white, status colours are used only as swatches and rules, never as
text colour. The same four hex values are served by the API (`layer5_api/alerts.py`)
and the UI, so a severity colour means the same thing in the payload and on screen.

**One deliberate departure from Figure 3.** The mockup overlays rainfall and
river stage on a single chart with two y-axes. The implementation draws them as
**stacked small multiples sharing one x-axis** instead. Two measures on two
arbitrary scales invite false readings of where the lines cross; §8.1's actual
requirement — the series "together on one view, with a clear 'now' marker
separating observed history from forecast" — is met by shared-axis panels with a
single NOW rule through all three, without the distortion.

**The depth legend is data-driven.** It reports the actual area in each depth
class at the selected lead time and prints "none" for an empty class, because a
swatch for a class containing no cells implies water that is not there. At the
2021 peak the `> 1.5 m` class is genuinely empty and the legend says so.

## Code quality

`ruff check src/ scripts/ tests/` comes back clean. `ruff.toml` selects a broad
rule set and every disabled rule carries a written reason — so a clean run means
"nothing is wrong", not "we agreed to ignore 186 findings". Two disables are
worth knowing about: `B905` (adding `strict=` to `zip()` would introduce a new
exception path, one of them inside the frozen `hydro.py`) and `UP032` (the
codebase uses `str.format()` consistently and converting ~106 call sites would
be churn).

The five modules that carry computed results — `hydro.py`, `ml_correction.py`,
`metrics.py`, `reservoir.py`, `landslide_susceptibility.py` — are treated as
frozen and are excluded from cosmetic fixes rather than edited.

Every stage declares its inputs through `common/inputs.py`, so running a stage
out of order gives a clear message naming the command that produces what is
missing, and exits **2**, instead of a raw `FileNotFoundError`. An unexpected
exception still produces a full traceback — that one *is* information.

## Verification performed

Not just "it ran" — each of these was checked against evidence:

- **Terrain ↔ SAR cross-check.** SRTM and Sentinel-1 share no input data, yet
  SAR-detected water sits at HAND 0.0 m (AOI median 5.0 m) and TWI 11.5 (AOI
  7.5). Independent agreement that both chains work.
- **Physical plausibility.** SRTM elevations 528.7–664.6 m (correct for
  Kolhapur); gamma0 median −6.5 dB; flow accumulation 55.2 km²; SCS runoff
  coefficient 0.06 (dry) → 0.75 (saturated).
- **IMD corroborates the historical record.** 2019: 545 mm antecedent 30-day
  rain + 76.6 mm peak. 2021: 127.5 mm on 24 Jul — the documented peak date.
- **Two real bugs found, fixed, and locked behind regression tests** (below).
- **Dashboard executed, not just launched.** All four pages run under
  Streamlit's `AppTest` with zero exceptions.
- **Regression tests verified to fail against the buggy code** — an untested
  regression test proves nothing.

### Bugs found during the build

1. **Flat-plateau flow routing.** A morphological depression fill produces
   perfectly level plateaus, on which D8 has no downslope neighbour and flow
   accumulation dies. Max accumulation was **327 cells (0.29 km²)** over a
   120 km² catchment — physically impossible. Replaced with **priority-flood +
   epsilon** (Barnes et al. 2014); accumulation rose to **61,340 cells
   (55.2 km²)**.
2. **Router divergence.** The routing scheme sent `0.5 × routing_fraction ×
   head-drop` to each of eight neighbours, totalling `1.0 × drop` — past
   equilibrium, so it oscillated with amplification > 1 and reached depths of
   **5×10¹⁵³ m**. It **conserved mass perfectly throughout**, so a mass-balance
   check does not detect it. Replaced with a provably non-overshooting scheme
   (`drop / (k+1)` per lower neighbour) plus an open boundary.

3. **Landslide proxy fired on dry days.** The first combination rule added the
   rainfall trigger to the weighted slope class and clipped to the terrain
   ceiling. For any land cover with weight 1.0 the clip always bound, so
   susceptibility sat at the terrain ceiling **even at zero rainfall** — on the
   real Kolhapur DEM that was 21 cells of elevated susceptibility on a
   completely dry day, and *High* on steep bare slopes. A rainfall-triggered
   advisory that fires without rain is indefensible. The trigger is now
   multiplicative (`TRIGGER_FACTOR`), so dry weather de-rates instead of passing
   through; dry days now yield zero elevated cells. Regression test verified to
   fail against the old rule.

Also recorded as a negative result: **Otsu thresholding was tested and
rejected.** It returns ≈ −10 dB because open water is only ~2 % of this AOI, so
it splits two classes of *land* rather than land from water. A fixed −16 dB
threshold is used instead, and the Otsu values are logged in
`features_summary.json` rather than quietly discarded.

---

## Moving toward the full multi-hazard vision (Report §13)

**Immediate, and most valuable:**

1. **Get RTDAS access.** This is the single biggest limitation. It replaces the
   synthetic station feed *and* the invented sub-daily rainfall timing with real
   15–30-minute observations. Replace `layer1_sources/rtdas_stub.py` with an API
   client returning the same schema — nothing downstream changes.
2. **Get MRSAC's DEM/LULC.** Drop a raster at `data/raw/dem/manual_dem.tif` or
   `data/raw/lulc/manual_lulc.tif` and it takes priority automatically. A
   UAV/LiDAR DEM would matter enormously: SRTM 30 m cannot resolve streets, and
   urban pluvial flooding happens *in* streets.
3. **Resolve the validation problem.** This is the real blocker on measuring
   skill, and there are three routes: request **Copernicus EMS rapid-mapping**
   products for the 2019/2021 activations; use **municipal flood records** and
   insurance/relief claims as point ground truth (these capture urban flooding
   SAR cannot see); or add **commercial/high-revisit SAR** so an observation
   exists at the flood peak rather than two days before it.
4. **Model fluvial flooding too, or stop validating against it.** The scope
   diagnosis shows most observable water is river-driven. Either add river
   routing (needs MKVDC/WRD reservoir-release data) or restrict validation to
   the pluvial domain, as `06_validate.py` now does in table B.

**Phase 2 (Report §4, Layer 7) — status after Phase-1b:**

Two of these are no longer empty slots. Both are now **built as explicitly
unvalidated proxies**, which means the mechanism, the API contract and the UI
exist and are tested, and only the data is missing. That is a genuinely smaller
gap than "not started" — but it is emphatically not the same as "done".

- **Landslide module — built as a proxy, not modelled.**
  *What exists:* `layer3_features/landslide_susceptibility.py`, a heuristic
  slope × land-cover × rainfall index overlay, on the project grid, with an API
  endpoint, a map layer and 12 tests.
  *What it is not:* any kind of slope-stability model.
  *What would make it real:* (1) the **GSI Bhukosh landslide inventory** for the
  Kolhapur/Ghats region — this is the blocker, because without an inventory
  there is nothing to calibrate weights against and nothing to score; (2)
  **InSAR deformation time series** (ASF DAAC holds the Sentinel-1 SLCs, and
  unlike the 2019 GRD gap the SLCs for recent years do exist) to add the
  deformation signal Report §13 specifies; (3) **extending the AOI westward into
  the Western Ghats**, without which the layer has almost nothing to detect.
  All three are needed. Any one alone produces a prettier map with the same
  validity.

- **Reservoir advisory — built as a rule, not operated.**
  *What exists:* `layer4_model/reservoir.py`, an explainable rule curve with a
  storage-pressure trigger, a downstream safe-conveyance cap, a physical outflow
  cap, a flood-state veto and mass balance, with an API endpoint, a dashboard
  page and 11 tests.
  *What it is not:* connected to anything real.
  *What would make it real:* **MKVDC / WRD reservoir telemetry** — live storage,
  measured inflow, gate-outflow records — plus the **official dam design figures**
  to replace the unverified estimates in `config/kolhapur.yaml`
  (`reservoirs.verified: false`), plus the **downstream channel rating curve** so
  the safe-conveyance figure stops being an estimate. An **observed release
  series** would additionally make the advisory scoreable for the first time.

- **Cross-hazard coupling** — still genuinely absent. It needs a *real* landslide
  module (not this proxy) plus reservoir-release data, and it also needs the
  river routing this project does not have.

- **IEMS integration** — the Layer-5 API exists for this and now carries the two
  advisory endpoints alongside the nowcast ones; what is missing remains
  institutional, not technical: data-sharing agreements across MRSAC, MKVDC/WRD,
  IMD and GSI.

**Replace the physics core.** Swapping the simplified router for a real
LISFLOOD-FP or HEC-RAS 2D run requires only that `hydro.simulate()` keep its
signature. Given finding (1) above, however, better ground truth will improve
measured skill more than a better solver will.

---

## Repository layout

```
config/kolhapur.yaml           single source of truth: AOI, grid, thresholds, events
src/mrsac_twin/
  common/                      config, analysis grid, raster I/O, logging,
                               input preconditions
  layer1_sources/              cdse · mpc · srtm_dem · imd_rainfall · rtdas_stub
  layer2_preprocess/           intentionally empty — its __init__.py documents
                               where each of the report's Layer-2 boxes ended up
  layer3_features/             terrain · water · lulc · landslide_susceptibility
  layer4_model/                hydro · ml_correction · metrics · reservoir
  layer5_api/                  app (FastAPI) · alerts
  layer6_dashboard/            streamlit_app · theme
scripts/                       01_ingest → 08_advisories, run_api
tests/                         95 tests across four suites:
                                 test_pipeline    24  flood pipeline (2 verified
                                                      regression tests)
                                 test_advisories  23  reservoir + landslide
                                                      (1 verified regression test)
                                 test_robustness  22  failure paths, malformed
                                                      config, honesty flags
                                 test_api         26  endpoint contract, 404/422,
                                                      OpenAPI completeness
ruff.toml                      linter config; every disabled rule has a written reason
.streamlit/config.toml         flat light theme for the dashboard
data/raw · interim · processed gitignored; regenerated by the pipeline
```

`config/kolhapur.yaml` holds every threshold, path and event window. No bounding
box, threshold or file path is hard-coded anywhere else.

---

## Known caveats to state in any presentation

- Back-tested skill is **low**; the ML layer currently **degrades** performance.
- The ML layer is fitted to **one** observed flood extent. Spatial
  cross-validation measures generalisation *across space within one storm*, not
  across storms. Never describe it as "validated on the 2019 and 2021 events".
- River stage, sub-daily rainfall timing and all station readings are
  **synthetic**.
- The river-stage warning level (43.0 m) is taken from the report's Figure 3
  mockup and is **unverified** against the official WRD gauge datum — published
  Panchganga levels are normally quoted in feet on a local datum.
- SRTM is a ~2000-vintage *surface* model including buildings and canopy;
  absolute depths are indicative, not survey-grade.
- The 2019 event is **unvalidated and unscorable**.
- The **reservoir release advisory is an illustration, not an operational
  system.** There is no MKVDC/WRD telemetry, so storage is a rule-curve target
  rather than a reading, and capacity/catchment/outflow figures are unverified
  estimates. It produces **no skill score**, because no observed release series
  exists to score against. Never describe it as validated, and never quote a
  release figure as operational advice.
- **Radhanagari Dam is ~45 km outside the modelled AOI.** Its catchment is not
  in the grid, so inflow is *estimated from AOI rainfall applied to a configured
  catchment area* — not routed from this project's DEM.
- **There is no downstream hydraulic routing.** The rule that a release must not
  worsen downstream flooding is enforced as a *constraint* (a hard cap plus a
  veto at Warning), not as a simulation of what the release would actually do.
- The **landslide layer is an unvalidated proxy, not a slope-stability model.**
  No factor of safety, cohesion, soil depth or pore pressure; it is a heuristic
  index overlay. It carries **no skill score** and cannot be scored without the
  GSI Bhukosh inventory.
- **This AOI has essentially no landslide terrain** — measured maximum slope
  **17.7°**, and **zero** cells at or above 20°. Near-zero susceptibility over
  Kolhapur city is the *correct* result; the district's real landslide risk is
  in the Western Ghats ~40 km west, outside this grid. Do not present the
  landslide layer as evidence that Kolhapur city is landslide-safe on the
  strength of a model — it is evidence that the AOI was drawn for flooding.

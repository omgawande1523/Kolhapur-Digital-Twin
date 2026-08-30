"""Water-extent features -- Report Section 4, Layer 3 ("Water-extent features:
NDWI (optical) + SAR backscatter change -> flood mask").

Two independent ways of seeing water, with very different strengths:

* **Optical / NDWI** (Sentinel-2). Sharp and easy to interpret, but useless
  under cloud -- which, during a monsoon flood, is most of the time. Measured
  for this AOI: the only Sentinel-2 scene inside the 2019 flood window is 5.5%
  clear, and NO usable scene exists during the 2021 flood at all.
* **SAR backscatter** (Sentinel-1). Sees through cloud. Open water is
  specular -- it reflects radar away from the sensor -- so it appears very dark.
  This is what actually carries the flood signal here.

The flood mask produced by :func:`sar_flood_mask` is the **ground truth** used by
the Section 9 back-test, so its assumptions are the ones most worth scrutinising:

  1. Open water is dark. TRUE for standing water in streets and fields.
     NOT true for flooded vegetation or flooded built-up areas, where
     double-bounce off vertical structures can make backscatter *increase*.
     This method therefore under-detects urban and vegetated flooding, which
     biases the validation ground truth low.
  2. Radar shadow behind steep terrain is also dark and can be mistaken for
     water. Mitigated by requiring a CHANGE from the pre-event scene: shadow is
     static across passes on the same orbit, so differencing removes it.
  3. Smooth dry surfaces (tarmac, bare hardpan) are dark too. Same mitigation.

Requiring change against a same-orbit reference is what makes 2 and 3 tractable,
and it is why ``01_ingest.py`` deliberately keeps a single relative orbit.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from ..common.logging_utils import get_logger

log = get_logger("layer3.water")


# ---------------------------------------------------------------------------
# Optical
# ---------------------------------------------------------------------------
def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """McFeeters NDWI = (Green - NIR) / (Green + NIR). Water is positive."""
    denom = green + nir
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (green - nir) / denom
    out[~np.isfinite(out)] = np.nan
    return out.astype("float32")


def s2_cloud_mask(scl: np.ndarray) -> np.ndarray:
    """Usable-pixel mask from the Sentinel-2 L2A scene classification layer.

    SCL codes kept: 4 vegetation, 5 bare soil, 6 water, 7 unclassified,
    11 snow/ice. Everything else (cloud of all kinds, shadow, saturated,
    no-data) is rejected.
    """
    return np.isin(scl, [4, 5, 6, 7, 11])


# ---------------------------------------------------------------------------
# SAR
# ---------------------------------------------------------------------------
def otsu_water_threshold(db: np.ndarray, search_range: tuple[float, float] = (-25.0, -5.0)) -> float:
    """Derive an open-water dB threshold from the image itself (Otsu).

    A fixed threshold transfers badly between sensors, processors and seasons.
    Otsu finds the split that best separates the histogram into two classes.
    It is only meaningful when water actually occupies a reasonable share of the
    scene, so the search is restricted to the plausible water/land dB range and
    the caller should sanity-check the returned value.
    """
    vals = db[np.isfinite(db)]
    vals = vals[(vals > search_range[0]) & (vals < search_range[1])]
    if vals.size < 1000:
        raise ValueError("Too few valid pixels in the search range for Otsu")
    return float(threshold_otsu(vals))


def _clean_mask(mask: np.ndarray, min_size_cells: int = 5) -> np.ndarray:
    """Remove speckle-scale blobs from a binary mask.

    Isolated one- and two-cell detections in SAR are almost always residual
    speckle rather than real water bodies.
    """
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    remove = np.isin(labels, np.nonzero(sizes < min_size_cells)[0] + 1)
    out = mask.copy()
    out[remove] = False
    return out


def permanent_water_mask(
    db_stack: list[np.ndarray], threshold_db: float, min_fraction: float = 0.8
) -> np.ndarray:
    """Cells that are dark in (almost) every scene -- rivers, lakes, tanks.

    Permanent water must be excluded from a FLOOD mask: the Panchganga and
    Rankala lake are wet on every pass, and counting them as flood would
    inflate every skill score.
    """
    stack = np.stack([(d < threshold_db) for d in db_stack])
    frac = np.nanmean(stack.astype("float32"), axis=0)
    perm = frac >= min_fraction
    log.info("Permanent water: %d cells (%.2f%% of AOI) dark in >=%.0f%% of %d scenes",
             int(perm.sum()), 100 * perm.mean(), 100 * min_fraction, len(db_stack))
    return perm


def sar_flood_mask(
    db_flood: np.ndarray,
    db_pre: np.ndarray,
    threshold_db: float = -16.0,
    change_threshold_db: float = -3.0,
    permanent: np.ndarray | None = None,
    min_size_cells: int = 5,
) -> dict:
    """Detect NEW open water between a pre-event and a flood-time SAR scene.

    A cell is flooded if BOTH hold:
      * it is dark now (``db_flood < threshold_db``) -- it looks like water; and
      * it got darker (``db_flood - db_pre < change_threshold_db``) -- it was not
        already dark, so this is a change and not static shadow or tarmac.

    Requiring both is deliberately conservative. Requiring only darkness picks
    up every smooth surface in the scene; requiring only change picks up
    agricultural and moisture effects that are not standing water.

    Returns a dict with the mask, the difference image, and diagnostics.
    """
    diff = db_flood - db_pre
    dark_now = db_flood < threshold_db
    got_darker = diff < change_threshold_db

    mask = dark_now & got_darker & np.isfinite(diff)
    if permanent is not None:
        mask &= ~permanent
    mask = _clean_mask(mask, min_size_cells)

    n = int(mask.sum())
    log.info(
        "SAR flood mask: %d cells = %.3f km2 (%.2f%% of AOI)  "
        "[dark_now %.2f%%, got_darker %.2f%%]",
        n, n * 900 / 1e6, 100 * mask.mean(),
        100 * float(np.nanmean(dark_now)), 100 * float(np.nanmean(got_darker)),
    )
    return {
        "mask": mask,
        "diff_db": diff.astype("float32"),
        "dark_now": dark_now,
        "got_darker": got_darker,
        "n_cells": n,
        "area_km2": n * 900 / 1e6,
        "threshold_db": threshold_db,
        "change_threshold_db": change_threshold_db,
    }


def sar_water_index(db: np.ndarray, threshold_db: float = -16.0, width_db: float = 3.0) -> np.ndarray:
    """A soft 0-1 "wetness" score from backscatter, for use as a model feature.

    A hard mask throws away information the ML layer can use, so this is a
    logistic ramp centred on the water threshold rather than a step.
    """
    z = (threshold_db - db) / width_db
    return (1.0 / (1.0 + np.exp(-z))).astype("float32")

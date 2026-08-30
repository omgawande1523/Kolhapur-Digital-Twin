"""Skill metrics for binary flood-extent prediction -- Report Section 9.4.

The report names "Critical Success Index / IoU (how much the predicted and
actual flooded areas overlap)". CSI and IoU are the same quantity:

    CSI = IoU = TP / (TP + FP + FN)

It is the right headline metric for flood extent because it ignores the true
negatives, which utterly dominate a flood map (over 99% of the AOI is dry) and
would make plain accuracy meaningless -- a model predicting "no flood anywhere"
scores 99% accuracy here while being useless.

All functions take boolean arrays and an optional ``valid`` mask.
"""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """True/false positives and negatives over the valid cells."""
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        p, t = p & v, t & v
        total = int(v.sum())
    else:
        total = p.size
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = total - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def skill_scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Full metric set. Returns NaN rather than 0 where a metric is undefined."""
    c = confusion(pred, truth, valid)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]

    def safe(num, den):
        return float(num) / float(den) if den > 0 else float("nan")

    csi = safe(tp, tp + fp + fn)          # = IoU
    pod = safe(tp, tp + fn)               # probability of detection / recall
    far = safe(fp, tp + fp)               # false alarm ratio
    precision = safe(tp, tp + fp)
    f1 = safe(2 * tp, 2 * tp + fp + fn)
    accuracy = safe(tp + tn, tp + fp + fn + tn)
    bias = safe(tp + fp, tp + fn)         # >1 over-predicts extent

    # Matthews correlation -- robust to the extreme class imbalance here.
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else float("nan")

    return {
        "csi": csi, "iou": csi, "pod": pod, "far": far,
        "precision": precision, "f1": f1, "accuracy": accuracy,
        "frequency_bias": bias, "mcc": mcc, **c,
    }


def baseline_no_flood(shape: tuple[int, int]) -> np.ndarray:
    """Report S9.2 baseline (a): "assume no flood"."""
    return np.zeros(shape, dtype=bool)


def baseline_rainfall_threshold(
    runoff_mm: np.ndarray, threshold_mm: float, permanent_water: np.ndarray | None = None
) -> np.ndarray:
    """Report S9.2 baseline (b): a simple rainfall/runoff threshold.

    No terrain, no routing -- a cell floods if enough runoff is generated on it.
    This isolates how much the DEM-based routing is actually contributing.
    """
    mask = runoff_mm >= threshold_mm
    if permanent_water is not None:
        mask = mask & (permanent_water < 0.5)
    return mask


def baseline_hand(hand: np.ndarray, threshold_m: float,
                  permanent_water: np.ndarray | None = None) -> np.ndarray:
    """Extra baseline: flood everything below a HAND threshold.

    Not in the report, but a demanding one to beat -- it is static terrain with
    no rainfall information at all. If the full pipeline cannot beat it, the
    rainfall and routing machinery is not earning its place, and that is worth
    knowing.
    """
    mask = hand <= threshold_m
    if permanent_water is not None:
        mask = mask & (permanent_water < 0.5)
    return mask


def best_threshold(prob: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None,
                   steps: int = 50) -> tuple[float, dict]:
    """Sweep a probability threshold and return the CSI-maximising one.

    CAUTION: choosing the threshold on the SAME data being scored is optimistic.
    Use only inside a cross-validation fold's training portion, or report the
    result explicitly as an optimistic upper bound.
    """
    best, best_thr = None, 0.5
    for thr in np.linspace(0.05, 0.95, steps):
        s = skill_scores(prob >= thr, truth, valid)
        if best is None or (np.isfinite(s["csi"]) and s["csi"] > best["csi"]):
            best, best_thr = s, float(thr)
    return best_thr, best


def format_table(rows: dict[str, dict]) -> str:
    """Render a name -> scores mapping as a fixed-width table."""
    hdr = "{:<34} {:>7} {:>7} {:>7} {:>7} {:>7} {:>9} {:>8}".format(
        "model", "CSI/IoU", "POD", "FAR", "F1", "MCC", "bias", "pred_km2")
    lines = [hdr, "-" * len(hdr)]
    for name, s in rows.items():
        km2 = (s["tp"] + s["fp"]) * 900 / 1e6
        lines.append("{:<34} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>9.2f} {:>8.3f}".format(
            name, s["csi"], s["pod"], s["far"], s["f1"], s["mcc"], s["frequency_bias"], km2))
    return "\n".join(lines)

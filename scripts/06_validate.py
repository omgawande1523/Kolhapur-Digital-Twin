"""Stage 6 -- Back-test / validation (Report Section 9).

METHOD (Report S9.1, adapted to what the data actually permits)
---------------------------------------------------------------
1. Reconstruct the event from IMD rainfall records.
2. Establish ground truth by Sentinel-1 before/during differencing.
3. Run the physics model alone, then with the ML correction.
4. Score against baselines with CSI/IoU, POD, FAR.
5. Report honestly, including where the model does poorly.

TWO DEPARTURES FROM THE REPORT, BOTH FORCED BY THE DATA
-------------------------------------------------------
(a) The report validates on 2019 AND 2021. Only 2021 can be scored: verified
    against the Copernicus catalogue, NO Sentinel-1 GRD or SLC exists over
    Kolhapur during the 2019 monsoon (earliest 2019 GRD is 2019-10-07), so the
    2019 flood has no independent extent to compare against. 2019 is simulated
    forward for illustration but never scored.

(b) The report validates "ahead of the peak". The single 2021 SAR acquisition
    (22 Jul 06:25 IST) falls two days BEFORE the rainfall peak (24 Jul). The
    model is therefore scored AT THE ACQUISITION INSTANT, driven only by
    rainfall that had fallen by then. Scoring at the peak is impossible: no
    observation of the peak extent exists.

Run:
    python scripts/06_validate.py
    python scripts/06_validate.py --no-ml     # baselines + physics only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid, read_raster, write_raster  # noqa: E402
from mrsac_twin.common.inputs import require_file, run_stage  # noqa: E402
from mrsac_twin.common.logging_utils import get_logger, stage_banner  # noqa: E402
from mrsac_twin.layer4_model import hydro, metrics, ml_correction  # noqa: E402

log = get_logger("stage6.validate")

STATIC_FOR_ML = ["hand", "twi", "slope", "impervious", "curve_number", "flowacc"]


def load_features(cfg, grid, event: str) -> dict:
    sd = cfg.dir("processed", "features", "static")
    ed = cfg.dir("processed", "features", event)
    feats = {}
    for name in ["dem", "filled", "slope", "flowacc", "twi", "hand", "drainage",
                 "curve_number", "manning_n", "impervious", "lulc"]:
        p = sd / "{}.tif".format(name)
        if p.exists():
            feats[name] = read_raster(p, grid)
    perm = ed / "permanent_water.tif"
    if perm.exists():
        feats["permanent_water"] = read_raster(perm, grid)
    # flowacc spans orders of magnitude; log-compress it for the ML layer.
    if "flowacc" in feats:
        feats["flowacc"] = np.log1p(feats["flowacc"]).astype("float32")
    return feats


def rainfall_at(cfg, event: str, timestamp: str) -> dict:
    """Rainfall accumulations as they stood at ``timestamp`` (IST).

    Only rainfall that had ALREADY FALLEN is used. Using the whole calendar-day
    total would leak information from after the observation and inflate the
    score -- the classic back-testing mistake the report warns against by
    specifying "only the data that would genuinely have been available".
    """
    rain_csv = require_file(
        cfg.path("interim", "rain_hourly_{}.csv".format(event)),
        what="hourly rainfall series for '{}'".format(event),
        produced_by="python scripts/01_ingest.py --event {}".format(event))
    hourly = pd.read_csv(rain_csv, index_col=0, parse_dates=True)
    ts = pd.Timestamp(timestamp).tz_localize(None)
    past = hourly.loc[:ts]
    if past.empty:
        raise ValueError("No rainfall data at or before {}".format(ts))
    row = past.iloc[-1]
    return {
        "timestamp": str(ts),
        "rain_1h": float(row["rain_1h"]),
        "rain_3h": float(row["rain_3h"]),
        "rain_6h": float(row["rain_6h"]),
        "rain_24h": float(row["rain_24h"]),
        "rain_72h": float(row["rain_72h"]),
        "antecedent_5day_mm": float(past["rain_mm"].iloc[-120:-24].sum()),
        "hourly": hourly,
    }


def physics_sequence(cfg, feats, rain, lead_hours=(3, 2, 1, 0)) -> list[np.ndarray]:
    """Physics depth fields at successive times leading up to the target instant.

    Each frame is an independent simulation driven by the 24 h accumulation as
    it stood at that moment. This is a simplification: a true assimilation loop
    would carry water depth forward between steps rather than restarting. The
    hook for that exists (``hydro.simulate(initial_depth_m=...)``) and is used
    by the operational nowcast in ``05_nowcast.py``; it is deliberately NOT used
    here so that each validation frame depends only on rainfall up to its own
    time, with no state leaking backwards from the target instant.
    """
    hourly = rain["hourly"]
    ts = pd.Timestamp(rain["timestamp"])
    frames = []
    for lead in lead_hours:
        t = ts - pd.Timedelta(hours=lead)
        past = hourly.loc[:t]
        acc24 = float(past["rain_24h"].iloc[-1]) if len(past) else 0.0
        ant = float(past["rain_mm"].iloc[-120:-24].sum())
        r = hydro.simulate(acc24, feats, cfg["hydrology"], ant)
        frames.append(r["depth_m"])
    return frames


def fluvial_corridor(permanent_water, grid, buffer_cells: int = 3) -> np.ndarray:
    """Cells close enough to permanent water to be river-driven, not rain-driven.

    A cell within ~90 m of the Panchganga channel that turns to water during a
    flood has almost certainly been inundated by the river rising, not by
    rainfall ponding where it fell.
    """
    from scipy import ndimage

    if permanent_water is None:
        return np.zeros(grid.shape, dtype=bool)
    perm = permanent_water > 0.5
    if not perm.any():
        return np.zeros(grid.shape, dtype=bool)
    return ndimage.distance_transform_edt(~perm) <= buffer_cells


def scope_diagnosis(truth, fluvial, feats, valid) -> dict:
    """Split the observed flood into fluvial-corridor and open-country parts.

    This is the single most important diagnostic in the back-test. Report
    Section 2.1 scopes this project to PLUVIAL flooding and explicitly excludes
    "river-overflow from upstream reservoirs". If most of the only obtainable
    ground truth is river-driven, then scoring the pluvial model against all of
    it is measuring the wrong thing, and the headline CSI understates the model
    for a reason that has nothing to do with the model.
    """
    n = int(truth[valid].sum())
    if n == 0:
        return {}
    in_corridor = int((truth & fluvial & valid).sum())
    out = {
        "observed_flood_cells": n,
        "in_fluvial_corridor": in_corridor,
        "in_fluvial_corridor_pct": round(100 * in_corridor / n, 1),
        "outside_corridor": n - in_corridor,
        "outside_corridor_pct": round(100 * (n - in_corridor) / n, 1),
    }
    if "hand" in feats:
        out["hand_median_m"] = round(float(np.median(feats["hand"][truth & valid])), 2)
    if "impervious" in feats:
        out["pct_on_built_up"] = round(
            100 * float(feats["impervious"][truth & valid].mean()), 1)
    out["interpretation"] = (
        "MOST of the observed water is in the river corridor: it is fluvial "
        "(river-overflow) inundation, which Report S2.1 places OUT OF SCOPE for "
        "this pluvial module. Scoring the pluvial model against it is a scope "
        "mismatch, not a model failure."
        if out["in_fluvial_corridor_pct"] >= 50
        else "Most of the observed water is away from the river corridor and is "
             "plausibly rainfall-driven, so full-AOI scoring is meaningful."
    )
    return out


def evaluate_event(cfg, grid, event: str, use_ml: bool = True) -> dict:
    ev = cfg.event(event)
    ed = cfg.dir("processed", "features", event)
    truth_path = ed / "flood_truth.tif"

    if not ev.get("sar_truth_available") or not truth_path.exists():
        log.warning("=" * 68)
        log.warning("%s: NO SAR GROUND TRUTH -- CANNOT BE SCORED.", event)
        log.warning("Reason: %s", "no Sentinel-1 exists over Kolhapur in this "
                    "period (verified against the Copernicus catalogue)")
        log.warning("The event is simulated forward below for illustration only. "
                    "No skill score from it is meaningful.")
        log.warning("=" * 68)
        feats = load_features(cfg, grid, event)
        rain = rainfall_at(cfg, event, "{}T12:00:00".format(ev["peak_date"]))
        r = hydro.simulate(rain["rain_24h"], feats, cfg["hydrology"],
                           rain["antecedent_5day_mm"])
        return {
            "scored": False,
            "reason": "No Sentinel-1 ground truth exists for this event window.",
            "illustrative_simulation": {
                "at": rain["timestamp"], "rain_24h_mm": rain["rain_24h"],
                "antecedent_5day_mm": rain["antecedent_5day_mm"],
                "predicted_flood_km2": round(r["flooded_cells"] * 900 / 1e6, 3),
                "max_depth_m": round(r["max_depth_m"], 2),
                "runoff_coefficient": round(r["runoff_coefficient"], 3),
            },
        }

    stage_banner(log, "SCORING {} at {}".format(event, ev["validation_timestamp"]))
    feats = load_features(cfg, grid, event)
    truth = read_raster(truth_path, grid) > 0.5
    perm = feats.get("permanent_water")

    # Permanent water is excluded everywhere: it is wet in every scene, so
    # counting it would inflate every model's score identically.
    valid = np.ones(grid.shape, dtype=bool)
    if perm is not None:
        valid &= perm < 0.5

    rain = rainfall_at(cfg, event, ev["validation_timestamp"])
    log.info("Rainfall as at the SAR instant: 1h %.1f | 3h %.1f | 24h %.1f mm | "
             "antecedent 5-day %.1f mm",
             rain["rain_1h"], rain["rain_3h"], rain["rain_24h"], rain["antecedent_5day_mm"])
    log.info("Ground truth: %d flooded cells = %.3f km2 (%.2f%% of valid AOI)",
             int(truth[valid].sum()), truth[valid].sum() * 900 / 1e6,
             100 * truth[valid].mean())

    # ---- Scope diagnosis: is the observed water pluvial or fluvial? -----
    fluvial = fluvial_corridor(perm, grid, buffer_cells=3)
    diag = scope_diagnosis(truth, fluvial, feats, valid)
    pluvial_domain = valid & ~fluvial

    # ---- Physics -------------------------------------------------------
    seq = physics_sequence(cfg, feats, rain)
    phys = hydro.simulate(rain["rain_24h"], feats, cfg["hydrology"],
                          rain["antecedent_5day_mm"])
    phys_mask = phys["flood_mask"]
    write_raster(ed / "pred_physics_depth.tif", phys["depth_m"], grid)

    results = {}
    results["baseline: assume no flood"] = metrics.skill_scores(
        metrics.baseline_no_flood(grid.shape), truth, valid)
    results["baseline: runoff threshold 10mm"] = metrics.skill_scores(
        metrics.baseline_rainfall_threshold(phys["runoff_mm"], 10.0, perm), truth, valid)
    results["baseline: HAND <= 1m"] = metrics.skill_scores(
        metrics.baseline_hand(feats["hand"], 1.0, perm), truth, valid)
    results["baseline: HAND <= 2m"] = metrics.skill_scores(
        metrics.baseline_hand(feats["hand"], 2.0, perm), truth, valid)
    results["physics (SCS-CN + CA routing)"] = metrics.skill_scores(phys_mask, truth, valid)

    ml_out = None
    if use_ml:
        ml_out = run_ml_crossval(cfg, grid, feats, seq, truth, valid, event, ed)
        results["physics + ML correction (spatial CV)"] = ml_out["cv_scores"]

    log.info("\n--- A. FULL AOI (all observed water, fluvial + pluvial) ---\n%s",
             metrics.format_table(results))

    # ---- Scope-matched evaluation --------------------------------------
    # Re-score on the pluvial domain only: cells outside the river corridor,
    # where observed water is plausibly rainfall-driven and therefore is the
    # phenomenon this module actually claims to predict. Both tables are
    # reported; neither replaces the other.
    log.info("\nSCOPE DIAGNOSIS: %d%% of observed water lies in the river "
             "corridor (<=90 m of permanent water).", diag.get("in_fluvial_corridor_pct", 0))
    log.info("%s", diag.get("interpretation", ""))

    scoped = {}
    scoped["baseline: runoff threshold 10mm"] = metrics.skill_scores(
        metrics.baseline_rainfall_threshold(phys["runoff_mm"], 10.0, perm),
        truth, pluvial_domain)
    scoped["baseline: HAND <= 1m"] = metrics.skill_scores(
        metrics.baseline_hand(feats["hand"], 1.0, perm), truth, pluvial_domain)
    scoped["physics (SCS-CN + CA routing)"] = metrics.skill_scores(
        phys_mask, truth, pluvial_domain)
    if ml_out is not None:
        oof = read_raster(ed / "pred_ml_probability.tif", grid)
        scoped["physics + ML correction (spatial CV)"] = metrics.skill_scores(
            oof >= 0.5, truth, pluvial_domain)
    log.info("\n--- B. PLUVIAL DOMAIN ONLY (river corridor excluded) ---\n%s",
             metrics.format_table(scoped))

    return {
        "scored": True,
        "scope_diagnosis": diag,
        "scores_pluvial_domain": {
            k: {kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv)
                for kk, vv in v.items()} for k, v in scoped.items()},
        "validation_timestamp": ev["validation_timestamp"],
        "sar_pre_date": ev["sar_pre_date"],
        "sar_flood_date": ev["sar_flood_date"],
        "rainfall_at_instant": {k: v for k, v in rain.items() if k != "hourly"},
        "ground_truth_km2": round(float(truth[valid].sum()) * 900 / 1e6, 4),
        "ground_truth_pct": round(100 * float(truth[valid].mean()), 3),
        "physics_diagnostics": {k: v for k, v in phys.items()
                                if not isinstance(v, np.ndarray)},
        "scores": {k: {kk: (None if isinstance(vv, float) and not np.isfinite(vv) else vv)
                       for kk, vv in v.items()} for k, v in results.items()},
        "ml": None if ml_out is None else ml_out["summary"],
    }


def run_ml_crossval(cfg, grid, feats, seq, truth, valid, event, out_dir) -> dict:
    """Spatial block cross-validation of the ConvLSTM correction layer.

    Each fold trains on all blocks but one and predicts the held-out block. The
    reported score is computed over the union of held-out predictions, so every
    cell is scored by a model that never saw it.
    """
    stage_banner(log, "ML CORRECTION LAYER - SPATIAL BLOCK CROSS-VALIDATION")
    log.warning("Fitting against ONE observed flood extent. This measures "
                "generalisation across SPACE within a single storm, NOT across "
                "storms. See ml_correction.py module docstring.")

    static = {k: feats[k] for k in STATIC_FOR_ML if k in feats}
    sample = ml_correction.build_sample(
        physics_sequence=seq, static_features=static,
        target_mask=truth, valid_mask=valid,
        min_depth_m=float(cfg["hydrology"]["min_depth_m"]),
    )
    log.info("Input channels (%d): %s", sample.sequence.shape[1],
             ", ".join(sample.channel_names))
    log.info("Sequence length: %d frames", sample.sequence.shape[0])

    n_blocks = 4
    blocks = ml_correction.spatial_blocks(grid.shape, n_blocks)
    block_ids = sorted(np.unique(blocks))
    oof = np.zeros(grid.shape, dtype="float32")   # out-of-fold predictions
    fold_rows = {}

    for bid in block_ids:
        test_mask = blocks == bid
        train_mask = ~test_mask
        if (truth & train_mask & valid).sum() < 50:
            log.warning("Block %d: too few positives in training portion, skipped", bid)
            oof[test_mask] = sample.physics_prob[test_mask]
            continue
        log.info("--- fold: hold out block %d (%d cells) ---", bid, int(test_mask.sum()))
        net, _ = train_fold_quiet(sample, train_mask, cfg["ml"])
        pred = ml_correction.predict(net, sample)
        oof[test_mask] = pred[test_mask]
        s = metrics.skill_scores(pred[test_mask] >= 0.5, truth[test_mask],
                                 valid[test_mask])
        fold_rows["fold block {}".format(bid)] = s
        log.info("    held-out CSI %.4f  POD %.4f  FAR %.4f",
                 s["csi"], s["pod"], s["far"])

    write_raster(out_dir / "pred_ml_probability.tif", oof, grid)
    cv_scores = metrics.skill_scores(oof >= 0.5, truth, valid)

    # A threshold tuned on the out-of-fold predictions is reported separately
    # and labelled optimistic, because the tuning has seen the whole target.
    opt_thr, opt_scores = metrics.best_threshold(oof, truth, valid)

    log.info("\nPer-fold held-out scores:\n%s", metrics.format_table(fold_rows))
    log.info("Out-of-fold CSI at 0.5 threshold: %.4f", cv_scores["csi"])
    log.info("Optimistic upper bound (threshold %.2f tuned on the target): CSI %.4f",
             opt_thr, opt_scores["csi"])

    return {
        "cv_scores": cv_scores,
        "summary": {
            "method": "spatial block cross-validation, {} contiguous blocks".format(n_blocks),
            "n_training_observations": 1,
            "channels": sample.channel_names,
            "sequence_length": int(sample.sequence.shape[0]),
            "out_of_fold_csi": round(cv_scores["csi"], 4),
            "per_fold": {k: round(v["csi"], 4) for k, v in fold_rows.items()},
            "optimistic_threshold": round(opt_thr, 3),
            "optimistic_csi": round(opt_scores["csi"], 4),
            "caveat": ("Fitted against a single observed flood extent. Measures "
                       "spatial generalisation within one storm only; transfer "
                       "to other events is unproven and untestable with this data."),
        },
    }


def train_fold_quiet(sample, train_mask, cfg_ml):
    return ml_correction.train_fold(sample, train_mask, cfg_ml, verbose=False)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 6: back-test the nowcast")
    ap.add_argument("--event", default=None)
    ap.add_argument("--no-ml", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    grid = build_grid(cfg)
    stage_banner(log, "STAGE 6 - VALIDATION / BACK-TEST")

    out = {"generated": str(pd.Timestamp.now()), "events": {}}
    for ev in ([args.event] if args.event else cfg.event_names):
        out["events"][ev] = evaluate_event(cfg, grid, ev, use_ml=not args.no_ml)

    path = cfg.path("processed", "validation_report.json")
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    stage_banner(log, "STAGE 6 COMPLETE")
    log.info("Report -> %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage(main, log))

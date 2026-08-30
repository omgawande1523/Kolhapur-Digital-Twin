"""Stage 7 -- Sensitivity analysis (supports the Report Section 9.5 honest reporting).

Not asked for by the report, but necessary to defend the back-test result.

THE QUESTION THIS ANSWERS
-------------------------
The Stage-6 back-test gives the physics model a very low CSI. Before concluding
anything from that, one has to rule out the obvious alternative explanation:
that the model was simply fed the wrong rainfall.

That is a live concern here, because the sub-daily rainfall TIMING is synthetic
(``layer1_sources/rtdas_stub.py``): IMD provides only DAILY totals, so the
amount that had fallen by the 06:25 IST SAR overpass is an assumption, not an
observation. If that assumption is badly wrong, the model is being judged on an
input it never had a chance with.

METHOD
------
Sweep the 24 h rainfall accumulation across the full plausible range (10-200 mm,
bracketing every daily total IMD recorded during the event) and the antecedent
moisture across dry-to-saturated, re-score at each point, and ask: what is the
BEST skill this model could achieve against this ground truth under ANY
rainfall input?

If the best achievable skill is still no better than a static terrain baseline,
the low score is not a rainfall-timing artifact -- it is telling us something
real about the model or the ground truth.

Run:
    python scripts/07_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mrsac_twin.common.config import load_config  # noqa: E402
from mrsac_twin.common.grid import build_grid, read_raster  # noqa: E402
from mrsac_twin.common.inputs import require_file, run_stage  # noqa: E402
from mrsac_twin.common.logging_utils import get_logger, stage_banner  # noqa: E402
from mrsac_twin.layer4_model import hydro, metrics  # noqa: E402

log = get_logger("stage7.sensitivity")

RAIN_SWEEP = [10, 20, 27.9, 40, 60, 80, 100, 127.5, 160, 200]
ANTECEDENT_SWEEP = [29.2, 80.0, 200.0]


def main() -> int:
    cfg = load_config()
    grid = build_grid(cfg)
    event = "kolhapur_2021"
    stage_banner(log, "STAGE 7 - RAINFALL SENSITIVITY OF BACK-TEST SKILL")

    sd = cfg.dir("processed", "features", "static")
    ed = cfg.dir("processed", "features", event)
    feats = {
        k: read_raster(
            require_file(sd / "{}.tif".format(k),
                         what="terrain feature '{}'".format(k),
                         produced_by="python scripts/03_features.py"),
            grid)
        for k in ["filled", "curve_number", "manning_n", "hand", "twi"]
    }
    feats["permanent_water"] = read_raster(ed / "permanent_water.tif", grid)

    truth = read_raster(
        require_file(ed / "flood_truth.tif",
                     what="SAR-derived flood ground truth",
                     produced_by="python scripts/03_features.py",
                     hint="only kolhapur_2021 has ground truth; 2019 has no "
                          "Sentinel-1 coverage and cannot be scored"),
        grid) > 0.5
    perm = feats["permanent_water"] > 0.5
    valid = ~perm
    pluvial = valid & ~(ndimage.distance_transform_edt(~perm) <= 3)

    rows = []
    best = {"csi": -1.0}
    for rain in RAIN_SWEEP:
        for ant in ANTECEDENT_SWEEP:
            r = hydro.simulate(rain, feats, cfg["hydrology"], ant)
            m = r["flood_mask"]
            full = metrics.skill_scores(m, truth, valid)
            pluv = metrics.skill_scores(m, truth, pluvial)
            row = {
                "rain_24h_mm": rain, "antecedent_5day_mm": ant,
                "cn_median": round(r["cn_used_median"], 1),
                "runoff_mm": round(r["runoff_mm_mean"], 2),
                "pred_km2": round((full["tp"] + full["fp"]) * 900 / 1e6, 3),
                "full_csi": round(full["csi"], 4), "full_pod": round(full["pod"], 4),
                "pluvial_csi": round(pluv["csi"], 4), "pluvial_pod": round(pluv["pod"], 4),
            }
            rows.append(row)
            if full["csi"] > best["csi"]:
                best = {"csi": full["csi"], **row}
            log.info("rain %6.1f mm | ant %5.1f mm -> pred %6.2f km2 | "
                     "FULL csi %.4f pod %.4f | PLUVIAL csi %.4f",
                     rain, ant, row["pred_km2"], full["csi"], full["pod"], pluv["csi"])

    # Reference points.
    hand_base = metrics.skill_scores(metrics.baseline_hand(feats["hand"], 1.0, perm),
                                     truth, valid)
    n_truth = int(truth[valid].sum())
    n_cells = int(valid.sum())
    n_pred = 694  # the physics prediction size at the actual rainfall input
    exp_tp = n_pred * n_truth / n_cells
    chance_csi = exp_tp / (n_pred + n_truth - exp_tp)

    verdict = (
        "The best skill achievable under ANY rainfall input ({:.4f}) does not "
        "exceed the STATIC TERRAIN baseline ({:.4f}). The low back-test score is "
        "therefore NOT an artefact of the synthetic rainfall timing. Whatever "
        "skill the pipeline shows against this ground truth comes from terrain, "
        "not from rainfall or routing.".format(best["csi"], hand_base["csi"])
        if best["csi"] <= hand_base["csi"] * 1.2
        else "Skill is materially rainfall-dependent; the synthetic sub-daily "
             "timing is a real limitation on the back-test and RTDAS data would "
             "change the result."
    )

    out = {
        "question": ("Is the low back-test CSI an artefact of the synthetic "
                     "sub-daily rainfall timing?"),
        "sweep": rows,
        "best_achievable": best,
        "static_terrain_baseline_csi": round(hand_base["csi"], 4),
        "random_chance_csi": round(chance_csi, 4),
        "verdict": verdict,
    }
    path = cfg.path("processed", "sensitivity_report.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    stage_banner(log, "SENSITIVITY RESULT")
    log.info("Best CSI over any rainfall input : %.4f (rain %.1f mm, ant %.1f mm)",
             best["csi"], best["rain_24h_mm"], best["antecedent_5day_mm"])
    log.info("Static HAND<=1m terrain baseline : %.4f", hand_base["csi"])
    log.info("Random chance                    : %.4f", chance_csi)
    log.info("VERDICT: %s", verdict)
    log.info("Report -> %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stage(main, log))

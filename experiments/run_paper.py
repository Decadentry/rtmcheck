"""E1, E2, E4: scenario analysis calibrated to Liu, Vassis et al. Prog Orthod 2026 (summary statistics only).

E1  normal-model table over assumed error SDs (continuous threshold 0.7 mm).
E1b sensitivity of the summary inversion to the sampling error of 106/300 (Wilson 95% CI) and to
    discreteness of the recorded change (on a 0.1 mm grid "> 0.7" means ">= 0.8", midpoint 0.75).
E2  simulation with recorded values rounded to 0.1 mm or 0.5 mm (and without), calibrated so that the RECORDED
    means, SDs and relapse proportion match the paper; AUROC of debond overjet at n = 300 under the
    calibrated model and under the null (true change unrelated to true debond overjet); overjet ratio
    (debond / initial) under assumed correlations of true initial and true debond overjet.
E4  fold-to-fold spread of AUROC with n = 300, 35% prevalence, 5 folds, for a fixed score.
Writes results/paper_normal.json and results/paper_sim.json. Runtime about 30 seconds on 2 CPU cores.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtmcheck.cli import PAPER, summary_rows
from rtmcheck.model import auc_replicate, auc_x1, from_summary, null_auc_x1
from rtmcheck.simulate import (
    Targets,
    calibrate,
    fold_auroc_spread,
    null_distribution,
)

REPORTED_AUROC_DEBOND = 0.703  # univariable ROC-AUC of overjet at debond reported in the paper
INITIAL = (6.18, 1.81)  # initial overjet mean, SD (paper Table 3)
REPS = 1000
N = 300


def q(a: np.ndarray) -> dict:
    a = a[np.isfinite(a)]
    return {"median": float(np.median(a)), "p2_5": float(np.quantile(a, 0.025)), "p97_5": float(np.quantile(a, 0.975)),
            "p_ge_reported": float(np.mean(a >= REPORTED_AUROC_DEBOND))}


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    errs = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    e1 = summary_rows(PAPER["mean1"], PAPER["sd1"], PAPER["mean2"], PAPER["sd2"], PAPER["prop"], PAPER["threshold"], errs)
    # E1b: Wilson 95% CI of 106/300 and effective threshold
    k, n = 106, 300
    z = 1.959964
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    props = {"lower": centre - half, "point": ph, "upper": centre + half}
    e1b = []
    for thr_label, thr in (("continuous 0.7", 0.7), ("0.1 mm grid (>= 0.8, midpoint 0.75)", 0.75)):
        for plabel, pv in props.items():
            for e in (0.0, 0.2, 0.3):
                f = from_summary(PAPER["mean1"], PAPER["sd1"], PAPER["mean2"], PAPER["sd2"], float(pv), thr, e)
                row = {"threshold": thr_label, "prop": plabel, "prop_value": float(pv), "err_sd": e, "feasible": f.feasible,
                       "sd_change_recorded": f.sd_d_recorded, "corr_x1_change": f.corr_x1_d}
                if f.feasible:
                    row.update(r_true=f.model.r, auroc_low_x1=auc_x1(f.model), null_auroc_low_x1=null_auc_x1(f.model))
                e1b.append(row)
    (out_dir / "paper_normal.json").write_text(json.dumps({"source": "Liu J, Vassis S, et al. Prog Orthod 2026; doi:10.1186/s40510-026-00659-6",
                                                           "inputs": PAPER, "reported_auroc_debond": REPORTED_AUROC_DEBOND, "rows": e1,
                                                           "prop_wilson_95ci": [props["lower"], props["upper"]], "sensitivity": e1b}, indent=2))
    tg = Targets(PAPER["mean1"], PAPER["sd1"], PAPER["mean2"], PAPER["sd2"], PAPER["prop"], PAPER["threshold"])
    sims = []
    for res in (None, 0.1, 0.5):
        for e in (0.0, 0.1, 0.2, 0.3):
            m, mom = calibrate(tg, e, res)
            row = {"resolution_mm": res, "err_sd": e,
                   "model": {"mu1": m.mu1, "sd1_true": m.sd1, "mu_d": m.mu_d, "sd_d_true": m.sd_d, "r_true": m.r},
                   "recorded_moments_achieved": {"mean1": mom[0], "sd1": mom[1], "mean2": mom[2], "sd2": mom[3], "prop": mom[4]},
                   "normal_formula_auroc_low_x1": auc_x1(m) if res is None else None,
                   "normal_formula_auroc_replicate": auc_replicate(m) if res is None else None}
            fit = null_distribution(m, N, REPS, seed=1, resolution=res)
            nul = null_distribution(m.null(), N, REPS, seed=2, resolution=res, ratio_base=(INITIAL[0], INITIAL[1], 0.0))
            nul3 = null_distribution(m.null(), N, REPS, seed=3, resolution=res, ratio_base=(INITIAL[0], INITIAL[1], 0.3))
            row["calibrated"] = {"auc_debond": q(fit["auc_x1"]), "auc_replicate": q(fit["auc_replicate"])}
            row["null"] = {"auc_debond": q(nul["auc_x1"]), "auc_replicate": q(nul["auc_replicate"]),
                           "auc_ratio_corr0": q(nul["auc_ratio"]), "auc_ratio_corr0_3": q(nul3["auc_ratio"])}
            sims.append(row)
            cal, nl = row["calibrated"]["auc_debond"]["median"], row["null"]["auc_debond"]["median"]
            print(f"res={res} err={e}: r={m.r:+.2f} calibrated median {cal:.3f}, null median {nl:.3f}", flush=True)
    folds = [fold_auroc_spread(a, N, PAPER["prop"], 5, reps=2000, seed=4) for a in (0.74, 0.67)]
    (out_dir / "paper_sim.json").write_text(json.dumps({"n": N, "reps": REPS, "initial_overjet": INITIAL, "reported_auroc_debond": REPORTED_AUROC_DEBOND,
                                                        "sims": sims, "fold_spread": folds, "runtime_s": time.time() - t0}, indent=2))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

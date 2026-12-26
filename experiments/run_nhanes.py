"""E3: real-data demonstration on NHANES 2013-2014 repeated systolic blood-pressure readings.

Outcome: reading 2 minus reading 1 above a threshold (taken ~30 s apart; small true change, though an
alerting reaction at reading 1 is a real change). Readings are even numbers, so "> 0" means ">= 2 mmHg"
and the continuous model uses the midpoint threshold (resolution 2 mmHg).
Predictor: reading 1 (shares its error with the outcome) versus reading 3 (independent replicate).
Also: AUROC distribution in random subsamples of n = 300 (the size of the orthodontic study).
Needs data/ from scripts/download_nhanes_bp.py. Unweighted (a methods demonstration, not prevalence).
Writes results/nhanes.json. Runtime under 1 minute.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtmcheck.analysis import (
    analyse_change,
    auroc,
    error_sd_from_replicates,
)
from rtmcheck.model import ChangeModel, auc_replicate, auc_x1
from rtmcheck.nhanes import load_bp, thresholds_table


def main() -> None:
    df = load_bp(ROOT / "data")
    x1, x2, x3 = (df[c].to_numpy() for c in ("sbp1", "sbp2", "sbp3"))
    err_23 = error_sd_from_replicates(x2, x3)
    out = {"source": "NHANES 2013-2014 BPX_H + DEMO_H (NCHS, public domain), adults 18+ with three systolic readings",
           "n": len(df), "mean_age": float(df["age"].mean()),
           "means": [float(x1.mean()), float(x2.mean()), float(x3.mean())], "sds": [float(x1.std(ddof=1)), float(x2.std(ddof=1)), float(x3.std(ddof=1))],
           "error_sd_from_readings_2_3": err_23, "error_sd_from_readings_1_3": error_sd_from_replicates(x1, x3),
           "error_sd_from_readings_1_2": error_sd_from_replicates(x1, x2),
           "variances": [float(np.var(v, ddof=1)) for v in (x1, x2, x3)],
           "covariances_12_13_23": [float(np.cov(x1, x2)[0, 1]), float(np.cov(x1, x3)[0, 1]), float(np.cov(x2, x3)[0, 1])],
           "all_even": bool(np.all(np.mod(np.r_[x1, x2, x3], 2) == 0)),
           "p_change_zero": float(np.mean(x2 - x1 == 0)),
           "proportions": thresholds_table(df, [0, 2, 4]).to_dict(orient="records"), "analyses": [], "subsample_n300": []}
    level = (x1 + x2 + x3) / 3
    cuts = np.quantile(level, [1 / 3, 2 / 3])
    tert = np.digitize(level, cuts)
    out["error_sd_by_level_tertile"] = {"readings_2_3": [error_sd_from_replicates(x2[tert == t], x3[tert == t]) for t in range(3)],
                                        "readings_1_3": [error_sd_from_replicates(x1[tert == t], x3[tert == t]) for t in range(3)]}
    for c in (0.0, 2.0):
        r = analyse_change(x1, x2, c, replicate=x3, err_sd=err_23, n_boot=2000, seed=5, resolution=2.0)
        out["analyses"].append(r.to_dict())
        rng = np.random.default_rng(6)
        a1, a3 = [], []
        for _ in range(2000):
            idx = rng.choice(len(df), 300, replace=False)
            y = (x2[idx] - x1[idx] > c).astype(int)
            a1.append(auroc(-x1[idx], y))
            a3.append(auroc(-x3[idx], y))
        a1, a3 = np.array(a1), np.array(a3)
        out["subsample_n300"].append({"threshold": c, "reading1": {"median": float(np.median(a1)), "p2_5": float(np.quantile(a1, .025)), "p97_5": float(np.quantile(a1, .975))},
                                      "reading3": {"median": float(np.median(a3)), "p2_5": float(np.quantile(a3, .025)), "p97_5": float(np.quantile(a3, .975))}})
        print(f"c={c}: p={r.p_outcome:.3f} AUROC reading1 {r.auroc_low_x1[0]:.3f} ({r.auroc_low_x1[1]:.3f}-{r.auroc_low_x1[2]:.3f}), "
              f"reading3 {r.auroc_low_replicate[0]:.3f}; model {r.model_auroc_low_x1:.3f}, model null {r.model_null_auroc_low_x1:.3f}, r {r.model_r_true:.3f}")
    # sensitivity of the equal-error fit to the error SD (pairs 2-3, 1-2, 1-3); midpoint threshold 1 mmHg (>= 2 mmHg)
    d = x2 - x1
    sens = []
    for label, e in (("2-3", err_23), ("1-2", out["error_sd_from_readings_1_2"]), ("1-3", out["error_sd_from_readings_1_3"])):
        vt, vd = np.var(x1, ddof=1) - e * e, np.var(d, ddof=1) - 2 * e * e
        row = {"pair": label, "err_sd": e, "feasible": False}
        if vt > 0 and vd > 0:
            r = (np.cov(x1, d)[0, 1] + e * e) / np.sqrt(vt * vd)
            if -1 < r < 1:
                m = ChangeModel(float(x1.mean()), float(np.sqrt(vt)), float(d.mean()), float(np.sqrt(vd)), float(r), e, 1.0)
                row.update(feasible=True, r_true=float(r), fitted_auroc_x1=auc_x1(m), null_auroc_x1=auc_x1(m.null()), fitted_auroc_replicate=auc_replicate(m))
        if not row["feasible"]:
            row["note"] = "equal-error model cannot be fitted: error alone exceeds the observed coupling or change variance"
        sens.append(row)
    out["error_sd_sensitivity_threshold_ge2"] = sens
    (ROOT / "results" / "nhanes.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()

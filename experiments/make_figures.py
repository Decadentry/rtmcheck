"""Figures from results/*.json -> docs/figures/*.png."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rtmcheck.cli import PAPER
from rtmcheck.model import from_summary, null_auc_x1

FIG = ROOT / "docs" / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def fig_paper() -> None:
    sim = json.loads((ROOT / "results" / "paper_sim.json").read_text())
    errs = np.linspace(0, 0.36, 37)
    curve = []
    for e in errs:
        f = from_summary(PAPER["mean1"], PAPER["sd1"], PAPER["mean2"], PAPER["sd2"], PAPER["prop"], PAPER["threshold"], float(e))
        curve.append(null_auc_x1(f.model) if f.feasible else np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.plot(errs, curve, color="#1f4e79", lw=2, label="error alone, normal formula (no rounding)")
    r1 = [r for r in sim["sims"] if r["resolution_mm"] == 0.1]
    ax.plot([r["err_sd"] for r in r1], [r["null"]["auc_debond"]["median"] for r in r1], "^", color="#2e8b57", ms=5,
            label="error + 0.1 mm grid alone, n = 300 (median)")
    rs = [r for r in sim["sims"] if r["resolution_mm"] == 0.5]
    x = [r["err_sd"] for r in rs]
    med = [r["null"]["auc_debond"]["median"] for r in rs]
    lo = [r["null"]["auc_debond"]["p2_5"] for r in rs]
    hi = [r["null"]["auc_debond"]["p97_5"] for r in rs]
    ax.errorbar(x, med, yerr=[np.array(med) - lo, np.array(hi) - med], fmt="o", color="#c0504d", capsize=3,
                label="error alone + 0.5 mm rounding, n = 300 (median, 95% range)")
    cal = [r["calibrated"]["auc_debond"]["median"] for r in rs]
    ax.plot(x, cal, "s--", color="#7f7f7f", ms=4, lw=1, label="model matched to published summaries (0.5 mm), n = 300")
    ax.axhline(sim["reported_auroc_debond"], color="k", ls=":", lw=1)
    ax.text(0.005, sim["reported_auroc_debond"] + 0.004, "reported univariable AUROC 0.703", fontsize=8)
    ax.axhline(0.5, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("assumed measurement-error SD of overjet (mm)")
    ax.set_ylabel("AUROC of lower debond overjet for 'relapse'")
    ax.set_ylim(0.45, 0.75)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "paper_null_auroc.png")


def fig_nhanes() -> None:
    r = json.loads((ROOT / "results" / "nhanes.json").read_text())
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    labels, est, lo, hi, cols = [], [], [], [], []
    for a in r["analyses"]:
        c = a["threshold"]
        for name, key, col in (("reading 1 (shares error)", "auroc_low_x1", "#c0504d"), ("reading 3 (replicate)", "auroc_low_replicate", "#1f4e79")):
            e, l_, h = a[key]
            labels.append(f"{name}\nincrease >= {c + 2:g} mmHg")
            est.append(e)
            lo.append(e - l_)
            hi.append(h - e)
            cols.append(col)
    y = np.arange(len(est))[::-1]
    ax.barh(y, np.array(est) - 0.5, left=0.5, color=cols, height=0.6, xerr=[lo, hi], capsize=3)
    for a, yy in zip(r["analyses"], (y[0], y[2]), strict=True):
        ax.plot([a["model_null_auroc_low_x1"]], [yy + 0.42], marker="v", color="k", ms=6)
    ax.set_yticks(y, labels, fontsize=7)
    ax.axvline(0.5, color="#888888", lw=0.8)
    ax.set_xlabel("AUROC of the lower systolic reading for 'increase from reading 1 to 2'")
    ax.set_title(f"NHANES 2013-2014, n = {r['n']:,}; black triangle = error-only model prediction", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "nhanes_bp.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_paper()
    fig_nhanes()

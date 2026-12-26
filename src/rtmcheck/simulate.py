"""Monte Carlo checks: rounding, small samples, ratio predictors and fold-level AUROC noise."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import optimize, stats

from .analysis import auroc
from .model import ChangeModel, from_summary

__all__ = ["Targets", "calibrate", "fold_auroc_spread", "null_distribution", "recorded_moments"]


@dataclass(frozen=True)
class Targets:
    """Published summaries of the recorded values (normal moments + outcome proportion)."""

    mean1: float
    sd1: float
    mean2: float
    sd2: float
    prop_above: float
    threshold: float


def recorded_moments(model: ChangeModel, n: int, seed: int, resolution: float | None) -> np.ndarray:
    """Mean/SD of X1 and X2 and P(D > c) from a large simulated sample (common random numbers)."""
    s = model.sample(n, np.random.default_rng(seed), resolution)
    return np.array([s["x1"].mean(), s["x1"].std(), s["x2"].mean(), s["x2"].std(), s["y"].mean()])


def calibrate(targets: Targets, err_sd: float, resolution: float | None = None, n: int = 200_000, seed: int = 11) -> tuple[ChangeModel, np.ndarray]:
    """Find a true-score model whose RECORDED values (with error and rounding) match the targets.

    Five parameters (mu1, sd1, mu_d, sd_d, r) are fitted to five targets by least
    squares on simulated moments with common random numbers. Returns the model and
    the achieved moments (mean1, sd1, mean2, sd2, proportion).
    """
    t = targets
    goal = np.array([t.mean1, t.sd1, t.mean2, t.sd2, t.prop_above])
    scale = np.array([0.05, 0.05, 0.05, 0.05, 0.02])

    def build(p: np.ndarray) -> ChangeModel:
        mu1, log_sd1, mu_d, log_sdd, z = p
        return ChangeModel(mu1, math.exp(log_sd1), mu_d, math.exp(log_sdd), math.tanh(z), err_sd, t.threshold)

    def resid(p: np.ndarray) -> np.ndarray:
        return (recorded_moments(build(p), n, seed, resolution) - goal) / scale

    # start from the analytic normal fit, treating rounding as extra error (Sheppard: h^2 / 12)
    eff = math.sqrt(err_sd**2 + (resolution**2 / 12 if resolution else 0.0))
    fit = from_summary(t.mean1, t.sd1, t.mean2, t.sd2, t.prop_above, t.threshold, min(eff, 0.95 * t.sd1))
    if fit.feasible and fit.model is not None:
        m0 = fit.model
        p0 = np.array([m0.mu1, math.log(m0.sd1), m0.mu_d, math.log(m0.sd_d), math.atanh(max(min(m0.r, 0.95), -0.95))])
    else:
        sd1_0 = math.sqrt(max(t.sd1**2 - err_sd**2, 0.01))
        p0 = np.array([t.mean1, math.log(sd1_0), t.mean2 - t.mean1, math.log(0.4), 0.0])
    # rounding makes the simulated moments step-like in the parameters: use wide finite-difference steps
    sol = optimize.least_squares(resid, p0, diff_step=0.05 if resolution else 0.02, max_nfev=400)
    m = build(sol.x)
    return m, recorded_moments(m, n, seed, resolution)


def null_distribution(
    model: ChangeModel,
    n: int,
    reps: int,
    seed: int = 0,
    resolution: float | None = None,
    ratio_base: tuple[float, float, float] | None = None,
) -> dict[str, np.ndarray]:
    """AUROC of the lower recorded first value (and of a replicate) across ``reps`` samples of size ``n``.

    ``ratio_base = (mean0, sd0, corr01)`` adds an earlier true value T0 (for example
    initial overjet, recorded with the same error and rounding) and the AUROC of the
    lower ratio ``X1 / X0``.
    """
    rng = np.random.default_rng(seed)
    out = {"auc_x1": np.empty(reps), "auc_replicate": np.empty(reps), "p": np.empty(reps)}
    if ratio_base is not None:
        out["auc_ratio"] = np.empty(reps)
    for i in range(reps):
        s = model.sample(n, rng, resolution)
        y = s["y"]
        if y.min() == y.max():
            for k in out:
                out[k][i] = np.nan
            continue
        out["auc_x1"][i] = auroc(-s["x1"], y)
        out["auc_replicate"][i] = auroc(-s["x1_rep"], y)
        out["p"][i] = y.mean()
        if ratio_base is not None:
            mean0, sd0, c01 = ratio_base
            z1 = (s["t1"] - model.mu1) / model.sd1
            t0 = mean0 + sd0 * (c01 * z1 + math.sqrt(1 - c01**2) * rng.standard_normal(n))
            x0 = t0 + model.err_sd * rng.standard_normal(n)
            if resolution:
                x0 = np.round(x0 / resolution) * resolution
            x0 = np.maximum(x0, resolution or 0.1)
            out["auc_ratio"][i] = auroc(-(s["x1"] / x0), y)
    return out


def fold_auroc_spread(true_auc: float, n: int, prevalence: float, folds: int = 5, reps: int = 2000, seed: int = 0) -> dict[str, float]:
    """Spread of fold-level AUROC for a FIXED binormal score evaluated by stratified k-fold splitting.

    This is a lower bound on the fold-to-fold variation of a trained model (no
    training noise). Returns the mean across replications of the SD of the k fold
    AUROCs and the SD of the k-fold mean.
    """
    rng = np.random.default_rng(seed)
    delta = math.sqrt(2) * stats.norm.ppf(true_auc)
    n1 = int(round(n * prevalence))
    n0 = n - n1
    sd_within, means = [], []
    for _ in range(reps):
        s1 = rng.standard_normal(n1) + delta
        s0 = rng.standard_normal(n0)
        f1 = np.array_split(rng.permutation(n1), folds)
        f0 = np.array_split(rng.permutation(n0), folds)
        aucs = []
        for a, b in zip(f1, f0, strict=True):
            sc = np.concatenate([s1[a], s0[b]])
            yy = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
            aucs.append(auroc(sc, yy))
        sd_within.append(np.std(aucs, ddof=1))
        means.append(np.mean(aucs))
    return {"true_auc": true_auc, "n": n, "prevalence": prevalence, "folds": folds, "mean_fold_sd": float(np.mean(sd_within)), "sd_of_mean": float(np.std(means, ddof=1))}


def with_err(model: ChangeModel, err_sd: float) -> ChangeModel:
    """Copy of ``model`` with another error SD."""
    return replace(model, err_sd=err_sd)

"""Checks on a recorded data set: before/after values, a change threshold and predictors."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .model import ChangeModel, auc_x1, outcome_misclassification

__all__ = ["ChangeReport", "analyse_change", "auroc", "auroc_ci", "blomqvist_slope", "error_sd_from_replicates", "oldham"]


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC of ``score`` for binary ``y`` (ties count one half)."""
    score = np.asarray(score, float)
    y = np.asarray(y)
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("y must be binary 0/1")
    y = y.astype(int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("y must contain both classes")
    ranks = stats.rankdata(score)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_ci(score: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """AUROC with a stratified percentile-bootstrap interval."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    score = np.asarray(score, float)
    y = np.asarray(y).astype(int)
    est = auroc(score, y)
    rng = np.random.default_rng(seed)
    i1 = np.flatnonzero(y == 1)
    i0 = np.flatnonzero(y == 0)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        boots[b] = auroc(score[idx], y[idx])
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    return est, float(lo), float(hi)


def oldham(x1: np.ndarray, x2: np.ndarray) -> float:
    """Oldham's correlation between change ``x2 - x1`` and the mean ``(x1 + x2) / 2``.

    It equals ``(var(x2) - var(x1)) / (sd(change) * 2 sd(mean))`` and so tests
    whether the TRUE variance changes between occasions. It is unaffected by
    measurement error only if the error variance is the same at both occasions,
    and it is not zero under ``r = 0`` when there is true change. Blomqvist's
    correction (with a known error SD) or a replicate predictor targets ``r``.
    """
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    return float(np.corrcoef(x2 - x1, (x1 + x2) / 2)[0, 1])


def blomqvist_slope(x1: np.ndarray, x2: np.ndarray, err_sd: float) -> tuple[float, float]:
    """Observed and error-corrected slopes of change on the first value (Blomqvist).

    With reliability ``R = 1 - err_sd**2 / var(x1)``, the corrected slope is
    ``(b_obs + 1 - R) / R``. Returns ``(b_obs, b_corrected)``.
    """
    x1 = np.asarray(x1, float)
    d = np.asarray(x2, float) - x1
    v = float(np.var(x1, ddof=1))
    b_obs = float(np.cov(x1, d, ddof=1)[0, 1] / v)
    rel = 1 - err_sd**2 / v
    if rel <= 0:
        raise ValueError("err_sd is as large as the recorded SD of x1")
    return b_obs, (b_obs + 1 - rel) / rel


def error_sd_from_replicates(a: np.ndarray, b: np.ndarray) -> float:
    """Measurement-error SD from paired replicate recordings: ``sd(a - b) / sqrt(2)``."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    return float(np.std(diff, ddof=1) / math.sqrt(2))


@dataclass
class ChangeReport:
    n: int
    threshold: float
    p_outcome: float
    mean_x1: float
    sd_x1: float
    mean_change: float
    sd_change: float
    corr_x1_change: float
    oldham_r: float
    err_sd: float | None
    auroc_low_x1: tuple[float, float, float]
    auroc_low_replicate: tuple[float, float, float] | None
    model_auroc_low_x1: float | None
    model_null_auroc_low_x1: float | None
    model_r_true: float | None
    blomqvist: tuple[float, float] | None
    misclassification: dict | None
    n_input: int = 0
    model_threshold: float | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def analyse_change(
    x1: np.ndarray,
    x2: np.ndarray,
    threshold: float,
    replicate: np.ndarray | None = None,
    err_sd: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    resolution: float | None = None,
) -> ChangeReport:
    """Coupling checks for the outcome ``x2 - x1 > threshold`` predicted from ``x1``.

    ``replicate`` is an independent second recording of the first value (same
    occasion, different error); when given and ``err_sd`` is not, the error SD is
    estimated from ``x1`` and ``replicate``. With an error SD the report adds the
    normal-model AUROC that measurement error alone would give (``r = 0``).

    ``resolution`` is the recording grid (for example 2 mmHg or 0.1 mm). On a grid,
    ``change > c`` means ``change >= next grid value``, so the continuous model
    uses the midpoint threshold ``floor(c / res) * res + res / 2``.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if err_sd is not None and not (math.isfinite(err_sd) and err_sd >= 0):
        raise ValueError("err_sd must be finite and non-negative")
    if resolution is not None and not (math.isfinite(resolution) and resolution > 0):
        raise ValueError("resolution must be positive")
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    n_input = len(x1)
    ok = np.isfinite(x1) & np.isfinite(x2)
    if replicate is not None:
        replicate = np.asarray(replicate, float)
        ok &= np.isfinite(replicate)
        replicate = replicate[ok]
    x1, x2 = x1[ok], x2[ok]
    if len(x1) < 10:
        raise ValueError("need at least 10 complete rows")
    d = x2 - x1
    if np.std(x1) == 0 or np.std(d) == 0 or (replicate is not None and np.std(replicate) == 0):
        raise ValueError("first value, change (and replicate) must not be constant")
    y = (d > threshold + 1e-9).astype(int)
    if y.min() == y.max():
        raise ValueError(f"threshold {threshold:g} puts all {len(y)} rows in one outcome class")
    if replicate is not None and err_sd is None:
        err_sd = error_sd_from_replicates(x1, replicate)
    a1 = auroc_ci(-x1, y, n_boot=n_boot, seed=seed)
    a_rep = auroc_ci(-replicate, y, n_boot=n_boot, seed=seed) if replicate is not None else None
    m_auc = m_null = r_true = None
    blom = mis = None
    note = ""
    c_model = threshold if resolution is None else math.floor(threshold / resolution + 1e-9) * resolution + resolution / 2
    if err_sd is not None:
        var_x1 = float(np.var(x1, ddof=1))
        var_d = float(np.var(d, ddof=1))
        cov = float(np.cov(x1, d, ddof=1)[0, 1])
        var_t1 = var_x1 - err_sd**2
        var_dt = var_d - 2 * err_sd**2
        if var_t1 > 0:
            blom = blomqvist_slope(x1, x2, err_sd)
        else:
            note = "model and Blomqvist skipped: err_sd >= SD of the first value"
        if var_t1 > 0 and var_dt <= 0:
            note = "model skipped: 2 err_sd^2 >= variance of the recorded change (equal-error model does not fit)"
        elif var_t1 > 0:
            r = (cov + err_sd**2) / math.sqrt(var_t1 * var_dt)
            if -1 < r < 1:
                m = ChangeModel(float(x1.mean()), math.sqrt(var_t1), float(d.mean()), math.sqrt(var_dt), r, err_sd, c_model)
                try:
                    m_auc, m_null, r_true = auc_x1(m), auc_x1(m.null()), r
                    mis = outcome_misclassification(m)
                except ValueError as exc:
                    note = f"model skipped: {exc}"
            else:
                note = "model skipped: implied true correlation outside (-1, 1)"
    return ChangeReport(
        n=len(x1),
        threshold=threshold,
        p_outcome=float(y.mean()),
        mean_x1=float(x1.mean()),
        sd_x1=float(x1.std(ddof=1)),
        mean_change=float(d.mean()),
        sd_change=float(d.std(ddof=1)),
        corr_x1_change=float(np.corrcoef(x1, d)[0, 1]),
        oldham_r=oldham(x1, x2),
        err_sd=err_sd,
        auroc_low_x1=a1,
        auroc_low_replicate=a_rep,
        model_auroc_low_x1=m_auc,
        model_null_auroc_low_x1=m_null,
        model_r_true=r_true,
        blomqvist=blom,
        misclassification=mis,
        n_input=n_input,
        model_threshold=c_model if err_sd is not None else None,
        note=note,
    )

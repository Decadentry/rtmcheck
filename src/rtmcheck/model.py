"""Bivariate-normal measurement model for a thresholded change outcome.

Notation (one patient):

* ``T1``  true value at the first time point (for example overjet at debond),
* ``dT``  true change to the second time point, ``T2 = T1 + dT``,
* ``X1 = T1 + e1`` and ``X2 = T2 + e2`` the recorded values, with independent
  measurement errors ``e1, e2 ~ N(0, err_sd**2)``,
* ``D = X2 - X1`` the recorded change and ``Y = 1[D > threshold]`` the outcome
  (for example "relapse" = overjet increase above 0.7 mm).

Because ``e1`` enters ``X1`` with a plus sign and ``D`` with a minus sign,
``cov(X1, D) = cov(T1, dT) - err_sd**2``. A predictor that contains the first
recorded value is therefore associated with the outcome even when the true change
is unrelated to the true first value ("mathematical coupling", the measurement-error
form of regression to the mean). This module gives closed-form (numerically
integrated) quantities for that model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import stats

__all__ = [
    "ChangeModel",
    "SummaryFit",
    "auc_binormal_threshold",
    "auc_replicate",
    "auc_x1",
    "ceiling_auc",
    "from_summary",
    "null_auc_x1",
    "outcome_misclassification",
]


P_MIN = 1e-6  # outcome probabilities outside (P_MIN, 1 - P_MIN) are treated as degenerate


def auc_binormal_threshold(rho: float, w0: float) -> float:
    """AUROC of a standard-normal score Z for the outcome ``W > w0``.

    ``(Z, W)`` is standard bivariate normal with correlation ``rho``. The AUROC is
    ``P(Z_case > Z_control)``; it is above 0.5 for ``rho > 0`` and equals
    ``1 - auc(-rho)``. Computed by numerical integration on a fine grid
    (absolute error below 1e-6 for ``|rho| < 0.999``).
    """
    if not (math.isfinite(rho) and math.isfinite(w0)):
        raise ValueError("rho and w0 must be finite")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between -1 and 1")
    p_case = float(stats.norm.sf(w0))
    if not P_MIN < p_case < 1 - P_MIN:
        raise ValueError(f"threshold gives a degenerate outcome (probability {p_case:.2g})")
    if rho == 0.0:
        return 0.5
    z = np.linspace(-9.0, 9.0, 12001)
    s = math.sqrt(1.0 - rho * rho)
    cond = stats.norm.cdf((w0 - rho * z) / s)  # P(W <= w0 | Z = z)
    upper = stats.norm.sf((w0 - rho * z) / s)  # P(W > w0 | Z = z), no cancellation in the tail
    phi = stats.norm.pdf(z)
    f_case = phi * upper / p_case
    f_ctrl = phi * cond / (1.0 - p_case)
    dz = z[1] - z[0]
    F_ctrl = np.concatenate([[0.0], np.cumsum((f_ctrl[1:] + f_ctrl[:-1]) * 0.5 * dz)])
    integrand = f_case * F_ctrl
    return float(np.sum((integrand[1:] + integrand[:-1]) * 0.5 * dz))


@dataclass(frozen=True)
class ChangeModel:
    """True-score model for a change outcome.

    Parameters
    ----------
    mu1, sd1:
        Mean and SD of the TRUE first value ``T1``.
    mu_d, sd_d:
        Mean and SD of the TRUE change ``dT``.
    r:
        Correlation between ``T1`` and ``dT`` (0 = true change unrelated to the
        true first value).
    err_sd:
        SD of the independent measurement error at each time point.
    threshold:
        Outcome is ``D > threshold``.
    """

    mu1: float
    sd1: float
    mu_d: float
    sd_d: float
    r: float = 0.0
    err_sd: float = 0.0
    threshold: float = 0.0

    def __post_init__(self) -> None:
        vals = (self.mu1, self.sd1, self.mu_d, self.sd_d, self.r, self.err_sd, self.threshold)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("all model parameters must be finite")
        if self.sd1 <= 0 or self.sd_d <= 0:
            raise ValueError("sd1 and sd_d must be positive")
        if self.err_sd < 0:
            raise ValueError("err_sd must be non-negative")
        if not -1 < self.r < 1:
            raise ValueError("r must lie strictly between -1 and 1")

    # observed moments -------------------------------------------------
    @property
    def var_x1(self) -> float:
        return self.sd1**2 + self.err_sd**2

    @property
    def cov_t1_dt(self) -> float:
        return self.r * self.sd1 * self.sd_d

    @property
    def var_d(self) -> float:
        return self.sd_d**2 + 2 * self.err_sd**2

    @property
    def cov_x1_d(self) -> float:
        return self.cov_t1_dt - self.err_sd**2

    @property
    def corr_x1_d(self) -> float:
        """Observed correlation between the first recorded value and recorded change."""
        return self.cov_x1_d / math.sqrt(self.var_x1 * self.var_d)

    @property
    def reliability_x1(self) -> float:
        """Reliability (true / observed variance) of the first recorded value."""
        return self.sd1**2 / self.var_x1

    @property
    def p_outcome(self) -> float:
        """Probability of the recorded outcome ``D > threshold``."""
        return float(stats.norm.sf((self.threshold - self.mu_d) / math.sqrt(self.var_d)))

    def null(self) -> ChangeModel:
        """The same model with the true change unrelated to the true first value (r = 0).

        True SDs are held fixed, so the recorded SD of the second value changes
        (it no longer reproduces a published value when r was not 0).
        """
        return replace(self, r=0.0)

    def sample(self, n: int, rng: np.random.Generator, resolution: float | None = None) -> dict[str, np.ndarray]:
        """Draw ``n`` patients; optionally round recorded values to ``resolution``.

        Returns a dict with ``t1, dt, x1, x2, x1_rep`` (an independent replicate
        recording of the first value), ``d`` and ``y``.
        """
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        t1 = self.mu1 + self.sd1 * z1
        dt = self.mu_d + self.sd_d * (self.r * z1 + math.sqrt(1 - self.r**2) * z2)
        x1 = t1 + self.err_sd * rng.standard_normal(n)
        x2 = t1 + dt + self.err_sd * rng.standard_normal(n)
        x1_rep = t1 + self.err_sd * rng.standard_normal(n)
        if resolution:
            x1, x2, x1_rep = (np.round(v / resolution) * resolution for v in (x1, x2, x1_rep))
        d = x2 - x1
        y = (d > self.threshold + 1e-9).astype(int)
        return {"t1": t1, "dt": dt, "x1": x1, "x2": x2, "x1_rep": x1_rep, "d": d, "y": y}


def auc_x1(model: ChangeModel) -> float:
    """AUROC of the LOWER first recorded value for the outcome (orientation: lower X1 -> outcome).

    Values above 0.5 mean that patients with a smaller recorded first value are more
    likely to show the recorded change above the threshold.
    """
    w0 = (model.threshold - model.mu_d) / math.sqrt(model.var_d)
    return auc_binormal_threshold(-model.corr_x1_d, w0)


def null_auc_x1(model: ChangeModel) -> float:
    """AUROC of the lower first recorded value produced by measurement error alone (r = 0)."""
    return auc_x1(model.null())


def auc_replicate(model: ChangeModel) -> float:
    """AUROC of the lower value of an INDEPENDENT replicate recording of T1.

    The replicate shares ``T1`` but not ``e1``, so it carries no coupling; its
    AUROC is 0.5 when r = 0.
    """
    var_rep = model.var_x1
    cov = model.cov_t1_dt
    rho = cov / math.sqrt(var_rep * model.var_d)
    w0 = (model.threshold - model.mu_d) / math.sqrt(model.var_d)
    return auc_binormal_threshold(-rho, w0) if rho != 0 else 0.5


def outcome_misclassification(model: ChangeModel) -> dict[str, float]:
    """Agreement between the recorded outcome ``D > c`` and the true outcome ``dT > c``."""
    c = model.threshold
    sd_d_obs = math.sqrt(model.var_d)
    rho = model.sd_d / sd_d_obs
    a = (c - model.mu_d) / model.sd_d
    b = (c - model.mu_d) / sd_d_obs
    p_true = float(stats.norm.sf(a))
    p_obs = float(stats.norm.sf(b))
    for name, pv in (("true", p_true), ("recorded", p_obs)):
        if not P_MIN < pv < 1 - P_MIN:
            raise ValueError(f"threshold gives a degenerate {name} outcome (probability {pv:.2g})")
    if rho >= 1 - 1e-12:
        both = min(p_true, p_obs)
    else:
        both = float(stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([-a, -b]))
    sens = both / p_true
    spec = (1 - p_true - p_obs + both) / (1 - p_true)
    ppv = both / p_obs
    return {
        "p_true": p_true,
        "p_recorded": p_obs,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "share_recorded_positive_truly_positive": ppv,
        "corr_true_recorded_change": rho,
    }


def ceiling_auc(model: ChangeModel) -> float:
    """AUROC for the RECORDED outcome of a predictor that knows the true change exactly.

    No baseline predictor can exceed this unless it exploits the measurement error
    of the first recording (coupling).
    """
    sd_d_obs = math.sqrt(model.var_d)
    rho = model.sd_d / sd_d_obs
    if rho >= 1 - 1e-12:
        return 1.0
    w0 = (model.threshold - model.mu_d) / sd_d_obs
    return auc_binormal_threshold(rho, w0)


@dataclass(frozen=True)
class SummaryFit:
    """Model implied by published summary statistics for one assumed error SD."""

    err_sd: float
    feasible: bool
    model: ChangeModel | None
    sd_d_recorded: float
    corr_x1_x2: float
    corr_x1_d: float
    message: str = ""


def from_summary(
    mean1: float,
    sd1: float,
    mean2: float,
    sd2: float,
    prop_above: float,
    threshold: float,
    err_sd: float,
) -> SummaryFit:
    """Back out a normal model from published means, SDs and the outcome proportion.

    Under normality the recorded change ``D`` has mean ``mean2 - mean1`` and an SD
    fixed by ``P(D > threshold) = prop_above``. Then ``cov(X1, X2)`` follows from
    ``var(D) = var(X1) + var(X2) - 2 cov``. For an assumed error SD the true-score
    parameters are recovered; the fit is infeasible when the assumed error would
    explain more than all of the recorded variance of ``X1`` or of ``D``.

    This is an approximation: recorded clinical measurements are discrete (on a
    measurement grid "> 0.7 mm" means "at least the next grid value") and may be
    skewed, which normal moments ignore. The inversion is also sensitive to the
    outcome proportion when the threshold is close to the mean change: propagate
    the sampling uncertainty of the proportion (see experiments/run_paper.py).
    """
    if not 0 < prop_above < 1:
        raise ValueError("prop_above must lie in (0, 1)")
    mean_d = mean2 - mean1
    zq = stats.norm.isf(prop_above)
    if (threshold - mean_d) * zq <= 0:
        raise ValueError("threshold, mean change and proportion are inconsistent with a normal change")
    if not all(math.isfinite(v) for v in (mean1, sd1, mean2, sd2, prop_above, threshold, err_sd)):
        raise ValueError("all summary inputs must be finite")
    if sd1 <= 0 or sd2 <= 0 or err_sd < 0:
        raise ValueError("SDs must be positive and err_sd non-negative")
    sd_d = (threshold - mean_d) / zq
    cov12 = (sd1**2 + sd2**2 - sd_d**2) / 2
    corr12 = cov12 / (sd1 * sd2)
    if not -1 <= corr12 <= 1:
        raise ValueError(f"summaries inconsistent: implied corr(X1, X2) = {corr12:.3f} lies outside [-1, 1]")
    cov_x1_d = cov12 - sd1**2
    corr_x1_d = cov_x1_d / (sd1 * sd_d)
    var_t1 = sd1**2 - err_sd**2
    var_dt = sd_d**2 - 2 * err_sd**2
    if var_t1 <= 0 or var_dt <= 0:
        return SummaryFit(err_sd, False, None, sd_d, corr12, corr_x1_d, "assumed error SD exceeds the recorded variability")
    cov_t = cov_x1_d + err_sd**2
    r = cov_t / math.sqrt(var_t1 * var_dt)
    if not -1 < r < 1:
        return SummaryFit(err_sd, False, None, sd_d, corr12, corr_x1_d, "implied true correlation outside (-1, 1)")
    m = ChangeModel(mu1=mean1, sd1=math.sqrt(var_t1), mu_d=mean_d, sd_d=math.sqrt(var_dt), r=r, err_sd=err_sd, threshold=threshold)
    return SummaryFit(err_sd, True, m, sd_d, corr12, corr_x1_d)

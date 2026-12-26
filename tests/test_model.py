import math

import numpy as np
import pytest

from rtmcheck.analysis import auroc
from rtmcheck.model import (
    ChangeModel,
    auc_binormal_threshold,
    auc_replicate,
    auc_x1,
    ceiling_auc,
    from_summary,
    null_auc_x1,
    outcome_misclassification,
)


def test_binormal_auc_basic():
    assert auc_binormal_threshold(0.0, 0.3) == 0.5
    a = auc_binormal_threshold(0.4, 0.2)
    assert a > 0.5
    assert auc_binormal_threshold(-0.4, 0.2) == pytest.approx(1 - a, abs=1e-6)
    with pytest.raises(ValueError):
        auc_binormal_threshold(1.0, 0.0)


def test_binormal_auc_matches_monte_carlo():
    rng = np.random.default_rng(0)
    rho, w0 = 0.35, 0.4
    z = rng.standard_normal(400_000)
    w = rho * z + math.sqrt(1 - rho**2) * rng.standard_normal(400_000)
    y = (w > w0).astype(int)
    assert auc_binormal_threshold(rho, w0) == pytest.approx(auroc(z, y), abs=0.003)


def test_coupling_covariance_and_null():
    m = ChangeModel(mu1=2.0, sd1=0.6, mu_d=0.5, sd_d=0.4, r=0.0, err_sd=0.3, threshold=0.7)
    assert m.cov_x1_d == pytest.approx(-0.09)
    assert m.corr_x1_d < 0
    assert null_auc_x1(m) > 0.5
    assert auc_replicate(m) == 0.5
    m0 = ChangeModel(mu1=2.0, sd1=0.6, mu_d=0.5, sd_d=0.4, r=0.0, err_sd=0.0, threshold=0.7)
    assert null_auc_x1(m0) == 0.5


def test_null_auc_increases_with_error():
    vals = [null_auc_x1(ChangeModel(2.0, 0.6, 0.5, 0.4, 0.0, e, 0.7)) for e in (0.05, 0.15, 0.3)]
    assert vals[0] < vals[1] < vals[2]


def test_model_auc_matches_simulation():
    m = ChangeModel(mu1=2.2, sd1=0.65, mu_d=0.5, sd_d=0.45, r=-0.1, err_sd=0.25, threshold=0.7)
    s = m.sample(300_000, np.random.default_rng(1))
    assert np.corrcoef(s["x1"], s["d"])[0, 1] == pytest.approx(m.corr_x1_d, abs=0.01)
    assert auroc(-s["x1"], s["y"]) == pytest.approx(auc_x1(m), abs=0.004)
    assert auroc(-s["x1_rep"], s["y"]) == pytest.approx(auc_replicate(m), abs=0.004)
    assert s["y"].mean() == pytest.approx(m.p_outcome, abs=0.004)


def test_misclassification_and_ceiling():
    m = ChangeModel(2.2, 0.65, 0.5, 0.45, 0.0, 0.0, 0.7)
    mis = outcome_misclassification(m)
    assert mis["sensitivity"] == pytest.approx(1.0) and mis["specificity"] == pytest.approx(1.0)
    assert ceiling_auc(m) == 1.0
    m2 = ChangeModel(2.2, 0.65, 0.5, 0.45, 0.0, 0.25, 0.7)
    s = m2.sample(300_000, np.random.default_rng(2))
    yt = (s["dt"] > 0.7).astype(int)
    mis2 = outcome_misclassification(m2)
    assert mis2["sensitivity"] == pytest.approx(s["y"][yt == 1].mean(), abs=0.006)
    assert mis2["specificity"] == pytest.approx(1 - s["y"][yt == 0].mean(), abs=0.006)
    assert ceiling_auc(m2) == pytest.approx(auroc(s["dt"], s["y"]), abs=0.004)


def test_from_summary_round_trip():
    m = ChangeModel(mu1=2.2, sd1=0.6, mu_d=0.5, sd_d=0.45, r=-0.2, err_sd=0.2, threshold=0.7)
    sd1 = math.sqrt(m.var_x1)
    var_x2 = m.sd1**2 + m.sd_d**2 + 2 * m.cov_t1_dt + m.err_sd**2
    fit = from_summary(m.mu1, sd1, m.mu1 + m.mu_d, math.sqrt(var_x2), m.p_outcome, 0.7, 0.2)
    assert fit.feasible
    assert fit.model.r == pytest.approx(-0.2, abs=1e-6)
    assert fit.model.sd_d == pytest.approx(0.45, abs=1e-6)


def test_from_summary_infeasible_and_errors():
    fit = from_summary(2.22, 0.71, 2.72, 0.81, 0.35, 0.7, 0.6)
    assert not fit.feasible and fit.message
    with pytest.raises(ValueError):
        from_summary(2.22, 0.71, 2.72, 0.81, 1.2, 0.7, 0.1)
    with pytest.raises(ValueError):
        ChangeModel(2, -1, 0, 1)
    with pytest.raises(ValueError):
        ChangeModel(2, 1, 0, 1, r=1.0)


def test_tail_thresholds_are_rejected_not_wrong():
    m = ChangeModel(2, 0.6, 0.5, 0.4, 0.0, 0.25, 4.0)
    with pytest.raises(ValueError):
        auc_x1(m)
    with pytest.raises(ValueError):
        outcome_misclassification(m)
    m2 = ChangeModel(2, 0.6, 0.5, 0.4, 0.0, 0.25, 1.9)  # p ~ 1e-3, still valid
    assert 0.5 < null_auc_x1(m2) < 1

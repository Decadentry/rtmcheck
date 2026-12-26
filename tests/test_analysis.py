import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from rtmcheck.analysis import (
    analyse_change,
    auroc,
    auroc_ci,
    blomqvist_slope,
    error_sd_from_replicates,
    oldham,
)
from rtmcheck.model import ChangeModel


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 500).astype(float)
    y = rng.integers(0, 2, 500)
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))
    with pytest.raises(ValueError):
        auroc(s, np.zeros(500))
    with pytest.raises(ValueError):
        auroc(s, np.full(500, 2))


def test_auroc_ci_contains_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y + rng.standard_normal(300)
    est, lo, hi = auroc_ci(s, y, n_boot=300)
    assert lo < est < hi


def test_oldham_and_blomqvist_remove_coupling():
    m = ChangeModel(2.2, 0.6, 0.0, 0.05, 0.0, 0.3, 0.2)
    s = m.sample(200_000, np.random.default_rng(3))
    naive = np.corrcoef(s["x1"], s["d"])[0, 1]
    assert naive < -0.2
    assert abs(oldham(s["x1"], s["x2"])) < 0.03  # recorded SDs equal when true change variance is small
    b_obs, b_corr = blomqvist_slope(s["x1"], s["x2"], 0.3)
    assert b_obs < -0.15
    assert b_corr == pytest.approx(0.0, abs=0.02)
    with pytest.raises(ValueError):
        blomqvist_slope(s["x1"], s["x2"], 5.0)


def test_error_sd_from_replicates():
    rng = np.random.default_rng(4)
    t = rng.standard_normal(100_000)
    assert error_sd_from_replicates(t + 0.4 * rng.standard_normal(100_000), t + 0.4 * rng.standard_normal(100_000)) == pytest.approx(0.4, abs=0.01)


def test_analyse_change_null_data():
    m = ChangeModel(120, 17, 0, 1.5, 0.0, 3.8, 2.0)
    s = m.sample(20_000, np.random.default_rng(5))
    r = analyse_change(s["x1"], s["x2"], 2.0, replicate=s["x1_rep"], n_boot=200)
    assert r.auroc_low_x1[0] > 0.55
    assert r.auroc_low_replicate[1] < 0.5 < r.auroc_low_replicate[2]
    assert r.err_sd == pytest.approx(3.8, abs=0.1)
    assert r.model_null_auroc_low_x1 == pytest.approx(r.auroc_low_x1[0], abs=0.02)
    assert abs(r.model_r_true) < 0.15


def test_analyse_change_input_checks():
    with pytest.raises(ValueError):
        analyse_change(np.arange(5.0), np.arange(5.0), 0.0)
    x = np.r_[np.arange(20.0), np.nan]
    x2 = np.r_[np.arange(20.0) ** 1.5 / 5, 1.0]
    r = analyse_change(x, x2, float(np.median(x2[:20] - x[:20])), n_boot=50)
    assert r.n == 20


def test_analyse_change_resolution_and_notes():
    m = ChangeModel(120, 17, 0, 1.5, 0.0, 3.8, 2.0)
    s = m.sample(5000, np.random.default_rng(6), resolution=2.0)
    r = analyse_change(s["x1"], s["x2"], 0.0, err_sd=3.8, n_boot=50, resolution=2.0)
    assert r.model_threshold == pytest.approx(1.0)
    r2 = analyse_change(s["x1"], s["x2"], 0.0, err_sd=10.0, n_boot=50)
    assert r2.blomqvist is not None and r2.model_auroc_low_x1 is None and "model skipped" in r2.note
    with pytest.raises(ValueError):
        analyse_change(s["x1"], s["x2"], 1e6, n_boot=50)
    with pytest.raises(ValueError):
        auroc_ci(s["x1"], s["y"], n_boot=0)

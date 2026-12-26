import json

import numpy as np
import pandas as pd
import pytest

from rtmcheck.cli import main
from rtmcheck.nhanes import load_bp
from rtmcheck.simulate import Targets, calibrate, fold_auroc_spread, null_distribution


def test_calibrate_matches_targets_with_rounding():
    t = Targets(2.22, 0.71, 2.72, 0.81, 0.35, 0.7)
    m, mom = calibrate(t, 0.2, resolution=0.5, n=60_000)
    assert np.allclose(mom, [2.22, 0.71, 2.72, 0.81, 0.35], atol=0.02)
    out = null_distribution(m.null(), 300, 40, seed=0, resolution=0.5, ratio_base=(6.18, 1.81, 0.3))
    assert np.nanmedian(out["auc_x1"]) > 0.52
    assert abs(np.nanmedian(out["auc_replicate"]) - 0.5) < 0.04
    assert np.isfinite(out["auc_ratio"]).all()


def test_fold_spread():
    r = fold_auroc_spread(0.74, 300, 0.35, reps=100, seed=1)
    assert 0.03 < r["mean_fold_sd"] < 0.1
    assert r["sd_of_mean"] < r["mean_fold_sd"]


def test_cli_paper_and_summary(capsys):
    assert main(["paper", "--json", "--err-sd", "0", "0.2"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["null_auroc_low_x1"] == pytest.approx(0.5)
    assert rows[1]["null_auroc_low_x1"] > 0.5
    assert main(["summary", "--mean1", "2", "--sd1", "0.7", "--mean2", "2.5", "--sd2", "0.8", "--prop", "0.35", "--threshold", "0.7"]) == 0
    assert "err_sd" in capsys.readouterr().out


def test_cli_scenario(capsys):
    assert main(["scenario", "--mu1", "2", "--sd1", "0.6", "--mu-d", "0.5", "--sd-d", "0.4", "--err-sd", "0.3", "--threshold", "0.7", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)[0]
    assert out["auroc_low_replicate"] == 0.5 and out["null_auroc_low_x1"] > 0.5


def test_cli_errors(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["summary", "--mean1", "2", "--sd1", "0.7", "--mean2", "2.5", "--sd2", "0.8", "--prop", "1.5", "--threshold", "0.7"])
    f = tmp_path / "d.csv"
    pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0)[::-1]}).to_csv(f, index=False)
    assert main(["analyse", str(f), "--before", "a", "--after", "zz", "--threshold", "0"]) == 2
    assert "not in" in capsys.readouterr().err
    assert main(["analyse", str(tmp_path / "missing.csv"), "--before", "a", "--after", "b", "--threshold", "0"]) == 2
    assert main(["scenario", "--mu1", "2", "--sd1", "-1", "--mu-d", "0", "--sd-d", "1", "--threshold", "0"]) == 2


def test_cli_analyse(tmp_path, capsys):
    rng = np.random.default_rng(0)
    t = rng.normal(2, 0.6, 400)
    df = pd.DataFrame({"a": t + rng.normal(0, 0.3, 400), "b": t + 0.5 + rng.normal(0, 0.3, 400), "rep": t + rng.normal(0, 0.3, 400)})
    f = tmp_path / "d.csv"
    df.to_csv(f, index=False)
    assert main(["analyse", str(f), "--before", "a", "--after", "b", "--threshold", "0.7", "--replicate", "rep", "--n-boot", "100", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 400 and out["err_sd"] > 0


def test_nhanes_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bp(tmp_path)


def test_cli_degenerate_and_inconsistent(capsys):
    assert main(["scenario", "--mu1", "2", "--sd1", "0.6", "--mu-d", "0.5", "--sd-d", "0.4", "--threshold", "8"]) == 2
    assert "degenerate" in capsys.readouterr().err
    assert main(["summary", "--mean1", "2.22", "--sd1", "0.1", "--mean2", "2.72", "--sd2", "0.1", "--prop", "0.35", "--threshold", "0.7"]) == 2
    assert "inconsistent" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["paper", "--err-sd", "nan"])
    with pytest.raises(SystemExit):
        main(["analyse", "x.csv", "--before", "a", "--after", "b", "--threshold", "0", "--n-boot", "0"])


def test_cli_analyse_example_and_constant(tmp_path, capsys):
    from pathlib import Path

    ex = Path(__file__).resolve().parents[1] / "examples" / "mydata.csv"
    assert main(["analyse", str(ex), "--before", "debond", "--after", "discharge", "--threshold", "0.7", "--replicate", "debond_rep",
                 "--resolution", "0.1", "--n-boot", "50", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model_threshold"] == pytest.approx(0.75)
    f = tmp_path / "c.csv"
    pd.DataFrame({"a": np.ones(30), "b": np.arange(30.0)}).to_csv(f, index=False)
    assert main(["analyse", str(f), "--before", "a", "--after", "b", "--threshold", "5"]) == 2
    assert "constant" in capsys.readouterr().err
    g = tmp_path / "t.csv"
    pd.DataFrame({"a": ["x"] * 30, "b": np.arange(30.0)}).to_csv(g, index=False)
    assert main(["analyse", str(g), "--before", "a", "--after", "b", "--threshold", "5"]) == 2
    assert "not numeric" in capsys.readouterr().err

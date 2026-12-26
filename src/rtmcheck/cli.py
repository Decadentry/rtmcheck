"""Command-line interface: ``rtmcheck summary|scenario|analyse|paper``."""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

from . import __version__
from .analysis import analyse_change
from .model import (
    ChangeModel,
    auc_replicate,
    auc_x1,
    ceiling_auc,
    from_summary,
    null_auc_x1,
    outcome_misclassification,
)

# Liu, Vassis et al. Prog Orthod 2026 (doi:10.1186/s40510-026-00659-6), Table 3 and Results:
# overjet at debond 2.22 +/- 0.71 mm, at discharge 2.72 +/- 0.81 mm, relapse (increase > 0.7 mm) in 106/300 = 35%.
PAPER = {"mean1": 2.22, "sd1": 0.71, "mean2": 2.72, "sd2": 0.81, "prop": 106 / 300, "threshold": 0.7}
DEFAULT_ERRS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]


def _finite(x: str) -> float:
    try:
        v = float(x)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {x}") from exc
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError("must be a finite number")
    return v


def _positive(x: str) -> float:
    v = _finite(x)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _strict_positive(x: str) -> float:
    v = _finite(x)
    if v <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return v


def _nboot(x: str) -> int:
    try:
        v = int(x)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def _clean(o):
    """Replace NaN/inf by None and numpy scalars by Python numbers, recursively (strict JSON)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _prop(x: str) -> float:
    v = _finite(x)
    if not 0 < v < 1:
        raise argparse.ArgumentTypeError("must lie in (0, 1)")
    return v


def summary_rows(mean1: float, sd1: float, mean2: float, sd2: float, prop: float, threshold: float, errs: list[float]) -> list[dict]:
    rows = []
    for e in errs:
        f = from_summary(mean1, sd1, mean2, sd2, prop, threshold, e)
        row: dict = {"err_sd": e, "feasible": f.feasible, "sd_change_recorded": f.sd_d_recorded, "corr_x1_change": f.corr_x1_d}
        if f.feasible and f.model is not None:
            m = f.model
            mis = outcome_misclassification(m)
            row.update(
                reliability_x1=m.reliability_x1,
                r_true=m.r,
                auroc_low_x1=auc_x1(m),
                null_auroc_low_x1=null_auc_x1(m),
                auroc_low_replicate=auc_replicate(m),
                p_true_change_above=mis["p_true"],
                sensitivity_recorded_outcome=mis["sensitivity"],
                specificity_recorded_outcome=mis["specificity"],
                ppv_recorded_outcome=mis["ppv"],
                ceiling_auroc=ceiling_auc(m),
            )
        else:
            row["note"] = f.message
        rows.append(row)
    return rows


def _print_rows(rows: list[dict], as_json: bool) -> None:
    if as_json:
        print(json.dumps(_clean(rows), indent=2, allow_nan=False))
        return
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rtmcheck", description="Measurement-error / regression-to-the-mean checks for a thresholded change. Research and education use only.")
    ap.add_argument("--version", action="version", version=f"rtmcheck {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("summary", help="scenario table from published means/SDs and the outcome proportion")
    for k in ("mean1", "sd1", "mean2", "sd2"):
        s.add_argument(f"--{k}", type=_finite, required=True)
    s.add_argument("--prop", type=_prop, required=True, help="proportion with recorded change above the threshold")
    s.add_argument("--threshold", type=_finite, required=True)
    s.add_argument("--err-sd", type=_positive, nargs="+", default=DEFAULT_ERRS, help="assumed measurement-error SDs")
    s.add_argument("--json", action="store_true")

    p = sub.add_parser("paper", help="summary table for Liu, Vassis et al. Prog Orthod 2026 (overjet relapse > 0.7 mm)")
    p.add_argument("--err-sd", type=_positive, nargs="+", default=DEFAULT_ERRS)
    p.add_argument("--json", action="store_true")

    c = sub.add_parser("scenario", help="quantities for one true-score model")
    c.add_argument("--mu1", type=_finite, required=True)
    c.add_argument("--sd1", type=_finite, required=True, help="SD of the TRUE first value")
    c.add_argument("--mu-d", type=_finite, required=True)
    c.add_argument("--sd-d", type=_finite, required=True, help="SD of the TRUE change")
    c.add_argument("--r", type=_finite, default=0.0, help="correlation of true first value and true change")
    c.add_argument("--err-sd", type=_positive, default=0.0)
    c.add_argument("--threshold", type=_finite, required=True)
    c.add_argument("--json", action="store_true")

    a = sub.add_parser("analyse", help="checks on a CSV with before/after columns")
    a.add_argument("csv")
    a.add_argument("--before", required=True)
    a.add_argument("--after", required=True)
    a.add_argument("--threshold", type=_finite, required=True)
    a.add_argument("--replicate", help="column with an independent second recording of the first value")
    a.add_argument("--err-sd", type=_positive)
    a.add_argument("--resolution", type=_strict_positive, help="recording grid (e.g. 0.1 mm, 2 mmHg); the model then uses the midpoint threshold")
    a.add_argument("--n-boot", type=_nboot, default=1000)
    a.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "paper":
            _print_rows(summary_rows(PAPER["mean1"], PAPER["sd1"], PAPER["mean2"], PAPER["sd2"], PAPER["prop"], PAPER["threshold"], args.err_sd), args.json)
        elif args.cmd == "summary":
            if args.sd1 <= 0 or args.sd2 <= 0:
                raise ValueError("--sd1 and --sd2 must be positive")
            _print_rows(summary_rows(args.mean1, args.sd1, args.mean2, args.sd2, args.prop, args.threshold, args.err_sd), args.json)
        elif args.cmd == "scenario":
            m = ChangeModel(args.mu1, args.sd1, args.mu_d, args.sd_d, args.r, args.err_sd, args.threshold)
            out = {"p_recorded_outcome": m.p_outcome, "corr_x1_change": m.corr_x1_d, "reliability_x1": m.reliability_x1, "auroc_low_x1": auc_x1(m),
                   "null_auroc_low_x1": null_auc_x1(m), "auroc_low_replicate": auc_replicate(m), "ceiling_auroc": ceiling_auc(m), **outcome_misclassification(m)}
            _print_rows([out], args.json)
        elif args.cmd == "analyse":
            df = pd.read_csv(args.csv)
            cols = [args.before, args.after] + ([args.replicate] if args.replicate else [])
            for col in cols:
                if col not in df.columns:
                    raise ValueError(f"column '{col}' not in {args.csv}")
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"column '{col}' is not numeric ({exc})") from exc
            rep = df[args.replicate].to_numpy(float) if args.replicate else None
            r = analyse_change(df[args.before].to_numpy(float), df[args.after].to_numpy(float), args.threshold, rep, args.err_sd,
                               n_boot=args.n_boot, resolution=args.resolution)
            d = r.to_dict()
            if r.n < r.n_input:
                print(f"rtmcheck: note: {r.n_input - r.n} of {r.n_input} rows dropped (missing values)", file=sys.stderr)
            if args.json:
                print(json.dumps(_clean(d), indent=2, allow_nan=False))
            else:
                for k, v in d.items():
                    print(f"{k}: {v}")
    except BrokenPipeError:
        return 0
    except (ValueError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"rtmcheck: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

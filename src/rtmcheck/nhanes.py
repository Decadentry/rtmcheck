"""NHANES 2013-2014 repeated blood-pressure readings: a real data set with small true change.

Three systolic readings (BPXSY1-3) are taken about 30 seconds apart at one visit, so
the true blood pressure changes little between reading 1 and reading 2 (an alerting reaction at reading 1
is a real change). Much of any ability
of reading 1 to "predict" an increase from reading 1 to reading 2 is therefore
measurement error shared by predictor and outcome. Reading 3 is an independent
replicate of the same occasion and carries no such coupling.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["load_bp", "thresholds_table"]


def load_bp(data_dir: str | Path = "data", min_age: int = 18) -> pd.DataFrame:
    """Adults with all three systolic readings: columns ``seqn, age, sbp1, sbp2, sbp3``.

    Requires ``data/BPX_H.xpt`` and ``data/DEMO_H.xpt`` (scripts/download_nhanes_bp.py).
    """
    d = Path(data_dir)
    bpx = d / "BPX_H.xpt"
    demo = d / "DEMO_H.xpt"
    if not bpx.exists() or not demo.exists():
        raise FileNotFoundError(f"missing {bpx} or {demo}; run: python scripts/download_nhanes_bp.py")
    b = pd.read_sas(bpx, format="xport")[["SEQN", "BPXSY1", "BPXSY2", "BPXSY3"]]
    g = pd.read_sas(demo, format="xport")[["SEQN", "RIDAGEYR"]]
    df = b.merge(g, on="SEQN", how="inner")
    df = df.rename(columns={"SEQN": "seqn", "RIDAGEYR": "age", "BPXSY1": "sbp1", "BPXSY2": "sbp2", "BPXSY3": "sbp3"})
    df = df[(df["age"] >= min_age)].dropna(subset=["sbp1", "sbp2", "sbp3"])
    df["seqn"] = df["seqn"].astype(int)
    return df[["seqn", "age", "sbp1", "sbp2", "sbp3"]].reset_index(drop=True).astype({"age": float, "sbp1": float, "sbp2": float, "sbp3": float})


def thresholds_table(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Proportion with reading-2 minus reading-1 above each threshold."""
    d = df["sbp2"].to_numpy() - df["sbp1"].to_numpy()
    return pd.DataFrame({"threshold": thresholds, "p": [float(np.mean(d > t)) for t in thresholds]})

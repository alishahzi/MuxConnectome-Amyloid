#!/usr/bin/env python3
"""Compute calibration summaries and decision curves.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts.common import COHORTS, add_run_arg, load_config, module_dir, run_dir, write_csv
from scripts.stats import ALL_SETS, load_oof


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int) -> list[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = ids == b
        n = int(m.sum())
        k = int(y[m].sum())
        lo, hi = wilson(k, n)
        rows.append({"bin": b + 1, "bin_low": edges[b], "bin_high": edges[b + 1], "n": n,
                     "mean_predicted": float(p[m].mean()) if n else np.nan,
                     "observed": k / n if n else np.nan, "observed_ci_low": lo, "observed_ci_high": hi})
    return rows


def net_benefit(y: np.ndarray, p: np.ndarray, t: float) -> float:
    pred = p >= t
    n = len(y)
    return float(((pred & (y == 1)).sum() - (pred & (y == 0)).sum() * t / (1 - t)) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]
    n_bins = int(st["calibration_bins"])
    thresholds = [float(t) for t in st["decision_thresholds"]]

    for cohort in COHORTS:
        out = module_dir(run, cohort, "09_calibration_decision")
        oof = load_oof(run, cohort)
        strata_file = run / cohort / "08_stratified" / "strata_assignment.csv"
        if strata_file.exists():
            oof = oof.merge(pd.read_csv(strata_file)[["row_index", "risk", "stage"]], on="row_index")
        sets = [s for s in ALL_SETS if s in oof.columns]
        groups = [("All", np.ones(len(oof), bool))]
        if "risk" in oof:
            groups += [(r, (oof.risk == r).to_numpy()) for r in ["Low", "Indeterminate", "High"]]
            groups += [(g, (oof.stage == g).to_numpy()) for g in ["CN", "MCI", "Dementia"]]

        cal = []
        for name, mask in groups:
            d = oof[mask]
            y = d.y_true.to_numpy(int)
            for s in sets:
                cal += [{"group": name, "model": s} | r for r in calibration_bins(y, d[s].to_numpy(float), n_bins)]
        write_csv(pd.DataFrame(cal), out / "calibration_bins.csv")

        y = oof.y_true.to_numpy(int)
        prev = y.mean()
        dc = []
        for t in thresholds:
            dc.append({"threshold": t, "model": "treat_all", "net_benefit": float(prev - (1 - prev) * t / (1 - t))})
            dc.append({"threshold": t, "model": "treat_none", "net_benefit": 0.0})
            for s in sets:
                dc.append({"threshold": t, "model": s, "net_benefit": net_benefit(y, oof[s].to_numpy(float), t)})
        dc = pd.DataFrame(dc)
        write_csv(dc, out / "decision_curve.csv")
        piv = dc.pivot(index="threshold", columns="model", values="net_benefit")
        print(f"\n[{cohort}] net benefit at selected thresholds:")
        print(piv.loc[[t for t in [0.2, 0.3, 0.4, 0.5, 0.6] if t in piv.index],
                      ["treat_all"] + [s for s in sets]].round(3).to_string())


if __name__ == "__main__":
    main()

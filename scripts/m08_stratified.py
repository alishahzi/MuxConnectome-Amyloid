#!/usr/bin/env python3
"""Evaluate prediction within plasma-risk and diagnostic-stage strata.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts.common import COHORTS, add_run_arg, load_cohort, load_config, module_dir, run_dir, save_json, write_csv
from scripts.stats import ALL_SETS, CONTRASTS, holm, load_oof, model_metrics, paired_table

RISK = ["Low", "Indeterminate", "High"]
STAGE = {"CN": "CN", "MCI": "MCI", "AD": "Dementia"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]
    n_boot, seed, n_bins = int(st["n_boot"]), int(st["seed"]), int(st["calibration_bins"])
    plasma_cols = list(cfg["predictors"]["plasma"])
    apoe = cfg["columns"]["apoe4"]

    for cohort in COHORTS:
        out = module_dir(run, cohort, "08_stratified")
        oof = load_oof(run, cohort)
        sets = [s for s in ALL_SETS if s in oof.columns]
        coh = load_cohort(run, cohort).set_index("row_index").loc[oof.row_index]
        q1, q2 = oof.plasma.quantile([1 / 3, 2 / 3]).to_numpy()
        oof["risk"] = np.select([oof.plasma <= q1, oof.plasma >= q2], ["Low", "High"], default="Indeterminate")
        oof["stage"] = coh[cfg["columns"]["diagnosis"]].map(STAGE).to_numpy()
        oof["plasma_measured"] = coh[plasma_cols].notna().all(axis=1).to_numpy()
        oof["plasma_none"] = coh[plasma_cols].isna().all(axis=1).to_numpy()
        write_csv(oof[["row_index", "fold", "y_true", "risk", "stage", "plasma_measured", "plasma_none"]],
                  out / "strata_assignment.csv")
        save_json({"q1_3": float(q1), "q2_3": float(q2), "source": "pooled out-of-fold Plasma RF risk"},
                  out / "cutpoints.json")

        groups = [(r, oof.risk == r) for r in RISK] + [(s, oof.stage == s) for s in STAGE.values()]
        if not oof.plasma_measured.all():
            groups += [("Plasma measured", oof.plasma_measured), ("Plasma not measured", oof.plasma_none),
                       ("Indeterminate, plasma measured", (oof.risk == "Indeterminate") & oof.plasma_measured)]
        metrics, paired = [], []
        for name, mask in groups:
            d = oof[mask.to_numpy()]
            if d.y_true.nunique() < 2:
                continue
            metrics.append(model_metrics(d, sets, n_boot, seed, group=name, n_bins=n_bins))
            paired.append(paired_table(d, sets, CONTRASTS, n_boot, seed, group=name))
        metrics = pd.concat(metrics, ignore_index=True)
        paired = pd.concat(paired, ignore_index=True)

        paired["p_holm_risk_stage"] = np.nan
        paired["p_holm_risk"] = np.nan
        for (contrast, metric), g in paired.groupby(["contrast", "metric"]):
            six = g[g.group.isin(RISK + list(STAGE.values()))]
            if len(six) == 6:
                paired.loc[six.index, "p_holm_risk_stage"] = holm(six.p)
            three = g[g.group.isin(RISK)]
            if len(three) == 3:
                paired.loc[three.index, "p_holm_risk"] = holm(three.p)
        write_csv(metrics, out / "stratum_metrics.csv")
        write_csv(paired, out / "stratum_paired.csv")

        miss = []
        for name in RISK:
            c = coh[(oof.risk == name).to_numpy()]
            rec = {"stratum": name, "n": len(c), "n_positive": int(c.amyloid_y.sum()),
                   "all_plasma_missing": int(c[plasma_cols].isna().all(axis=1).sum()),
                   "apoe4_missing": int(c[apoe].isna().sum())}
            rec |= {f"{v}_missing": int(c[v].isna().sum()) for v in plasma_cols}
            miss.append(rec)
        write_csv(pd.DataFrame(miss), out / "missingness_by_stratum.csv")

        print(f"\n[{cohort}] risk cut-points {q1:.3f} / {q2:.3f}")
        fp = paired[(paired.contrast == "F - P") & (paired.metric == "auroc")]
        fpd = paired[(paired.contrast == "F - PD") & (paired.metric == "auroc")]
        for _, r in fp.iterrows():
            o = fpd[fpd.group == r.group]
            extra = f" | F - PD {o.difference.iloc[0]:+.3f} p={o.p.iloc[0]:.3f}" if len(o) else ""
            holm_txt = f" Holm6={r.p_holm_risk_stage:.3f}" if np.isfinite(r.p_holm_risk_stage) else ""
            print(f"  {r.group:<31} n={r.n:<4} F - P {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] "
                  f"p={r.p:.3f}{holm_txt}{extra}")
        print(pd.DataFrame(miss)[["stratum", "n", "n_positive", "all_plasma_missing", "apoe4_missing"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize out-of-fold random forest performance with bootstrap intervals.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import COHORTS, add_run_arg, load_config, module_dir, run_dir, write_csv
from scripts.stats import ALL_SETS, DISPLAY, load_oof, model_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]

    for cohort in COHORTS:
        out = module_dir(run, cohort, "06_performance")
        oof = load_oof(run, cohort)
        sets = [s for s in ALL_SETS if s in oof.columns]
        m = model_metrics(oof, sets, int(st["n_boot"]), int(st["seed"]), n_bins=int(st["calibration_bins"]), full_ci=True)
        write_csv(m, out / "rf_pooled_metrics.csv")
        cvs = run / cohort / "05_models" / "cv_summary.csv"
        if cvs.exists():
            shutil.copy(cvs, out / "cv_summary.csv")

        print(f"\n[{cohort}] n={len(oof)}, prevalence {oof.y_true.mean():.3f}; pooled RF out-of-fold:")
        for _, r in m.iterrows():
            print(f"  {DISPLAY[r.model]:<40} auROC {r.auroc:.3f} ({r.auroc_ci_low:.3f}-{r.auroc_ci_high:.3f})  "
                  f"auPRC {r.auprc:.3f}  BACC {r.balanced_accuracy:.3f}  MCC {r.mcc:.3f}  "
                  f"Brier {r.brier:.3f}  ECE {r.ece:.3f}")
        missing = [s for s in ALL_SETS if s not in oof.columns]
        if missing:
            print(f"  (not yet available: {', '.join(missing)})")


if __name__ == "__main__":
    main()

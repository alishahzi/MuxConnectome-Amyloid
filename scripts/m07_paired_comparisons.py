#!/usr/bin/env python3
"""Compare predictor sets using paired bootstrap resampling.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.common import COHORTS, add_run_arg, load_config, module_dir, run_dir, write_csv
from scripts.stats import ALL_SETS, CONTRASTS, load_oof, paired_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]

    for cohort in COHORTS:
        out = module_dir(run, cohort, "07_paired_comparisons")
        oof = load_oof(run, cohort)
        sets = [s for s in ALL_SETS if s in oof.columns]
        t = paired_table(oof, sets, CONTRASTS, int(st["n_boot"]), int(st["seed"]))
        write_csv(t, out / "paired_comparisons.csv")
        print(f"\n[{cohort}] paired differences (A - B), 95% CI, p:")
        for _, r in t.iterrows():
            p = f"{r.p:.3f}" if r.p > 0 else f"<{2 / int(st['n_boot']):.3f}"
            print(f"  {r.contrast:<9} {r.metric:<6} {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={p}")


if __name__ == "__main__":
    main()

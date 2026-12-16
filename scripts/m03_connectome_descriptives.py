#!/usr/bin/env python3
"""Summarize amyloid-group connectome differences for Figures 2 and S1.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts.common import COHORTS, add_run_arg, load_cohort, load_config, module_dir, run_dir, write_csv
from scripts.connectome import LAYERS, dmri_layers, mri_standardization, msn_layer, region_table


def cohen_d(x1, x0) -> float:
    x1 = pd.to_numeric(pd.Series(x1), errors="coerce").dropna().to_numpy(float)
    x0 = pd.to_numeric(pd.Series(x0), errors="coerce").dropna().to_numpy(float)
    if len(x1) < 2 or len(x0) < 2:
        return np.nan
    pooled = np.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1)) / (len(x1) + len(x0) - 2))
    return float((x1.mean() - x0.mean()) / pooled) if pooled > 0 else np.nan


def effects(long: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in long.groupby(keys, sort=False):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for m in metrics:
            rec[f"{m}_d"] = cohen_d(g.loc[g.y == 1, m], g.loc[g.y == 0, m])
            rec[f"{m}_mean_Apos"] = float(g.loc[g.y == 1, m].mean())
            rec[f"{m}_mean_Aneg"] = float(g.loc[g.y == 0, m].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    regions = region_table(cfg)

    for cohort in COHORTS:
        src = run / cohort / "02_connectome"
        out = module_dir(run, cohort, "03_connectome_descriptives")
        feat = pd.read_csv(src / "connectome_features.csv")

        glob_cols = [c for c in feat.columns if c.startswith("CONN_") and not any(k in c for k in ["_node_", "_system_", "MULTIPLEX"])]
        g_rows = []
        for c in glob_cols:
            layer = c.split("_")[1]
            g_rows.append({"feature": c, "layer": layer, "measure": c[len(f"CONN_{layer}_"):],
                           "d": cohen_d(feat.loc[feat.y == 1, c], feat.loc[feat.y == 0, c])})
        write_csv(pd.DataFrame(g_rows), out / "global_effects.csv")

        write_csv(effects(pd.read_csv(src / "node_long.csv"), ["layer", "node", "region", "hemisphere", "system"],
                          ["strength", "degree", "mean_weight"]), out / "node_effects.csv")
        write_csv(effects(pd.read_csv(src / "pair_long.csv"), ["layer", "system_1", "system_2", "pair"],
                          ["mean_weight", "density"]), out / "pair_effects.csv")
        write_csv(effects(pd.read_csv(src / "coupling_long.csv"), ["layer_pair", "scope"], ["coupling"]),
                  out / "coupling_effects.csv")

        df = load_cohort(run, cohort)
        mean, sd = mri_standardization(df, regions)
        sums = {(L, y): np.zeros((84, 84)) for L in LAYERS for y in (0, 1)}
        counts = df.amyloid_y.value_counts().to_dict()
        for _, row in df.iterrows():
            layers = {"MSN": msn_layer(row, regions, mean, sd)} | dmri_layers(row, cfg)
            for L in LAYERS:
                sums[(L, int(row.amyloid_y))] += layers[L]
        np.savez_compressed(out / "group_mean_matrices.npz",
                            **{f"{L}_{'Apos' if y else 'Aneg'}": sums[(L, y)] / counts[y] for L in LAYERS for y in (0, 1)},
                            region=regions.region.to_numpy(), system=regions.system.to_numpy())

        ne = pd.read_csv(out / "node_effects.csv")
        top = ne.reindex(ne.strength_d.abs().sort_values(ascending=False).index).head(5)
        print(f"[{cohort}] largest |d| regional strength effects:")
        print(top[["layer", "region", "system", "strength_d"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

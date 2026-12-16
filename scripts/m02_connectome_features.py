#!/usr/bin/env python3
"""Extract whole-cohort connectome features for descriptive analyses.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts.common import COHORTS, add_run_arg, load_cohort, load_config, module_dir, run_dir, save_json, write_csv
from scripts.connectome import (DMRI_LAYERS, connectome_file, dmri_layers, load_matrix, mri_standardization,
                                region_table, subject_features, sym)


def homologue_check(strength: np.ndarray, regions: pd.DataFrame) -> dict:
    """Correlation of mean NOS node strength between left and right homologous regions.
    A correct region order gives values close to 1."""
    base = regions.region.str.replace(r"^(Left|Right)_", "", regex=True)
    left = regions[regions.hemisphere == "left"].assign(base=base)
    right = regions[regions.hemisphere == "right"].assign(base=base)
    m = left.merge(right, on="base", suffixes=("_l", "_r"))
    cort = m.mri_feature_type_l == "cortical_thickness"
    r = lambda sel: float(np.corrcoef(strength[m.node_l[sel]], strength[m.node_r[sel]])[0, 1])
    return {"cortical_r": r(cort), "subcortical_r": r(~cort), "n_pairs": int(len(m))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    regions = region_table(cfg)

    for cohort in COHORTS:
        df = load_cohort(run, cohort)
        out = module_dir(run, cohort, "02_connectome")
        missing_mri = [c for c in regions.mri_feature if c not in df.columns]
        if missing_mri:
            raise SystemExit(f"MRI morphometry columns missing: {missing_mri}")
        write_csv(regions, out / "regions.csv")

        mean, sd = mri_standardization(df, regions)
        rows, node_long, pair_long, coup_long = [], [], [], []
        nos_strength = np.zeros(84)
        topo_mismatch = {L: 0 for L in DMRI_LAYERS[1:]}
        for _, row in df.iterrows():
            dm = dmri_layers(row, cfg)
            nos_strength += dm["NOS"].sum(1)
            nos_nz = sym(load_matrix(connectome_file(row, cfg, "NOS"))) > 0  # before thresholding
            for L in topo_mismatch:  # scalar layers must share the NOS topology
                raw = sym(load_matrix(connectome_file(row, cfg, L))) > 0
                topo_mismatch[L] += int((raw & ~nos_nz).sum() + (~raw & nos_nz).sum())
            feats, longs = subject_features(row, cfg, regions, mean, sd, dmri=dm, keep_long=True)
            ids = {"row_index": int(row.row_index), "y": int(row.amyloid_y)}
            rows.append(ids | feats)
            node_long += [ids | r for r in longs["node"]]
            pair_long += [ids | r for r in longs["pair"]]
            coup_long += [ids | r for r in longs["coupling"]]

        feat = pd.DataFrame(rows)
        conn_cols = [c for c in feat.columns if c.startswith("CONN_")]
        all_missing = [c for c in conn_cols if feat[c].isna().all()]
        write_csv(feat, out / "connectome_features.csv")
        write_csv(pd.DataFrame(node_long), out / "node_long.csv")
        write_csv(pd.DataFrame(pair_long), out / "pair_long.csv")
        write_csv(pd.DataFrame(coup_long), out / "coupling_long.csv")

        homol = homologue_check(nos_strength / len(df), regions)
        checks = {
            "n_participants": int(len(df)),
            "n_connectome_features": len(conn_cols),
            "by_family": {
                "node": sum("_node_" in c for c in conn_cols),
                "system_pair": sum("_system_" in c for c in conn_cols),
                "coupling": sum(c.startswith("CONN_MULTIPLEX_") for c in conn_cols),
                "global": sum(not any(k in c for k in ["_node_", "_system_", "MULTIPLEX"]) for c in conn_cols),
            },
            "features_all_missing": all_missing,
            "features_with_any_missing": int(feat[conn_cols].isna().any().sum()),
            "homologue_nos_strength": homol,
            "scalar_vs_nos_topology_mismatched_edges": topo_mismatch,
            "msn_standardization": "whole cohort (descriptive use only; models use outer-training standardization in m04)",
        }
        save_json(checks, out / "checks.json")
        ok = homol["cortical_r"] > 0.9 and homol["subcortical_r"] > 0.9 and not all_missing \
            and all(v == 0 for v in topo_mismatch.values())
        print(f"[{cohort}] n={len(df)}, features={len(conn_cols)} {checks['by_family']}, "
              f"homologue r: cortical {homol['cortical_r']:.3f}, subcortical {homol['subcortical_r']:.3f}, "
              f"topology mismatches {topo_mismatch} -> {'OK' if ok else 'CHECK FAILED'}")
        if not ok:
            raise SystemExit("Connectome checks failed; see checks.json")


if __name__ == "__main__":
    main()

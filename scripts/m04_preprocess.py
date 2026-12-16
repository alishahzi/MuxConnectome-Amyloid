#!/usr/bin/env python3
"""Fit outer-fold preprocessing and prepare the five predictor sets.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from scripts.common import (COHORTS, PREDICTOR_SETS, add_run_arg, encode_features, load_cohort, load_config,
                            load_folds, module_dir, predictor_columns, run_dir, write_csv)
from scripts.connectome import dmri_layers, mri_standardization, region_table, subject_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    regions = region_table(cfg)

    for cohort in COHORTS:
        df = load_cohort(run, cohort)
        folds = load_folds(run, cohort)
        assert (folds.row_index.to_numpy() == df.row_index.to_numpy()).all()
        out = module_dir(run, cohort, "04_preprocessed")
        y = df.amyloid_y.to_numpy(int)
        print(f"[{cohort}] loading dMRI layers for {len(df)} participants")
        dmri = [dmri_layers(row, cfg) for _, row in df.iterrows()]  # independent of the fold

        conn_cols = None
        summary = []
        for k in sorted(folds.fold.unique()):
            te = folds.fold.to_numpy() == k
            tr = ~te
            # Fit once on outer-training participants, before inner model selection.
            mean, sd = mri_standardization(df.loc[tr], regions)
            conn = pd.DataFrame([subject_features(row, cfg, regions, mean, sd, dmri=dmri[i])
                                 for i, (_, row) in enumerate(df.iterrows())])
            conn_cols = conn_cols or list(conn.columns)
            assert list(conn.columns) == conn_cols
            conn.insert(0, "row_index", df.row_index.to_numpy())
            conn.to_csv(out / f"connectome_fold_{k}.csv.gz", index=False, compression="gzip")
            data = pd.concat([df.reset_index(drop=True), conn.drop(columns="row_index")], axis=1)

            for set_key in PREDICTOR_SETS:
                cols = predictor_columns(cfg, set_key, conn_cols)
                X = encode_features(data, cols)
                empty = [c for c in cols if X.loc[tr, c].isna().all()]
                if empty:
                    raise SystemExit(f"{cohort} fold {k} {set_key}: predictors missing for all training participants: {empty[:5]}")
                imp = SimpleImputer(strategy="median").fit(X.loc[tr])
                sc = StandardScaler().fit(imp.transform(X.loc[tr]))
                arrays = {
                    "X_train": sc.transform(imp.transform(X.loc[tr])),
                    "X_test": sc.transform(imp.transform(X.loc[te])),
                    "y_train": y[tr], "y_test": y[te],
                    "train_index": df.row_index.to_numpy()[tr], "test_index": df.row_index.to_numpy()[te],
                }
                if set_key == "plasma_d":
                    arrays |= {"X_train_raw": X.loc[tr].to_numpy(float), "X_test_raw": X.loc[te].to_numpy(float)}
                sdir = out / set_key
                sdir.mkdir(exist_ok=True)
                np.savez_compressed(sdir / f"fold_{k}.npz", **arrays)
                (sdir / "feature_columns.txt").write_text("\n".join(cols) + "\n", encoding="utf-8")
                summary.append({"set": set_key, "fold": int(k), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                                "pos_train": int(y[tr].sum()), "pos_test": int(y[te].sum()), "n_predictors": len(cols),
                                "missing_cells_train": int(X.loc[tr].isna().sum().sum())})
            print(f"  fold {k}: done")
        s = pd.DataFrame(summary)
        write_csv(s, out / "summary.csv")
        print(s.groupby("set", sort=False).agg(n_predictors=("n_predictors", "first"),
                                               n_test=("n_test", "sum")).to_string())


if __name__ == "__main__":
    main()

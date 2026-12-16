#!/usr/bin/env python3
"""Fit ablation and baseline predictor sets and compare them by paired bootstrap resampling.
Author: Shahzad Ali | Last modified: 2026-12-16."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from scripts import stats
from scripts.common import (COHORTS, DOWNSTREAM_CLASSIFIER, add_run_arg, classification_metrics, encode_features,
                            load_cohort, load_config, load_folds, module_dir, run_dir, write_csv)
from scripts.connectome import region_table
from scripts.m05_train_models import estimator_and_grid

BASELINES = {
    "nos": "Structural connectome (NOS)",
    "msn": "MSN layer",
    "mux_nocoupling": "MuxConnectome without coupling",
    "plasma_d_morph": "Plasma + D + morphometry",
}
SHORT = {"nos": "NOS", "msn": "MSN", "mux_nocoupling": "M-noCoup", "plasma_d_morph": "PD+Morph"}
# Evaluated model minus reference.
CONTRASTS = [("nos", "mux"), ("msn", "mux"), ("mux_nocoupling", "mux"),
             ("plasma_d_morph", "plasma_d"), ("full", "plasma_d_morph")]


def baseline_columns(key: str, cfg: dict, morph: list[str], conn_cols: list[str]) -> list[str]:
    if key == "nos":
        return [c for c in conn_cols if c.startswith("CONN_NOS_")]
    if key == "msn":
        return [c for c in conn_cols if c.startswith("CONN_MSN_")]
    if key == "mux_nocoupling":
        return [c for c in conn_cols if not c.startswith("CONN_MULTIPLEX_")]
    if key == "plasma_d_morph":
        return list(cfg["predictors"]["plasma"]) + list(cfg["predictors"]["demographic"]) + morph
    raise ValueError(key)


def fit_baseline(df: pd.DataFrame, folds: pd.DataFrame, pre: Path, out: Path, key: str, cfg: dict,
                 morph: list[str], n_jobs: int) -> pd.DataFrame:
    seed0 = int(cfg["cv"]["seed"])
    y = df.amyloid_y.to_numpy(int)
    preds, metrics, params = [], [], []
    for k in sorted(folds.fold.unique()):
        te = folds.fold.to_numpy() == k
        tr = ~te
        conn = pd.read_csv(pre / f"connectome_fold_{k}.csv.gz")
        assert (conn.row_index.to_numpy() == df.row_index.to_numpy()).all()
        data = pd.concat([df.reset_index(drop=True), conn.drop(columns="row_index")], axis=1)
        cols = baseline_columns(key, cfg, morph, [c for c in conn.columns if c.startswith("CONN_")])
        X = encode_features(data, cols)
        imp = SimpleImputer(strategy="median").fit(X.loc[tr])
        sc = StandardScaler().fit(imp.transform(X.loc[tr]))
        Xtr, Xte = sc.transform(imp.transform(X.loc[tr])), sc.transform(imp.transform(X.loc[te]))
        est, grid = estimator_and_grid(DOWNSTREAM_CLASSIFIER, seed0 + k)
        cv = StratifiedKFold(n_splits=int(cfg["cv"]["inner_folds"]), shuffle=True, random_state=seed0 + k)
        search = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=n_jobs, refit=True).fit(Xtr, y[tr])
        prob = search.best_estimator_.predict_proba(Xte)[:, 1]
        metrics.append({"fold": int(k), "n_predictors": len(cols)} | classification_metrics(y[te], prob))
        params.append({"fold": int(k), "inner_auroc": float(search.best_score_),
                       "n_candidates": len(ParameterGrid(grid)), "best_params": json.dumps(search.best_params_)})
        preds += [{"row_index": int(i), "fold": int(k), "y_true": int(t), "y_prob": float(p)}
                  for i, t, p in zip(df.row_index.to_numpy()[te], y[te], prob)]
    write_csv(pd.DataFrame(preds).sort_values("row_index"), out / "predictions.csv")
    write_csv(pd.DataFrame(metrics), out / "fold_metrics.csv")
    write_csv(pd.DataFrame(params), out / "best_params.csv")
    return pd.DataFrame(metrics)


def merged_oof(run: Path, cohort: str, base: Path) -> pd.DataFrame:
    oof = stats.load_oof(run, cohort)
    for key in BASELINES:
        f = base / key / DOWNSTREAM_CLASSIFIER / "predictions.csv"
        if f.exists():
            d = pd.read_csv(f)[["row_index", "fold", "y_true", "y_prob"]].rename(columns={"y_prob": key})
            oof = oof.merge(d, on=["row_index", "fold", "y_true"], how="inner", validate="one_to_one")
    return oof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    parser.add_argument("--cohorts", nargs="+", choices=list(COHORTS), default=["primary"])
    parser.add_argument("--baselines", nargs="+", choices=list(BASELINES), default=list(BASELINES))
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel jobs for the grid search (default: all cores).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]
    morph = list(region_table(cfg).mri_feature)
    stats.SHORT.update(SHORT)
    stats.DISPLAY.update(BASELINES)

    for cohort in args.cohorts:
        df, folds = load_cohort(run, cohort), load_folds(run, cohort)
        assert (folds.row_index.to_numpy() == df.row_index.to_numpy()).all()
        base = module_dir(run, cohort, "14_baselines")
        for key in args.baselines:
            out = base / key / DOWNSTREAM_CLASSIFIER
            if (out / "predictions.csv").exists() and not args.overwrite:
                print(f"[{cohort}] {key}: exists, skipped")
                continue
            t0 = time.time()
            m = fit_baseline(df, folds, run / cohort / "04_preprocessed", out, key, cfg, morph, args.jobs)
            print(f"[{cohort}] {BASELINES[key]}: {int(m.n_predictors.iloc[0])} predictors, auROC "
                  f"{m.auroc.mean():.3f} ({m.auroc.std(ddof=1):.3f}) [{(time.time() - t0) / 60:.1f} min]", flush=True)

        oof = merged_oof(run, cohort, base)
        sets = [s for s in ["mux", "full", "plasma_d"] + list(BASELINES) if s in oof.columns]
        perf = stats.model_metrics(oof, sets, int(st["n_boot"]), int(st["seed"]),
                                   n_bins=int(st["calibration_bins"]), full_ci=True)
        write_csv(perf, base / "rf_pooled_metrics.csv")
        paired = stats.paired_table(oof, sets, CONTRASTS, int(st["n_boot"]), int(st["seed"]))
        write_csv(paired, base / "paired_comparisons.csv")
        print(f"\n[{cohort}] paired differences (A - B), 95% CI, p:")
        for _, r in paired.iterrows():
            p = f"{r.p:.3f}" if r.p > 0 else f"<{2 / int(st['n_boot']):.3f}"
            print(f"  {r.contrast:<14} {r.metric:<6} {r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tune and evaluate four classifiers using nested cross-validation.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.common import (CLASSIFIERS, COHORTS, PREDICTOR_SETS, add_run_arg, classification_metrics, load_config,
                            module_dir, run_dir, write_csv)

INNER_PREPROCESSING_SET = "plasma_d_inner"


def estimator_and_grid(name: str, seed: int):
    if name == "elasticnet":
        return LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000, class_weight="balanced",
                                  random_state=seed), \
            {"C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0], "l1_ratio": [0.05, 0.25, 0.5, 0.75, 0.95]}
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=1), \
            {"n_estimators": [300, 600], "max_features": ["sqrt", 0.25, 0.5], "min_samples_leaf": [1, 3, 5],
             "max_depth": [None, 10]}
    if name == "svm_rbf":
        return SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed), \
            {"C": [0.01, 0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.1, 0.01, 0.001]}
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed), \
            {"n_estimators": [100, 300, 600], "learning_rate": [0.01, 0.03, 0.1], "max_depth": [2, 3],
             "min_samples_leaf": [1, 3]}
    raise ValueError(name)


def fit_one(pre: Path, out: Path, set_key: str, clf: str, cfg: dict, n_jobs: int) -> pd.DataFrame:
    seed0 = int(cfg["cv"]["seed"])
    inner_pre = set_key == INNER_PREPROCESSING_SET
    src = pre / ("plasma_d" if inner_pre else set_key)
    folds = sorted(int(p.stem.split("_")[1]) for p in src.glob("fold_*.npz"))
    models_dir = out / "models"
    if clf == "random_forest":
        models_dir.mkdir(parents=True, exist_ok=True)
    preds, metrics, params = [], [], []
    for k in folds:
        d = np.load(src / f"fold_{k}.npz")
        est, grid = estimator_and_grid(clf, seed0 + k)
        if inner_pre:
            # Sensitivity model: refit imputation and scaling inside each inner split.
            est = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", est)])
            grid = {f"model__{p}": v for p, v in grid.items()}
            Xtr, Xte = d["X_train_raw"], d["X_test_raw"]
        else:
            Xtr, Xte = d["X_train"], d["X_test"]
        cv = StratifiedKFold(n_splits=int(cfg["cv"]["inner_folds"]), shuffle=True, random_state=seed0 + k)
        search = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=n_jobs, refit=True)
        search.fit(Xtr, d["y_train"])
        prob = search.best_estimator_.predict_proba(Xte)[:, 1]
        m = classification_metrics(d["y_test"], prob)
        metrics.append({"fold": k} | m)
        params.append({"fold": k, "inner_auroc": float(search.best_score_), "n_candidates": len(ParameterGrid(grid)),
                       "best_params": json.dumps(search.best_params_)})
        preds += [{"row_index": int(i), "fold": k, "y_true": int(t), "y_prob": float(p)}
                  for i, t, p in zip(d["test_index"], d["y_test"], prob)]
        if clf == "random_forest":
            joblib.dump(search.best_estimator_, models_dir / f"fold_{k}.joblib")
    write_csv(pd.DataFrame(preds).sort_values("row_index"), out / "predictions.csv")
    write_csv(pd.DataFrame(metrics), out / "fold_metrics.csv")
    write_csv(pd.DataFrame(params), out / "best_params.csv")
    return pd.DataFrame(metrics)


def cv_summary(mdir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(mdir.glob("*/*/fold_metrics.csv")):
        m = pd.read_csv(f)
        rec = {"set": f.parent.parent.name, "classifier": f.parent.name, "n_folds": len(m)}
        for c in ["auroc", "auprc", "balanced_accuracy", "mcc", "brier"]:
            rec[f"{c}_mean"] = m[c].mean()
            rec[f"{c}_sd"] = m[c].std(ddof=1)
        rows.append(rec)
    order = {k: i for i, k in enumerate(list(PREDICTOR_SETS) + [INNER_PREPROCESSING_SET])}
    corder = {k: i for i, k in enumerate(CLASSIFIERS)}
    s = pd.DataFrame(rows)
    return s.sort_values(["set", "classifier"], key=lambda c: c.map(order if c.name == "set" else corder))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    parser.add_argument("--cohorts", nargs="+", choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument("--sets", nargs="+", choices=list(PREDICTOR_SETS), default=list(PREDICTOR_SETS))
    parser.add_argument("--classifiers", nargs="+", choices=list(CLASSIFIERS), default=list(CLASSIFIERS))
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel jobs for the grid search (default: all cores).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)

    for cohort in args.cohorts:
        pre = run / cohort / "04_preprocessed"
        mdir = module_dir(run, cohort, "05_models")
        jobs = [(s, c) for s in args.sets for c in args.classifiers]
        if "plasma_d" in args.sets and "random_forest" in args.classifiers:
            jobs.append((INNER_PREPROCESSING_SET, "random_forest"))
        for set_key, clf in jobs:
            out = mdir / set_key / clf
            if (out / "predictions.csv").exists() and not args.overwrite:
                print(f"[{cohort}] {set_key} / {clf}: exists, skipped")
                continue
            t0 = time.time()
            m = fit_one(pre, out, set_key, clf, cfg, args.jobs)
            print(f"[{cohort}] {set_key} / {clf}: auROC {m.auroc.mean():.3f} ({m.auroc.std(ddof=1):.3f}) "
                  f"over {len(m)} folds  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        s = cv_summary(mdir)
        write_csv(s, mdir / "cv_summary.csv")
        print(f"\n[{cohort}] cross-validated auROC, mean (SD) over outer folds:")
        piv = s.assign(v=s.auroc_mean.map("{:.3f}".format) + " (" + s.auroc_sd.map("{:.3f}".format) + ")") \
               .pivot(index="set", columns="classifier", values="v")
        piv = piv.reindex([k for k in list(PREDICTOR_SETS) + [INNER_PREPROCESSING_SET] if k in piv.index])
        print(piv[[c for c in CLASSIFIERS if c in piv.columns]].to_string())


if __name__ == "__main__":
    main()

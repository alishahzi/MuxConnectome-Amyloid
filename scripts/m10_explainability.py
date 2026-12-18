#!/usr/bin/env python3
"""Summarize feature importance, stability, redundancy and risk shifts.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from scripts.common import (COHORTS, DOWNSTREAM_CLASSIFIER, add_run_arg, encode_features, load_cohort, load_config,
                            module_dir, run_dir, write_csv)
from scripts.stats import load_oof

EXPLAIN_SETS = ["mux", "plasma_mux", "full"]
FAMILIES = ["Plasma biomarkers", "dMRI layers", "MSN layer", "Cross-layer coupling", "Demographic/APOE"]


def family(feature: str, cfg: dict) -> str:
    if feature in cfg["predictors"]["plasma"]:
        return "Plasma biomarkers"
    if feature in cfg["predictors"]["demographic"]:
        return "Demographic/APOE"
    if feature.startswith("CONN_MULTIPLEX_"):
        return "Cross-layer coupling"
    if feature.startswith("CONN_MSN_"):
        return "IMSL layer"
    if feature.startswith("CONN_"):
        return "dMRI layers"
    return "Other"


def importance(run: Path, cohort: str, set_key: str, cfg: dict, n_jobs: int) -> pd.DataFrame:
    pre = run / cohort / "04_preprocessed" / set_key
    mdir = run / cohort / "05_models" / set_key / DOWNSTREAM_CLASSIFIER / "models"
    names = (pre / "feature_columns.txt").read_text(encoding="utf-8").split()
    seed = int(cfg["cv"]["seed"])
    rows = []
    for mf in sorted(mdir.glob("fold_*.joblib")):
        k = int(mf.stem.split("_")[1])
        d = np.load(pre / f"fold_{k}.npz")
        model = joblib.load(mf)
        r = permutation_importance(model, d["X_test"], d["y_test"], scoring="roc_auc",
                                   n_repeats=int(cfg["statistics"]["permutation_repeats"]),
                                   random_state=seed + k, n_jobs=n_jobs)
        rows += [{"set": set_key, "fold": k, "feature": f, "importance_mean": m, "importance_sd": s}
                 for f, m, s in zip(names, r.importances_mean, r.importances_std)]
    if not rows:
        raise SystemExit(f"No fitted RF models for {cohort}/{set_key}; run m05 first.")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser)
    parser.add_argument("--cohorts", nargs="+", choices=list(COHORTS), default=list(COHORTS))
    parser.add_argument("--sets", nargs="+", choices=EXPLAIN_SETS, default=EXPLAIN_SETS)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir)
    st = cfg["statistics"]

    for cohort in args.cohorts:
        out = module_dir(run, cohort, "10_explainability")
        imp_file = out / "importance_by_fold.csv"
        imp = pd.read_csv(imp_file) if imp_file.exists() else pd.DataFrame(columns=["set"])
        for s in args.sets:
            if s in set(imp["set"]) and not args.overwrite:
                print(f"[{cohort}] {s}: importance exists, skipped")
                continue
            t0 = time.time()
            imp = pd.concat([imp[imp["set"] != s], importance(run, cohort, s, cfg, args.jobs)], ignore_index=True)
            write_csv(imp, imp_file)
            print(f"[{cohort}] {s}: permutation importance done [{(time.time() - t0) / 60:.1f} min]", flush=True)
        imp["family"] = imp.feature.map(lambda f: family(f, cfg))

        # family shares
        fam = imp.assign(pos=imp.importance_mean.clip(lower=0)).groupby(["set", "fold", "family"], as_index=False).pos.sum()
        fam["share"] = fam.pos / fam.groupby(["set", "fold"]).pos.transform("sum")
        shares = fam.groupby(["set", "family"], as_index=False).agg(share_mean=("share", "mean"), share_sd=("share", "std"))
        write_csv(shares, out / "family_shares.csv")

        # stability
        imp["rank"] = imp.groupby(["set", "fold"]).importance_mean.rank(ascending=False, method="min")
        stab = imp.groupby(["set", "feature", "family"], as_index=False).agg(
            mean_importance=("importance_mean", "mean"), sd_importance=("importance_mean", "std"),
            median_rank=("rank", "median"), top10_frequency=("rank", lambda r: float((r <= 10).mean())),
            top25_frequency=("rank", lambda r: float((r <= 25).mean())),
            positive_frequency=("importance_mean", lambda v: float((v > 0).mean())))
        stab = stab.sort_values(["set", "top25_frequency", "mean_importance"], ascending=[True, False, False])
        write_csv(stab, out / "feature_stability.csv")

        # redundancy with plasma and demographics
        coh = load_cohort(run, cohort)
        conn = pd.read_csv(run / cohort / "02_connectome" / "connectome_features.csv")
        refs = list(cfg["predictors"]["plasma"]) + list(cfg["predictors"]["demographic"])
        ref = encode_features(coh, refs)
        red, pairs = [], []
        for s in stab["set"].unique():
            top = stab[(stab["set"] == s) & stab.family.isin(["dMRI layers", "MSN layer", "Cross-layer coupling"])] \
                .sort_values("mean_importance", ascending=False).head(int(st["top_features"]))
            for f in top.feature:
                rhos = []
                for r in refs:
                    rho = pd.concat([conn[f], ref[r]], axis=1).dropna().corr(method="spearman").iloc[0, 1]
                    rhos.append(rho)
                    pairs.append({"set": s, "feature": f, "reference": r, "spearman_rho": rho})
                a = np.abs(np.asarray(rhos, float))
                red.append({"set": s, "feature": f, "mean_importance": float(top.loc[top.feature == f, "mean_importance"].iloc[0]),
                            "max_abs_rho": float(np.nanmax(a)), "mean_abs_rho": float(np.nanmean(a))})
        red = pd.DataFrame(red, columns=["set", "feature", "mean_importance", "max_abs_rho", "mean_abs_rho"])
        write_csv(red, out / "feature_redundancy.csv")
        write_csv(pd.DataFrame(pairs), out / "feature_redundancy_pairs.csv")

        # risk shifts, Full vs Plasma
        oof = load_oof(run, cohort)
        strata = pd.read_csv(run / cohort / "08_stratified" / "strata_assignment.csv")[["row_index", "risk"]]
        sh = oof[["row_index", "y_true", "plasma", "full"]].merge(strata, on="row_index")
        sh["shift"] = sh.full - sh.plasma
        thr = float(st["risk_shift_stable"])
        toward = np.where(sh.y_true == 1, sh["shift"] > 0, sh["shift"] < 0)
        sh["category"] = np.where(sh["shift"].abs() < thr, "Stable", np.where(toward, "Favourable", "Unfavourable"))
        write_csv(sh, out / "risk_shifts.csv")
        summ = pd.crosstab(sh.risk, sh.category).reindex(["Low", "Indeterminate", "High"])
        write_csv(summ.reset_index(), out / "risk_shift_summary.csv")

        print(f"\n[{cohort}] family shares of positive permutation importance, % (SD):")
        piv = shares.assign(v=(100 * shares.share_mean).map("{:.1f}".format) + " (" + (100 * shares.share_sd).map("{:.1f}".format) + ")") \
            .pivot(index="family", columns="set", values="v").reindex(FAMILIES)
        print(piv[[s for s in EXPLAIN_SETS if s in piv.columns]].fillna("--").to_string())
        if "full" in set(red["set"]):
            r = red[red["set"] == "full"]
            print(f"  Full: top {len(r)} non-plasma features with max|rho| < 0.2: {(r.max_abs_rho < 0.2).sum()}, < 0.3: {(r.max_abs_rho < 0.3).sum()}")
            print(stab[(stab["set"] == "full") & ~stab.family.isin(["Plasma biomarkers", "Demographic/APOE"])]
                  .head(8)[["feature", "mean_importance", "top25_frequency"]].to_string(index=False))
        print("  risk shifts (Full vs Plasma):\n" + summ.to_string())


if __name__ == "__main__":
    main()

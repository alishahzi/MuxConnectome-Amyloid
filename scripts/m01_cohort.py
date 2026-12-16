#!/usr/bin/env python3
"""Build study cohorts, outer cross-validation folds and cohort summaries.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scripts.common import COHORTS, add_run_arg, data_path, load_config, module_dir, run_dir, save_json, write_csv


def bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def subject_stem(row: pd.Series, cfg: dict) -> str:
    ptid = str(row.get("PTID", "") or "")
    if ptid.startswith("sub-"):
        sid = ptid.replace("sub-", "")
    else:
        sid = "".join(ch for ch in str(row[cfg["columns"]["subject_id"]]) if ch.isalnum())
        sid = sid if sid.startswith("ADNI") else "ADNI" + sid
    ses = str(row.get(cfg["columns"]["session_id"], "M000"))
    return f"sub-{sid}_{ses if ses.startswith('ses-') else 'ses-' + ses}"


def connectome_files(row: pd.Series, cfg: dict) -> dict[str, str]:
    stem = subject_stem(row, cfg)
    files = {"NOS": data_path(cfg, "nos_dir") / f"{stem}_model-CSD_atlas-desikan_connectivity.tsv"}
    for layer, tag in cfg["connectome"]["scalar_metrics"].items():
        files[layer] = data_path(cfg, "scalar_dir") / f"{stem}_atlas-desikan_metric-{tag}_connectivity.tsv"
    return {k: (str(v.relative_to(cfg["_data_root"])) if v.is_relative_to(cfg["_data_root"]) else str(v))
            if v.exists() else "" for k, v in files.items()}


def fmt_mean_sd(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce")
    return f"{x.mean():.2f} $\\pm$ {x.std():.2f}"


def fmt_n_pct(mask: pd.Series) -> str:
    return f"{int(mask.sum())} ({100 * mask.sum() / len(mask):.1f})"


def table1(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["columns"]
    rows = []
    for label, fn in [
        ("n", lambda g: str(len(g))),
        ("Age, years", lambda g: fmt_mean_sd(g[c["age"]])),
        ("Sex, female, n (%)", lambda g: fmt_n_pct(g[c["sex"]].astype(str).str.upper().str.startswith("F"))),
        ("MMSE", lambda g: fmt_mean_sd(g[c["mmse"]])),
        ("APOE e4 carrier, n (%)", lambda g: fmt_n_pct(pd.to_numeric(g[c["apoe4"]], errors="coerce") == 1)),
        ("APOE e4 missing, n (%)", lambda g: fmt_n_pct(g[c["apoe4"]].isna())),
        ("All plasma missing, n (%)", lambda g: fmt_n_pct(g[cfg["predictors"]["plasma"]].isna().all(axis=1))),
        ("CN, n (%)", lambda g: fmt_n_pct(g[c["diagnosis"]] == "CN")),
        ("MCI, n (%)", lambda g: fmt_n_pct(g[c["diagnosis"]] == "MCI")),
        ("Dementia, n (%)", lambda g: fmt_n_pct(g[c["diagnosis"]] == "AD")),
    ]:
        rows.append({"characteristic": label,
                     "A-": fn(df[df.amyloid_y == 0]),
                     "A+": fn(df[df.amyloid_y == 1]),
                     "all": fn(df)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arg(parser, required=True)
    args = parser.parse_args()
    cfg = load_config()
    run = run_dir(cfg, args.out_dir, create=True)
    c = cfg["columns"]

    src = pd.read_excel(data_path(cfg, "cohort_file"), sheet_name=cfg["paths"]["cohort_sheet"])
    status = src[c["amyloid_status"]].astype(str).str.strip()
    src["amyloid_y"] = status.map({cfg["labels"]["positive"]: 1, cfg["labels"]["negative"]: 0})

    icv = pd.to_numeric(src[c["icv"]], errors="coerce").replace(0, np.nan)
    for col in [x for x in src.columns if x.startswith("MRI_sc_SV_")]:
        src[col.replace("MRI_sc_SV_", "MRI_sc_SVNorm_", 1)] = pd.to_numeric(src[col], errors="coerce") / icv

    flow = {"source_rows": int(len(src))}
    keep = bool_series(src[c["mri_qc"]])
    flow["mri_qc_passed"] = int(keep.sum())
    keep &= bool_series(src[c["dwi_available"]])
    flow["dmri_available"] = int(keep.sum())
    keep &= src["amyloid_y"].notna()
    flow["amyloid_status_available"] = int(keep.sum())
    keep &= src[c["amyloid_evidence"]].isin(cfg["labels"]["accepted_evidence"])
    flow["amyloid_status_from_pet_or_csf"] = int(keep.sum())

    qc = pd.read_csv(data_path(cfg, "dwi_qc_file"))
    qc_ok = set(qc.loc[qc.qc_pass.astype(bool), "participant_id"])
    stems = src.apply(lambda r: subject_stem(r, cfg).split("_")[0], axis=1)
    keep &= stems.isin(qc_ok)
    flow["dwi_preprocessing_qc_passed"] = int(keep.sum())

    base = src.loc[keep].copy()
    files = base.apply(lambda r: connectome_files(r, cfg), axis=1, result_type="expand")
    files.columns = [f"file_{k}" for k in files.columns]
    base = pd.concat([base, files], axis=1)
    base = base[(files != "").all(axis=1).to_numpy()].copy()
    flow["all_connectome_files_present"] = int(len(base))

    mri_cols = [x for x in base.columns if x.startswith("MRI_DK_ctx_CT_") or x.startswith("MRI_sc_SVNorm_")]
    keep_cols = list(dict.fromkeys(
        [c["subject_id"], c["session_id"], c["diagnosis"], c["amyloid_status"], c["amyloid_evidence"], "amyloid_y",
         c["age"], c["sex"], c["apoe4"], c["mmse"], c["icv"]]
        + list(cfg["predictors"]["plasma"]) + mri_cols + list(files.columns)))

    plasma_complete = base[cfg["predictors"]["plasma"]].notna().all(axis=1)
    selections = {"primary": pd.Series(True, index=base.index), "complete_plasma": plasma_complete}

    for cohort in COHORTS:
        df = base.loc[selections[cohort], keep_cols].reset_index(drop=True)
        df.insert(0, "row_index", np.arange(len(df)))
        df["amyloid_y"] = df["amyloid_y"].astype(int)
        out = module_dir(run, cohort, "01_cohort")
        write_csv(df, out / "cohort.csv")

        skf = StratifiedKFold(n_splits=int(cfg["cv"]["outer_folds"]), shuffle=True, random_state=int(cfg["cv"]["seed"]))
        fold = np.zeros(len(df), dtype=int)
        for k, (_, te) in enumerate(skf.split(np.zeros(len(df)), df["amyloid_y"].to_numpy()), start=1):
            fold[te] = k
        folds = pd.DataFrame({"row_index": df["row_index"], "fold": fold, "y": df["amyloid_y"]})
        write_csv(folds, out / "folds.csv")

        t1 = table1(df, cfg)
        write_csv(t1, out / "table1.csv")
        summary = {
            "cohort": cohort,
            "inclusion_flow": flow | ({"all_plasma_measured": int(len(df))} if cohort == "complete_plasma" else {}),
            "n": int(len(df)),
            "amyloid_positive": int(df.amyloid_y.sum()),
            "amyloid_negative": int((1 - df.amyloid_y).sum()),
            "fold_sizes": folds.groupby("fold").agg(n=("y", "size"), positive=("y", "sum")).reset_index().to_dict("records"),
        }
        save_json(summary, out / "summary.json")
        print(f"\n[{cohort}] n={summary['n']} (A+ {summary['amyloid_positive']}, A- {summary['amyloid_negative']})")
        print(t1.to_string(index=False))
    print("\nInclusion flow:", flow)
    print(f"Run directory: {run}")


if __name__ == "__main__":
    main()

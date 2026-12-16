#!/usr/bin/env python3
"""Check Clinica diffusion preprocessing and tensor-map quality.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import pandas as pd

from scripts.common import data_path, load_config
EMPTY_FRACTION = 0.05
MAX_MASK_COVERAGE = 0.50
MD_RANGE = (0.5e-3, 1.5e-3)
FA_P99_MAX = 1.0


def volume_means(path: Path, mask: np.ndarray) -> np.ndarray:
    """Mean of each 3D volume within the mask, streaming one volume at a time (low memory)."""
    img = nib.load(path)
    hdr = img.header
    shape = img.shape
    dtype = hdr.get_data_dtype()
    slope, inter = hdr.get_slope_inter()
    nbytes = int(np.prod(shape[:3])) * dtype.itemsize
    opener = gzip.open if str(path).endswith(".gz") else open
    means = []
    with opener(path, "rb") as f:
        f.read(int(hdr.get_data_offset()))
        for _ in range(shape[3]):
            vol = np.frombuffer(f.read(nbytes), dtype=dtype).reshape(shape[:3], order="F")
            v = vol[mask].astype(float)
            if slope is not None and np.isfinite(slope):
                v = v * slope + (inter if inter is not None and np.isfinite(inter) else 0.0)
            means.append(v.mean())
    return np.asarray(means)


def check(caps: Path, bids: Path, sub: str, ses: str) -> dict:
    rec = {"participant_id": sub, "session_id": ses}
    pre = caps / "subjects" / sub / ses / "dwi" / "preprocessing"
    dti = caps / "subjects" / sub / ses / "dwi" / "dti_based_processing" / "native_space"
    stem = f"{sub}_{ses}_space-T1w"
    files = {
        "dwi": pre / f"{stem}_desc-preproc_dwi.nii.gz",
        "bval": pre / f"{stem}_desc-preproc_dwi.bval",
        "mask": pre / f"{stem}_brainmask.nii.gz",
        "FA": dti / f"{stem}_desc-preproc_FA.nii.gz",
        "MD": dti / f"{stem}_desc-preproc_MD.nii.gz",
    }
    missing = [k for k, f in files.items() if not f.exists()]
    raw_json = bids / sub / ses / "dwi" / f"{sub}_{ses}_dwi.json"
    raw_bval = bids / sub / ses / "dwi" / f"{sub}_{ses}_dwi.bval"
    if raw_json.exists():
        j = json.loads(raw_json.read_text())
        rec["manufacturer"] = j.get("Manufacturer")
        rec["model"] = j.get("ManufacturersModelName")
    if raw_bval.exists():
        rb = np.loadtxt(raw_bval)
        rec["raw_n_volumes"] = int(rb.size)
        rec["raw_n_b0"] = int((rb < 50).sum())
    if missing:
        rec["missing_files"] = ",".join(missing)
        return rec

    b = np.loadtxt(files["bval"]).ravel()
    mask = np.asanyarray(nib.load(files["mask"]).dataobj) > 0
    rec["mask_coverage"] = float(mask.mean())
    vol_means = volume_means(files["dwi"], mask)
    b0_mean = vol_means[b < 50].mean() if (b < 50).any() else np.nan
    dw = vol_means[b >= 50]
    rec.update({
        "n_volumes": int(b.size),
        "n_b0": int((b < 50).sum()),
        "n_dw": int((b >= 50).sum()),
        "n_empty_dw": int((dw < EMPTY_FRACTION * b0_mean).sum()) if np.isfinite(b0_mean) else -1,
        "dw_to_b0_ratio": float(np.median(dw) / b0_mean) if np.isfinite(b0_mean) and dw.size else np.nan,
    })
    for m in ["FA", "MD"]:
        x = np.asanyarray(nib.load(files[m]).dataobj)[mask].astype(float)
        rec[f"{m}_median"] = float(np.median(x))
        rec[f"{m}_p99"] = float(np.percentile(x, 99))
    return rec


def verdict(r: pd.Series) -> tuple[bool, str]:
    reasons = []
    if isinstance(r.get("missing_files"), str) and r["missing_files"]:
        reasons.append(f"missing:{r['missing_files']}")
    else:
        if r["n_empty_dw"] != 0:
            reasons.append(f"empty_dw_volumes={int(r['n_empty_dw'])}")
        if r["mask_coverage"] > MAX_MASK_COVERAGE:
            reasons.append(f"brain_mask_coverage={r['mask_coverage']:.2f}")
        if r["FA_p99"] > FA_P99_MAX:
            reasons.append(f"FA_p99={r['FA_p99']:.2f}")
        if not (MD_RANGE[0] <= r["MD_median"] <= MD_RANGE[1]):
            reasons.append(f"MD_median={r['MD_median']:.2e}")
    return (len(reasons) == 0, ";".join(reasons))


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps", required=True, type=Path, help="Clinica CAPS directory.")
    ap.add_argument("--bids", required=True, type=Path, help="BIDS input directory.")
    ap.add_argument("--subjects", default=str(data_path(cfg, "dwi_subjects_file")))
    ap.add_argument("--out", default=str(data_path(cfg, "dwi_qc_file")))
    args = ap.parse_args()
    caps, bids, out = Path(args.caps), Path(args.bids), Path(args.out)

    subjects = pd.read_csv(args.subjects, sep="\t")
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["participant_id", "session_id"])
    done_keys = set(zip(done.participant_id, done.session_id))
    todo = [(s, z) for s, z in zip(subjects.participant_id, subjects.session_id) if (s, z) not in done_keys]
    print(f"{len(subjects)} participants; {len(done_keys)} already checked; {len(todo)} to go")

    rows = done.to_dict("records")
    t0 = time.time()
    for i, (sub, ses) in enumerate(todo, start=1):
        try:
            rec = check(caps, bids, sub, ses)
        except Exception as exc:  # keep going; record the error
            rec = {"participant_id": sub, "session_id": ses, "missing_files": f"error:{exc}"}
        rows.append(rec)
        if i % 10 == 0 or i == len(todo):
            pd.DataFrame(rows).to_csv(out, index=False)
            eta = (time.time() - t0) / i * (len(todo) - i) / 60
            print(f"  {i}/{len(todo)} checked, about {eta:.0f} min left")

    df = pd.DataFrame(rows)
    df[["qc_pass", "qc_reason"]] = df.apply(lambda r: pd.Series(verdict(r)), axis=1)
    df.to_csv(out, index=False)
    print(f"\nPassed {int(df.qc_pass.sum())} / {len(df)}; failed {int((~df.qc_pass).sum())}")
    if "manufacturer" in df:
        print(pd.crosstab(df.manufacturer.fillna("?"), df.qc_pass))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

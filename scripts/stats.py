"""Bootstrap confidence intervals and paired comparisons.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from scripts.common import (DOWNSTREAM_CLASSIFIER, PREDICTOR_SETS, classification_metrics,
                            expected_calibration_error)

INNER_SET = "plasma_d_inner"
ALL_SETS = list(PREDICTOR_SETS) + [INNER_SET]
SHORT = {"plasma": "P", "mux": "M", "plasma_mux": "PM", "plasma_d": "PD", "full": "F", INNER_SET: "PDi"}
DISPLAY = {k: v[0] for k, v in PREDICTOR_SETS.items()} | {INNER_SET: "Plasma + D (inner-fold preprocessing)"}

# (A, B): difference A - B
CONTRASTS = [("plasma", "mux"), ("plasma_mux", "plasma"), ("plasma_d", "plasma"), ("full", "plasma"),
             ("full", "plasma_mux"), ("full", "plasma_d"), (INNER_SET, "plasma_d")]


def load_oof(run, cohort: str, classifier: str = DOWNSTREAM_CLASSIFIER) -> pd.DataFrame:
    """Aligned out-of-fold predictions (one column per available predictor set), sorted by row_index."""
    base = run / cohort / "05_models"
    merged = None
    for s in ALL_SETS:
        f = base / s / classifier / "predictions.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)[["row_index", "fold", "y_true", "y_prob"]].rename(columns={"y_prob": s})
        if merged is None:
            merged = d
        else:
            merged = merged.merge(d, on=["row_index", "fold", "y_true"], how="inner", validate="one_to_one")
    if merged is None:
        raise SystemExit(f"No {classifier} predictions found for {cohort}; run m05 first.")
    return merged.sort_values("row_index").reset_index(drop=True)


def boot_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def boot_auc_brier(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised tied-rank auROC (NaN for single-class resamples) and Brier score per resample."""
    yy = y[idx]
    pp = p[idx]
    pos = yy.sum(1)
    valid = (pos > 0) & (pos < yy.shape[1])
    ranks = rankdata(pp, axis=1, method="average")
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = ((ranks * yy).sum(1) - pos * (pos + 1) / 2) / (pos * (yy.shape[1] - pos))
    auc[~valid] = np.nan
    return auc, ((pp - yy) ** 2).mean(1)


def empirical_p(delta: np.ndarray) -> float:
    d = delta[np.isfinite(delta)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(lo), float(hi)


def paired_table(df: pd.DataFrame, sets: list[str], contrasts, n_boot: int, seed: int, group: str = "All") -> pd.DataFrame:
    """Point estimates and paired-bootstrap CIs/p for auROC and Brier differences within `df`."""
    y = df.y_true.to_numpy(int)
    idx = boot_indices(len(y), n_boot, seed)
    boot = {s: boot_auc_brier(y, df[s].to_numpy(float), idx) for s in sets}
    point = {s: classification_metrics(y, df[s].to_numpy(float)) for s in sets}
    rows = []
    for a, b in contrasts:
        if a not in boot or b not in boot:
            continue
        for k, metric in enumerate(["auroc", "brier"]):
            delta = boot[a][k] - boot[b][k]
            lo, hi = ci(delta)
            rows.append({"group": group, "n": len(y), "n_positive": int(y.sum()), "model_a": a, "model_b": b,
                         "contrast": f"{SHORT[a]} - {SHORT[b]}", "metric": metric,
                         "difference": point[a][metric] - point[b][metric], "ci_low": lo, "ci_high": hi,
                         "p": empirical_p(delta), "n_boot_valid": int(np.isfinite(delta).sum())})
    return pd.DataFrame(rows)


def model_metrics(df: pd.DataFrame, sets: list[str], n_boot: int, seed: int, group: str = "All",
                  n_bins: int = 10, full_ci: bool = False) -> pd.DataFrame:
    """Per-model metrics within `df`; CIs for auROC and Brier (and auPRC, BACC, MCC when full_ci)."""
    y = df.y_true.to_numpy(int)
    rows = []
    for s in sets:
        p = df[s].to_numpy(float)
        m = classification_metrics(y, p)
        rec = {"group": group, "model": s, **m, "ece": expected_calibration_error(y, p, n_bins),
               "mean_risk": float(p.mean())}
        idx = boot_indices(len(y), n_boot, seed)
        auc, brier = boot_auc_brier(y, p, idx)
        rec["auroc_ci_low"], rec["auroc_ci_high"] = ci(auc)
        rec["brier_ci_low"], rec["brier_ci_high"] = ci(brier)
        if full_ci:
            from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef
            vals = {"auprc": [], "balanced_accuracy": [], "mcc": []}
            for r in idx:
                if len(np.unique(y[r])) < 2:
                    continue
                vals["auprc"].append(average_precision_score(y[r], p[r]))
                vals["balanced_accuracy"].append(balanced_accuracy_score(y[r], p[r] >= 0.5))
                vals["mcc"].append(matthews_corrcoef(y[r], p[r] >= 0.5))
            for k, v in vals.items():
                rec[f"{k}_ci_low"], rec[f"{k}_ci_high"] = ci(np.asarray(v))
        rows.append(rec)
    return pd.DataFrame(rows)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adj
    return out

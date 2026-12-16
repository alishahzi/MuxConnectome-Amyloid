"""Shared configuration, portable paths and analysis utilities.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
CONFIG_FILE = CODE_DIR / "project_config.yml"

COHORTS = OrderedDict([
    ("primary", "Primary cohort"),
    ("complete_plasma", "Complete-plasma sensitivity cohort"),
])

# key: (display name, predictor groups)
PREDICTOR_SETS = OrderedDict([
    ("plasma", ("Plasma", ["plasma"])),
    ("mux", ("MuxConnectome", ["connectome"])),
    ("plasma_mux", ("Plasma + MuxConnectome", ["plasma", "connectome"])),
    ("plasma_d", ("Plasma + D", ["plasma", "demographic"])),
    ("full", ("Full", ["plasma", "connectome", "demographic"])),
])

CLASSIFIERS = OrderedDict([
    ("elasticnet", "EN-LR"),
    ("svm_rbf", "RBF-SVM"),
    ("random_forest", "RF"),
    ("gradient_boosting", "GBM"),
])

# Classifier used for all paired, stratified, calibration and interpretability analyses.
DOWNSTREAM_CLASSIFIER = "random_forest"


# config / paths
def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_data_root"] = (CONFIG_FILE.parent / cfg["paths"]["data_root"]).resolve()
    return cfg


def data_path(cfg: dict, key: str) -> Path:
    return cfg["_data_root"] / cfg["paths"][key]


def outputs_dir(cfg: dict) -> Path:
    return data_path(cfg, "outputs")


def add_run_arg(parser: argparse.ArgumentParser, required: bool = False) -> None:
    parser.add_argument("--out_dir", required=required,
                        help="Run directory (name under outputs/, or an absolute path). "
                             "Set once in m01; later modules reuse it unless overridden.")


def run_dir(cfg: dict, out_dir: str | None, create: bool = False) -> Path:
    active = outputs_dir(cfg) / ".active_run"
    if out_dir:
        path = Path(out_dir)
        path = path if path.is_absolute() else outputs_dir(cfg) / path
        if create:
            path.mkdir(parents=True, exist_ok=True)
            # Keep local run selections portable when the project is moved.
            selected = path.relative_to(outputs_dir(cfg)) if path.is_relative_to(outputs_dir(cfg)) else path
            active.write_text(str(selected), encoding="utf-8")
    else:
        selected = active.read_text(encoding="utf-8").strip() if active.exists() else cfg["paths"].get("default_run")
        if not selected:
            raise SystemExit("No run directory set. Run m01_cohort.py --out_dir <name> first.")
        path = Path(selected)
        if not path.is_absolute():
            path = outputs_dir(cfg) / path
        elif not path.exists() and (outputs_dir(cfg) / path.name).is_dir():
            path = outputs_dir(cfg) / path.name
    if not path.exists():
        raise SystemExit(f"Run directory does not exist: {path}")
    return path


def module_dir(run: Path, cohort: str, module: str) -> Path:
    d = run / cohort / module
    d.mkdir(parents=True, exist_ok=True)
    return d


# io helpers
def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_cohort(run: Path, cohort: str) -> pd.DataFrame:
    """Modeling cohort; `row_index` is the participant position used by every later module."""
    return pd.read_csv(run / cohort / "01_cohort" / "cohort.csv", low_memory=False)


def load_folds(run: Path, cohort: str) -> pd.DataFrame:
    return pd.read_csv(run / cohort / "01_cohort" / "folds.csv")


# predictors
def encode_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Numeric design matrix; string columns (sex) are coded as category codes (F=0, M=1)."""
    x = df.loc[:, list(columns)].copy()
    for c in x.columns:
        if x[c].dtype == object or str(x[c].dtype).startswith("category"):
            x[c] = x[c].astype("category").cat.codes.replace(-1, np.nan).astype(float)
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    return x


def predictor_columns(cfg: dict, set_key: str, connectome_cols: list[str]) -> list[str]:
    groups = PREDICTOR_SETS[set_key][1]
    cols: list[str] = []
    for g in groups:
        cols += connectome_cols if g == "connectome" else list(cfg["predictors"][g])
    return sorted(dict.fromkeys(cols))


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                                 f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= threshold).astype(int)
    two = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if two else np.nan,
        "auprc": float(average_precision_score(y, p)) if two else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(1 - y, 1 - pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "brier": float(brier_score_loss(y, p)),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE over equal-width bins (right-closed), weighted by bin size."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, bins, right=True) - 1, 0, n_bins - 1)
    return float(sum((ids == b).sum() * abs(y[ids == b].mean() - p[ids == b].mean())
                     for b in range(n_bins) if (ids == b).any()) / len(y))

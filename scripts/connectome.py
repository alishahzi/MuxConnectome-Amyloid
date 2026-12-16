"""Build multiplex connectomes and extract interpretable network features.
Author: Shahzad Ali | Last modified: 2026-11-16."""
from __future__ import annotations

import re
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from scripts.common import data_path

DMRI_LAYERS = ["NOS", "FA", "MD", "RD", "AxD"]
LAYERS = ["MSN"] + DMRI_LAYERS
COUPLING_PAIRS = [("NOS", m) for m in ["FA", "MD", "RD", "AxD"]] + [("MSN", m) for m in DMRI_LAYERS]

_SYSTEM_KEYWORDS = [  # checked in this order
    ("cingulate", ["cingulate"]),
    ("insula", ["insula"]),
    ("temporal", ["temporal", "entorhinal", "fusiform", "bankssts", "parahippocampal"]),
    ("frontal", ["frontal", "precentral", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis"]),
    ("parietal", ["parietal", "postcentral", "precuneus", "supramarginal"]),
    ("occipital", ["occipital", "cuneus", "lingual", "pericalcarine"]),
]


# regions
def cortical_system(dk_name: str) -> str:
    for system, keys in _SYSTEM_KEYWORDS:
        if any(k in dk_name for k in keys):
            return system
    raise ValueError(f"No anatomical system for cortical region {dk_name}")


def region_table(cfg: dict) -> pd.DataFrame:
    """84 regions in connectome-file order with names, hemisphere, system and MRI morphometry column."""
    lab = pd.read_excel(data_path(cfg, "node_labels_file"), sheet_name=cfg["paths"]["node_labels_sheet"])
    rows = []
    for i, r in enumerate(lab.itertuples(index=False)):
        roi = str(r.DK_atlas_ROI).strip()
        m = re.match(r"ctx-([lr])h-(.+)$", roi)
        if m:
            hemi = "left" if m[1] == "l" else "right"
            base = m[2]
            mri = f"MRI_DK_ctx_CT_{m[1]}h_{base}"
            system = cortical_system(base)
            kind = "cortical_thickness"
        else:
            side, base = roi.split("-", 1)
            hemi = side.lower()
            base = base.replace("-Proper", "").replace("-", "_")
            mri = f"MRI_sc_SVNorm_{side}_{base}"
            system = "cerebellum" if "Cerebellum" in base else "subcortical"
            kind = "subcortical_volume"
        rows.append({"node": i, "short_label": str(r.Short_Label), "atlas_roi": roi,
                     "region": f"{'Left' if hemi == 'left' else 'Right'}_{base}",
                     "hemisphere": hemi, "system": system, "mri_feature": mri, "mri_feature_type": kind})
    t = pd.DataFrame(rows)
    assert len(t) == 84 and t.region.is_unique, "Expected 84 uniquely named regions"
    return t


# matrices
def load_matrix(path: str) -> np.ndarray:
    a = np.loadtxt(path, delimiter="\t")
    if a.shape != (84, 84):
        raise ValueError(f"Expected 84x84 matrix, got {a.shape}: {path}")
    return np.nan_to_num(a.astype(float), nan=0.0, posinf=0.0, neginf=0.0)


def sym(a: np.ndarray) -> np.ndarray:
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0.0)
    return a


def mri_standardization(df: pd.DataFrame, regions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Region-wise mean and SD (ddof=0) of the morphometry, estimated on `df` (e.g., outer-training set)."""
    x = df[regions.mri_feature].apply(pd.to_numeric, errors="coerce")
    return x.mean(), x.std(ddof=0).replace(0, np.nan)


def msn_layer(row: pd.Series, regions: pd.DataFrame, mean: pd.Series, sd: pd.Series) -> np.ndarray:
    x = pd.to_numeric(row[regions.mri_feature], errors="coerce").astype(float)
    z = ((x - mean) / sd).to_numpy(float)
    diff = np.abs(z[:, None] - z[None, :])
    msn = np.where(np.isfinite(diff), np.exp(-diff), 0.0)
    return sym(msn)


def connectome_file(row: pd.Series, cfg: dict, layer: str) -> str:
    """Resolve current or relocated connectome paths from a saved cohort."""
    stored = Path(row[f"file_{layer}"])
    directory = "nos_dir" if layer == "NOS" else "scalar_dir"
    # Saved cohorts may contain absolute paths from an older project location.
    candidates = [stored] if stored.is_absolute() else [cfg["_data_root"] / stored]
    candidates.append(data_path(cfg, directory) / stored.name)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"Missing {layer} connectome: {candidates[-1]}")


def dmri_layers(row: pd.Series, cfg: dict) -> dict[str, np.ndarray]:
    nos = sym(load_matrix(connectome_file(row, cfg, "NOS")))
    thr = float(cfg["connectome"]["streamline_threshold"])
    nos = sym(np.log1p(np.where(nos >= thr, nos, 0.0)))
    layers = {"NOS": nos}
    for layer in cfg["connectome"]["scalar_metrics"]:
        layers[layer] = np.where(nos > 0, sym(load_matrix(connectome_file(row, cfg, layer))), 0.0)
    return layers


# features
def global_features(w: np.ndarray, L: str) -> dict[str, float]:
    n = w.shape[0]
    edges = w[np.triu_indices(n, 1)]
    nz = edges[edges > 0]
    binary = (w > 0).astype(float)
    degree = binary.sum(1)
    strength = w.sum(1)
    dist = np.where(w > 0, 1.0 / np.maximum(w, 1e-12), np.inf)
    np.fill_diagonal(dist, 0.0)
    sp = shortest_path(dist, directed=False, unweighted=False)
    finite = sp[np.isfinite(sp) & (sp > 0)]
    lap_eig = np.sort(np.linalg.eigvalsh(np.diag(strength) - w))
    tri = np.diag(np.linalg.matrix_power(binary, 3)) / 2.0
    possible = degree * (degree - 1) / 2.0
    clustering = np.divide(tri, possible, out=np.zeros_like(tri), where=possible > 0)
    p = f"CONN_{L}_"
    return {
        p + "density": float((edges > 0).mean()),
        p + "edge_mean": float(nz.mean()) if nz.size else 0.0,
        p + "edge_std": float(nz.std()) if nz.size else 0.0,
        p + "edge_p90": float(np.percentile(nz, 90)) if nz.size else 0.0,
        p + "mean_strength": float(strength.mean()),
        p + "strength_var": float(strength.var()),
        p + "strength_max": float(strength.max()),
        p + "mean_degree": float(degree.mean()),
        p + "degree_variance": float(degree.var()),
        p + "global_efficiency": float((1.0 / finite).mean()) if finite.size else 0.0,
        p + "characteristic_path_length": float(finite.mean()) if finite.size else 0.0,
        p + "mean_clustering": float(clustering.mean()),
        p + "transitivity": float(tri.sum() / possible.sum()) if possible.sum() > 0 else 0.0,
        p + "spectral_radius": float(np.max(np.abs(np.linalg.eigvalsh(w)))),
        p + "algebraic_connectivity": float(lap_eig[1]),
    }


def node_features(w: np.ndarray, regions: pd.DataFrame, L: str) -> tuple[dict, list[dict]]:
    degree = (w > 0).sum(1).astype(float)
    strength = w.sum(1)
    mean_w = np.divide(strength, degree, out=np.zeros_like(strength), where=degree > 0)
    feats, long = {}, []
    for r in regions.itertuples():
        i = r.node
        feats[f"CONN_{L}_node_{r.region}_strength"] = float(strength[i])
        feats[f"CONN_{L}_node_{r.region}_degree"] = float(degree[i])
        feats[f"CONN_{L}_node_{r.region}_mean_weight"] = float(mean_w[i])
        long.append({"layer": L, "node": i, "region": r.region, "hemisphere": r.hemisphere, "system": r.system,
                     "strength": float(strength[i]), "degree": float(degree[i]), "mean_weight": float(mean_w[i])})
    return feats, long


def systems(regions: pd.DataFrame) -> list[str]:
    return sorted(regions.system.unique())


def mesoscale_features(w: np.ndarray, regions: pd.DataFrame, L: str) -> tuple[dict, list[dict]]:
    feats, long = {}, []
    for s1, s2 in combinations_with_replacement(systems(regions), 2):
        i1 = regions.index[regions.system == s1].to_numpy()
        i2 = regions.index[regions.system == s2].to_numpy()
        vals = w[np.ix_(i1, i1)][np.triu_indices(len(i1), 1)] if s1 == s2 else w[np.ix_(i1, i2)].ravel()
        nz = vals[vals > 0]
        mean_val = float(nz.mean()) if nz.size else 0.0
        density = float((vals > 0).mean()) if vals.size else 0.0
        feats[f"CONN_{L}_system_{s1}_to_{s2}_mean"] = mean_val
        feats[f"CONN_{L}_system_{s1}_to_{s2}_density"] = density
        long.append({"layer": L, "system_1": s1, "system_2": s2, "pair": f"{s1}_to_{s2}",
                     "mean_weight": mean_val, "density": density})
    return feats, long


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def coupling_systems(regions: pd.DataFrame) -> list[str]:
    """Systems with at least three region pairs, so that a within-system correlation is defined."""
    return [s for s in systems(regions) if (regions.system == s).sum() * ((regions.system == s).sum() - 1) / 2 >= 3]


def coupling_features(layers: dict[str, np.ndarray], regions: pd.DataFrame) -> tuple[dict, list[dict]]:
    iu = np.triu_indices(84, 1)
    feats, long = {}, []
    for a, b in COUPLING_PAIRS:
        A, B = layers[a], layers[b]
        pair = f"{a}_{b}"
        vals = {"edge_coupling": _corr(A[iu], B[iu]),
                "regional_strength_coupling": _corr(A.sum(1), B.sum(1))}
        for s in coupling_systems(regions):
            idx = regions.index[regions.system == s].to_numpy()
            sub_iu = np.triu_indices(len(idx), 1)
            vals[f"{s}_within_coupling"] = _corr(A[np.ix_(idx, idx)][sub_iu], B[np.ix_(idx, idx)][sub_iu])
        for name, v in vals.items():
            feats[f"CONN_MULTIPLEX_{pair}_{name}"] = v
            scope = name.replace("_within_coupling", "") if name.endswith("_within_coupling") else name
            long.append({"layer_pair": pair, "scope": scope, "coupling": v})
    return feats, long


def subject_features(row: pd.Series, cfg: dict, regions: pd.DataFrame, mean: pd.Series, sd: pd.Series,
                     dmri: dict[str, np.ndarray] | None = None, keep_long: bool = False):
    layers = {"MSN": msn_layer(row, regions, mean, sd)}
    layers.update(dmri if dmri is not None else dmri_layers(row, cfg))
    feats, longs = {}, {"node": [], "pair": [], "coupling": []}
    for L in LAYERS:
        feats.update(global_features(layers[L], L))
        f, l = node_features(layers[L], regions, L)
        feats.update(f)
        longs["node"] += l
        f, l = mesoscale_features(layers[L], regions, L)
        feats.update(f)
        longs["pair"] += l
    f, l = coupling_features(layers, regions)
    feats.update(f)
    longs["coupling"] += l
    return (feats, longs) if keep_long else feats

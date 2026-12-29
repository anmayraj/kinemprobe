"""Reference moving-group catalogs and cluster-matching utilities.

Default reference centroids are taken verbatim from the official 2018 BANYAN Sigma
parameter file accompanying Gagne et al. (2018, ApJ, 856, 23; Zenodo DOI
10.5281/zenodo.1165085).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

CANONICAL_BANYAN_2018: dict[str, dict] = {
    "Hyades": {
        "code": "HYA",
        "uvw": (-42.27, -18.78, -1.47),
        "uvw_std": (2.01, 0.94, 1.10),
        "xyz": (-38.5, 0.8, -15.8),
        "xyz_std": (7.4, 4.4, 2.9),
        "age_myr": "650-750",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (HYA)",
    },
    "AB Doradus": {
        "code": "ABDMG",
        "uvw": (-7.19, -27.57, -14.18),
        "uvw_std": (1.39, 1.03, 1.84),
        "xyz": (-6.0, -7.2, -8.8),
        "xyz_std": (21.4, 20.3, 16.3),
        "age_myr": "149+51/-19",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (ABDMG); age Bell et al. (2015)",
    },
    "Ursa Major": {
        "code": "UMA",
        "uvw": (14.81, 1.83, -10.16),
        "uvw_std": (1.01, 1.18, 2.59),
        "xyz": (-7.5, 9.9, 21.9),
        "xyz_std": (3.1, 1.5, 1.1),
        "age_myr": "414-500",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (UMA)",
    },
    "Tucana-Horologium": {
        "code": "THA",
        "uvw": (-9.79, -20.94, -0.99),
        "uvw_std": (0.87, 0.79, 0.72),
        "xyz": (5.4, -20.1, -36.1),
        "xyz_std": (19.4, 12.4, 3.8),
        "age_myr": "45+/-4",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (THA); age Bell et al. (2015)",
    },
    "Carina/Columba": {
        "code": "CAR/COL",
        "uvw": (-10.79, -21.90, -5.72),
        "uvw_std": (0.49, 1.54, 0.59),
        "xyz": (7.2, -50.8, -18.0),
        "xyz_std": (9.0, 17.1, 10.3),
        "age_myr": "42-45",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (CAR; COL is 1.27 km/s away)",
    },
    "beta Pictoris": {
        "code": "BPMG",
        "uvw": (-10.93, -16.03, -9.04),
        "uvw_std": (2.22, 1.17, 1.03),
        "xyz": (4.1, -6.7, -15.7),
        "xyz_std": (29.3, 14.0, 9.0),
        "age_myr": "24+/-3",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (BPMG); age Bell et al. (2015)",
    },
    "Carina-Near": {
        "code": "CARN",
        "uvw": (-25.31, -18.15, -2.32),
        "uvw_std": (3.20, 1.87, 1.96),
        "xyz": (0.7, -28.1, -4.1),
        "xyz_std": (7.8, 20.8, 17.3),
        "age_myr": "~200",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (CARN); age Zuckerman et al. (2006)",
    },
    "Argus": {
        "code": "ARG",
        "uvw": (-22.80, -14.07, -4.98),
        "uvw_std": (1.25, 2.01, 1.65),
        "xyz": (4.9, -43.3, -7.8),
        "xyz_std": (28.9, 41.3, 19.2),
        "age_myr": "40-50",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (ARG); age Zuckerman (2019)",
    },
    "Coma Berenices": {
        "code": "CBER",
        "uvw": (-2.30, -5.51, -0.61),
        "uvw_std": (0.53, 0.44, 0.71),
        "xyz": (-6.0, -5.1, 84.9),
        "xyz_std": (3.3, 3.3, 4.5),
        "age_myr": "700-800",
        "ref_label": "Gagne et al. (2018) BANYAN Sigma FITS (CBER); age Tang et al. (2019)",
    },
}


def load_reference_catalog(source: str | Path | Mapping[str, Mapping]) -> dict[str, dict]:
    """Load a reference moving-group catalog from a dict, JSON file, or CSV file.

    CSV files must contain columns ``name, u, v, w`` (optional ``x, y, z, code, age_myr``).
    JSON files map group name -> dict containing ``uvw`` (or ``uvw_kms``).
    """
    if isinstance(source, Mapping):
        return {str(k): dict(v) for k, v in source.items()}

    path = Path(source)
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: dict[str, dict] = {}
        for k, v in raw.items():
            entry = dict(v)
            if "uvw" not in entry and "uvw_kms" in entry:
                entry["uvw"] = tuple(entry["uvw_kms"])
            if "xyz" not in entry and "xyz_pc" in entry:
                entry["xyz"] = tuple(entry["xyz_pc"])
            out[str(k)] = entry
        return out

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        for col in ("name", "u", "v", "w"):
            if col not in df.columns:
                raise KeyError(f"Reference CSV missing required column '{col}'.")
        out = {}
        for row in df.to_dict(orient="records"):
            entry: dict = {
                "uvw": (float(row["u"]), float(row["v"]), float(row["w"])),
            }
            if {"x", "y", "z"}.issubset(df.columns):
                entry["xyz"] = (float(row["x"]), float(row["y"]), float(row["z"]))
            if "code" in df.columns:
                entry["code"] = str(row["code"])
            if "age_myr" in df.columns:
                entry["age_myr"] = str(row["age_myr"])
            out[str(row["name"])] = entry
        return out

    raise ValueError(f"Unsupported reference catalog format: {path.suffix}")


def match_clusters_to_references(
    uvw: np.ndarray,
    labels: np.ndarray,
    references: Mapping[str, Mapping] = CANONICAL_BANYAN_2018,
    xyz: np.ndarray | None = None,
    max_dv_kms: float = 5.0,
    compact_sigma_kms: float = 4.0,
) -> dict[str, dict]:
    """Greedy one-to-one nearest-centroid matching of clusters against reference centroids.

    Clusters with label ``< 0`` are treated as noise and ignored.
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    labels = np.asarray(labels)
    if xyz is not None:
        xyz = np.asarray(xyz, dtype=np.float64)

    unique_cl = [int(k) for k in np.unique(labels) if k >= 0]
    centroids = {k: (uvw[labels == k].mean(axis=0), int(np.sum(labels == k))) for k in unique_cl}

    pairs = []
    for gname, ginfo in references.items():
        ref_uvw = np.asarray(ginfo["uvw"], dtype=np.float64)
        for k, (mu, n_mem) in centroids.items():
            dv = float(np.linalg.norm(mu - ref_uvw))
            if dv <= max_dv_kms:
                pairs.append((dv, str(gname), k, n_mem))

    pairs.sort(key=lambda item: (item[0], -item[3]))

    assigned_groups: set[str] = set()
    assigned_labels: set[int] = set()
    matches: dict[str, dict] = {}
    for dv, gname, k, n_mem in pairs:
        if gname in assigned_groups or k in assigned_labels:
            continue
        assigned_groups.add(gname)
        assigned_labels.add(k)
        mask = labels == k
        pts_v = uvw[mask]
        mu_v = pts_v.mean(axis=0)
        sig_v = np.std(pts_v, axis=0, ddof=0)
        sig3d = float(np.sqrt(np.sum(sig_v**2)))

        record: dict = {
            "label": int(k),
            "n_members": int(n_mem),
            "dv_ref_kms": float(dv),
            "uvw_mean_kms": [float(x) for x in mu_v],
            "uvw_std_kms": [float(x) for x in sig_v],
            "sigma_3d_kms": sig3d,
            "is_compact": bool(sig3d < compact_sigma_kms),
        }
        if xyz is not None:
            pts_x = xyz[mask]
            mu_x = pts_x.mean(axis=0)
            sig_x = np.std(pts_x, axis=0, ddof=0)
            record["xyz_mean_pc"] = [float(x) for x in mu_x]
            record["xyz_std_pc"] = [float(x) for x in sig_x]
            record["sigma_xyz_pc"] = float(np.sqrt(np.sum(sig_x**2)))
            if "xyz" in references[gname]:
                ref_xyz = np.asarray(references[gname]["xyz"], dtype=np.float64)
                record["dr_ref_pc"] = float(np.linalg.norm(mu_x - ref_xyz))
        matches[gname] = record
    return matches


def best_jaccard_overlap(
    ref_mask: np.ndarray,
    trial_labels: np.ndarray,
) -> tuple[float, float, float, int]:
    """Find the trial cluster maximizing Jaccard similarity with ``ref_mask``.

    Returns
    -------
    jaccard, recall, precision, label : tuple[float, float, float, int]
        ``label = -1`` when no clustered trial star overlaps ``ref_mask``.
    """
    ref_mask = np.asarray(ref_mask, dtype=bool)
    trial_labels = np.asarray(trial_labels)
    ref_count = int(ref_mask.sum())
    if ref_count == 0:
        return 0.0, 0.0, 0.0, -1

    pos_hits = trial_labels[ref_mask]
    pos_hits = pos_hits[pos_hits >= 0]
    if len(pos_hits) == 0:
        return 0.0, 0.0, 0.0, -1

    vals, counts = np.unique(pos_hits, return_counts=True)
    best = (0.0, 0.0, 0.0, -1)
    for cl_id, inter in zip(vals, counts):
        cl_size = int(np.sum(trial_labels == cl_id))
        union = ref_count + cl_size - int(inter)
        jacc = int(inter) / union if union > 0 else 0.0
        if jacc > best[0]:
            rec = int(inter) / ref_count
            prec = int(inter) / cl_size if cl_size > 0 else 0.0
            best = (float(jacc), float(rec), float(prec), int(cl_id))
    return best

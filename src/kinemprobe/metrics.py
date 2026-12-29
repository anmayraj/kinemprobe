"""Summary metrics, partition consistency, and k-distance percolation diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors


def cluster_summary(
    uvw: np.ndarray,
    labels: np.ndarray,
    compact_sigma_kms: float = 3.0,
) -> dict:
    """Compute summary statistics for a clustering label vector (``-1`` denotes noise)."""
    uvw = np.asarray(uvw, dtype=np.float64)
    labels = np.asarray(labels)
    n_tot = len(labels)
    unique_cl = [int(k) for k in np.unique(labels) if k >= 0]
    n_cl = len(unique_cl)
    n_clustered = int(np.sum(labels >= 0))

    if n_cl == 0 or n_tot == 0:
        return {
            "n_clusters": 0,
            "n_clustered": 0,
            "pct_clustered": 0.0,
            "n_noise": int(n_tot),
            "largest_cluster_n": 0,
            "largest_cluster_pct": 0.0,
            "largest_cluster_sigma3d_kms": 0.0,
            "max_cluster_sigma3d_kms": 0.0,
            "median_cluster_sigma3d_kms": 0.0,
            "n_clusters_ge_15": 0,
            "n_clusters_ge_30": 0,
            "n_compact": 0,
        }

    sizes = []
    sigmas = []
    for k in unique_cl:
        m = labels == k
        sizes.append(int(m.sum()))
        pts = uvw[m]
        sigmas.append(float(np.sqrt(np.sum(np.var(pts, axis=0, ddof=0)))))

    idx_max = int(np.argmax(sizes))
    return {
        "n_clusters": n_cl,
        "n_clustered": n_clustered,
        "pct_clustered": float(100.0 * n_clustered / n_tot),
        "n_noise": int(n_tot - n_clustered),
        "largest_cluster_n": int(sizes[idx_max]),
        "largest_cluster_pct": float(100.0 * sizes[idx_max] / n_tot),
        "largest_cluster_sigma3d_kms": float(sigmas[idx_max]),
        "max_cluster_sigma3d_kms": float(np.max(sigmas)),
        "median_cluster_sigma3d_kms": float(np.median(sigmas)),
        "n_clusters_ge_15": int(sum(s >= 15 for s in sizes)),
        "n_clusters_ge_30": int(sum(s >= 30 for s in sizes)),
        "n_compact": int(sum(sg < compact_sigma_kms for sg in sigmas)),
    }


def partition_agreement(labels_a: np.ndarray, labels_b: np.ndarray) -> dict[str, float | int]:
    """Compute Adjusted Rand Index (ARI) between two partitions across three scopes.

    Reports ARI on the full dataset, on the union of stars clustered by either method,
    and on the intersection of stars clustered by both methods.
    """
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    if len(a) != len(b):
        raise ValueError(f"Label lengths must match ({len(a)} vs {len(b)}).")

    mask_union = (a >= 0) | (b >= 0)
    mask_both = (a >= 0) & (b >= 0)
    return {
        "ari_all": float(adjusted_rand_score(a, b)),
        "ari_union_clustered": float(adjusted_rand_score(a[mask_union], b[mask_union]))
        if mask_union.any()
        else 0.0,
        "ari_both_clustered": float(adjusted_rand_score(a[mask_both], b[mask_both]))
        if mask_both.any()
        else 0.0,
        "n_union_clustered": int(mask_union.sum()),
        "n_both_clustered": int(mask_both.sum()),
    }


def k_distance_curves(
    uvw: np.ndarray,
    k_values: Sequence[int] = (5, 10, 15, 20),
) -> dict[int, np.ndarray]:
    """Compute sorted k-nearest-neighbor Euclidean distances for percolation diagnostics.

    Uses ``n_neighbors = max(k_values)`` (including self at index 0, so the k-th neighbor
    distance excluding self sits at column ``k - 1`` when using standard DBSCAN convention
    where a point is counted among its own ``MinPts`` neighborhood, matching scikit-learn).
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    if len(k_values) == 0:
        raise ValueError("k_values must be non-empty.")
    max_k = int(max(k_values))
    if max_k > len(uvw):
        raise ValueError(f"max(k_values)={max_k} exceeds sample size {len(uvw)}.")

    nn = NearestNeighbors(n_neighbors=max_k, algorithm="kd_tree").fit(uvw)
    dists, _ = nn.kneighbors(uvw)
    return {int(k): np.sort(dists[:, int(k) - 1]) for k in k_values}

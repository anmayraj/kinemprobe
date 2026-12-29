"""Percolation sweeps, multi-algorithm benchmarking, and stability analysis."""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS
from sklearn.mixture import GaussianMixture

from .metrics import cluster_summary
from .phase_space import propagate_measurement_errors
from .references import CANONICAL_BANYAN_2018, best_jaccard_overlap, match_clusters_to_references

DEFAULT_EPS_GRID = (0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00, 5.00)
DEFAULT_MINPTS_GRID = (5, 10, 15, 20)


def sweep_dbscan(
    uvw: np.ndarray,
    eps_grid: Sequence[float] = DEFAULT_EPS_GRID,
    minpts_grid: Sequence[int] = DEFAULT_MINPTS_GRID,
    references: Mapping[str, Mapping] | None = CANONICAL_BANYAN_2018,
    xyz: np.ndarray | None = None,
    max_dv_kms: float = 5.0,
    compact_sigma_kms: float = 4.0,
) -> pd.DataFrame:
    """Run a full DBSCAN ``(eps, MinPts)`` percolation grid in unscaled velocity space."""
    uvw = np.asarray(uvw, dtype=np.float64)
    rows = []
    for minpts in minpts_grid:
        for eps in eps_grid:
            t0 = time.perf_counter()
            labels = DBSCAN(eps=float(eps), min_samples=int(minpts)).fit_predict(uvw)
            runtime = time.perf_counter() - t0
            summary = cluster_summary(uvw, labels, compact_sigma_kms=3.0)
            row = {
                "eps_kms": float(eps),
                "minpts": int(minpts),
                "runtime_s": float(runtime),
                **summary,
            }
            if references is not None:
                matches = match_clusters_to_references(
                    uvw,
                    labels,
                    references=references,
                    xyz=xyz,
                    max_dv_kms=max_dv_kms,
                    compact_sigma_kms=compact_sigma_kms,
                )
                row["n_matched"] = int(len(matches))
                row["n_matched_compact"] = int(sum(m["is_compact"] for m in matches.values()))
            rows.append(row)
    return pd.DataFrame(rows)


def detect_percolation_onset(
    sweep_df: pd.DataFrame,
    minpts: int = 10,
    max_largest_pct: float = 5.0,
    max_sigma3d_kms: float = 4.0,
) -> dict[str, float | int | None]:
    """Identify the largest pre-percolation ``eps`` and first percolated ``eps`` for a fixed ``MinPts``."""
    sub = sweep_df[sweep_df["minpts"] == int(minpts)].sort_values("eps_kms")
    if sub.empty:
        raise ValueError(f"No rows found for minpts={minpts}.")

    percolated = sub[
        (sub["largest_cluster_pct"] > max_largest_pct)
        | (sub["largest_cluster_sigma3d_kms"] > max_sigma3d_kms)
    ]
    pre = sub[~sub.index.isin(percolated.index)]

    first_perc_eps = float(percolated.iloc[0]["eps_kms"]) if not percolated.empty else None
    pre_valid = pre if first_perc_eps is None else pre[pre["eps_kms"] < first_perc_eps]
    last_pre_eps = float(pre_valid.iloc[-1]["eps_kms"]) if not pre_valid.empty else None

    return {
        "minpts": int(minpts),
        "last_pre_percolation_eps_kms": last_pre_eps,
        "first_percolated_eps_kms": first_perc_eps,
        "percolated_largest_n": int(percolated.iloc[0]["largest_cluster_n"])
        if not percolated.empty
        else None,
        "percolated_sigma3d_kms": float(percolated.iloc[0]["largest_cluster_sigma3d_kms"])
        if not percolated.empty
        else None,
    }


def benchmark_algorithms(
    uvw: np.ndarray,
    xyz: np.ndarray | None = None,
    references: Mapping[str, Mapping] | None = CANONICAL_BANYAN_2018,
    dbscan_configs: Sequence[tuple[float, int]] = ((1.00, 10), (1.25, 10), (2.00, 10)),
    hdbscan_configs: Sequence[tuple[int, int, str, float, float]] = (
        (25, 10, "eom", 0.0, 0.0),
        (25, 10, "leaf", 0.0, 0.0),
        (25, 10, "leaf", 1.25, 0.0),
        (25, 10, "leaf", 1.25, 0.5),
    ),
    optics_xi_values: Sequence[float] = (0.02, 0.05, 0.10),
    optics_min_cluster_size: int = 15,
    optics_max_eps: float = 3.0,
    gmm_k_range: Sequence[int] = range(1, 16),
    velocity_clip_kms: float | None = None,
    random_state: int = 42,
    max_dv_kms: float = 5.0,
    compact_sigma_kms: float = 4.0,
) -> tuple[pd.DataFrame, dict]:
    """Benchmark DBSCAN, HDBSCAN, OPTICS, and full-covariance GMM on a velocity array.

    HDBSCAN configs are tuples ``(min_cluster_size, min_samples, method, cluster_selection_epsilon, prob_threshold)``.
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    if velocity_clip_kms is not None:
        keep = np.max(np.abs(uvw), axis=1) < float(velocity_clip_kms)
        uvw_eval = uvw[keep]
        xyz_eval = xyz[keep] if xyz is not None else None
    else:
        uvw_eval = uvw
        xyz_eval = xyz

    rows = []
    details: dict = {"n_stars": int(len(uvw_eval)), "labels": {}, "gmm_bic": {}}

    def _record(name: str, algorithm: str, labels: np.ndarray, runtime: float) -> None:
        summary = cluster_summary(uvw_eval, labels, compact_sigma_kms=3.0)
        row = {
            "config": name,
            "algorithm": algorithm,
            "runtime_s": float(runtime),
            **summary,
        }
        if references is not None:
            matches = match_clusters_to_references(
                uvw_eval,
                labels,
                references=references,
                xyz=xyz_eval,
                max_dv_kms=max_dv_kms,
                compact_sigma_kms=compact_sigma_kms,
            )
            row["n_matched"] = int(len(matches))
            row["n_matched_compact"] = int(sum(m["is_compact"] for m in matches.values()))
        rows.append(row)
        details["labels"][name] = labels

    for eps, minpts in dbscan_configs:
        t0 = time.perf_counter()
        lbl = DBSCAN(eps=float(eps), min_samples=int(minpts)).fit_predict(uvw_eval)
        _record(f"DBSCAN(eps={eps:.2f}, minpts={minpts})", "DBSCAN", lbl, time.perf_counter() - t0)

    for mcs, ms, method, cse, pthr in hdbscan_configs:
        t0 = time.perf_counter()
        model = HDBSCAN(
            min_cluster_size=int(mcs),
            min_samples=int(ms),
            cluster_selection_method=method,
            cluster_selection_epsilon=float(cse),
            copy=True,
            algorithm="kd_tree",
        ).fit(uvw_eval)
        lbl = model.labels_.copy()
        if pthr > 0.0:
            lbl[model.probabilities_ < float(pthr)] = -1
        tag = f"HDBSCAN(mcs={mcs}, ms={ms}, {method}, cse={cse:.2f}, p>={pthr:.1f})"
        _record(tag, "HDBSCAN", lbl, time.perf_counter() - t0)

    for xi in optics_xi_values:
        t0 = time.perf_counter()
        lbl = OPTICS(
            min_samples=10,
            xi=float(xi),
            min_cluster_size=int(optics_min_cluster_size),
            max_eps=float(optics_max_eps),
        ).fit_predict(uvw_eval)
        _record(f"OPTICS(xi={xi:.2f}, mcs={optics_min_cluster_size})", "OPTICS", lbl, time.perf_counter() - t0)

    if len(gmm_k_range) > 0:
        best_bic = np.inf
        best_k = None
        best_model = None
        best_runtime = 0.0
        bic_map: dict[int, float] = {}
        for k in gmm_k_range:
            t0 = time.perf_counter()
            gm = GaussianMixture(
                n_components=int(k),
                covariance_type="full",
                n_init=2,
                random_state=random_state,
            ).fit(uvw_eval)
            rt = time.perf_counter() - t0
            bic = float(gm.bic(uvw_eval))
            bic_map[int(k)] = bic
            if bic < best_bic:
                best_bic = bic
                best_k = int(k)
                best_model = gm
                best_runtime = rt
        details["gmm_bic"] = bic_map
        details["gmm_best_k"] = best_k
        assert best_model is not None and best_k is not None
        lbl = best_model.predict(uvw_eval)
        cov_sigs = [float(np.sqrt(np.trace(c))) for c in best_model.covariances_]
        details["gmm_component_sigma3d_kms"] = cov_sigs
        _record(f"GMM(K={best_k}, full)", "GMM", lbl, best_runtime)

    return pd.DataFrame(rows), details


def run_error_stability(
    df: pd.DataFrame,
    group_masks: Mapping[str, np.ndarray],
    n_trials: int = 200,
    eps: float = 1.25,
    min_samples: int = 10,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Monte Carlo Gaia measurement-error propagation stability for DBSCAN clusters."""
    rng = np.random.default_rng(seed)
    jacc_log: dict[str, list[float]] = {g: [] for g in group_masks}
    rec_log: dict[str, list[float]] = {g: [] for g in group_masks}
    prec_log: dict[str, list[float]] = {g: [] for g in group_masks}

    for _ in range(int(n_trials)):
        _, uvw_trial = propagate_measurement_errors(df, rng)
        labels_trial = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(uvw_trial)
        for gname, mask in group_masks.items():
            j, r, p, _ = best_jaccard_overlap(mask, labels_trial)
            jacc_log[gname].append(j)
            rec_log[gname].append(r)
            prec_log[gname].append(p)

    return _summarize_stability(jacc_log, rec_log, prec_log)


def run_subsample_stability(
    uvw: np.ndarray,
    group_masks: Mapping[str, np.ndarray],
    frac: float = 0.8,
    n_trials: int = 200,
    eps: float = 1.25,
    min_samples: int = 10,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Random subsampling stability (without replacement) for DBSCAN clusters."""
    uvw = np.asarray(uvw, dtype=np.float64)
    if not (0.0 < frac < 1.0):
        raise ValueError("frac must lie strictly between 0 and 1.")
    n_tot = len(uvw)
    n_sub = int(round(frac * n_tot))
    rng = np.random.default_rng(seed)

    jacc_log: dict[str, list[float]] = {g: [] for g in group_masks}
    rec_log: dict[str, list[float]] = {g: [] for g in group_masks}
    prec_log: dict[str, list[float]] = {g: [] for g in group_masks}

    for _ in range(int(n_trials)):
        idx = rng.choice(n_tot, size=n_sub, replace=False)
        labels_sub = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(uvw[idx])
        for gname, mask in group_masks.items():
            sub_mask = np.asarray(mask, dtype=bool)[idx]
            j, r, p, _ = best_jaccard_overlap(sub_mask, labels_sub)
            jacc_log[gname].append(j)
            rec_log[gname].append(r)
            prec_log[gname].append(p)

    return _summarize_stability(jacc_log, rec_log, prec_log)


def run_quality_cut_sensitivity(
    uvw: np.ndarray,
    masks_dict: Mapping[str, np.ndarray],
    references: Mapping[str, Mapping] = CANONICAL_BANYAN_2018,
    xyz: np.ndarray | None = None,
    eps: float = 1.25,
    min_samples: int = 10,
    max_dv_kms: float = 5.0,
) -> pd.DataFrame:
    """Evaluate DBSCAN cluster recovery across user-defined quality-cut subsets."""
    uvw = np.asarray(uvw, dtype=np.float64)
    rows = []
    for subset_name, mask in masks_dict.items():
        m = np.asarray(mask, dtype=bool)
        uvw_sub = uvw[m]
        xyz_sub = xyz[m] if xyz is not None else None
        labels = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(uvw_sub)
        summary = cluster_summary(uvw_sub, labels)
        matches = match_clusters_to_references(
            uvw_sub, labels, references=references, xyz=xyz_sub, max_dv_kms=max_dv_kms
        )
        row: dict = {
            "subset": str(subset_name),
            "n_stars": int(m.sum()),
            "pct_sample": float(100.0 * m.mean()),
            "n_clusters": int(summary["n_clusters"]),
            "n_matched": int(len(matches)),
            "n_unmatched": int(summary["n_clusters"] - len(matches)),
        }
        for gname, minfo in matches.items():
            row[f"{gname}_n"] = int(minfo["n_members"])
            row[f"{gname}_sigma3d"] = float(minfo["sigma_3d_kms"])
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_stability(
    jacc_log: dict[str, list[float]],
    rec_log: dict[str, list[float]],
    prec_log: dict[str, list[float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for gname in jacc_log:
        j = np.asarray(jacc_log[gname], dtype=np.float64)
        r = np.asarray(rec_log[gname], dtype=np.float64)
        p = np.asarray(prec_log[gname], dtype=np.float64)
        out[gname] = {
            "jaccard_mean": float(np.mean(j)),
            "jaccard_std": float(np.std(j, ddof=0)),
            "recall_mean": float(np.mean(r)),
            "recall_std": float(np.std(r, ddof=0)),
            "precision_mean": float(np.mean(p)),
            "precision_std": float(np.std(p, ddof=0)),
            "persistence_p_ge_0p5": float(np.mean(j >= 0.5)),
        }
    return out

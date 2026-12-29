"""Featureless null-model generators and false-positive clustering benchmarks.

Uses explicit ``numpy.random.Generator`` sampling from fitted Gaussian Mixture
parameters (avoiding scikit-learn's internal ``random_state`` reset when calling
``GaussianMixture.sample()`` repeatedly with a fixed integer seed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture

from .metrics import cluster_summary


@dataclass(frozen=True)
class FittedGMMNull:
    """Parameters of a fitted multivariate Gaussian Mixture null model."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @property
    def n_components(self) -> int:
        return int(len(self.weights))


def fit_gmm_null(
    uvw: np.ndarray,
    n_components: int = 3,
    n_init: int = 3,
    random_state: int = 42,
) -> FittedGMMNull:
    """Fit a smooth full-covariance GMM background model once for repeated independent draws."""
    uvw = np.asarray(uvw, dtype=np.float64)
    gmm = GaussianMixture(
        n_components=int(n_components),
        covariance_type="full",
        n_init=int(n_init),
        random_state=int(random_state),
    ).fit(uvw)
    return FittedGMMNull(
        weights=gmm.weights_.copy(),
        means=gmm.means_.copy(),
        covariances=gmm.covariances_.copy(),
    )


def sample_gaussian_null(uvw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw a synthetic sample from a single multivariate Gaussian matched to ``uvw``."""
    uvw = np.asarray(uvw, dtype=np.float64)
    mu = np.mean(uvw, axis=0)
    cov = np.cov(uvw, rowvar=False)
    return rng.multivariate_normal(mu, cov, size=len(uvw))


def sample_gmm_null(
    n_samples: int,
    model: FittedGMMNull,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw an independent synthetic sample from a :class:`FittedGMMNull` using ``rng``."""
    comp_ids = rng.choice(model.n_components, size=int(n_samples), p=model.weights)
    syn = np.empty((int(n_samples), model.means.shape[1]), dtype=np.float64)
    for ci in range(model.n_components):
        mask = comp_ids == ci
        count = int(mask.sum())
        if count > 0:
            syn[mask] = rng.multivariate_normal(model.means[ci], model.covariances[ci], size=count)
    return syn


def sample_shuffled_null(uvw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently permute each velocity axis to destroy multi-dimensional substructure."""
    uvw = np.asarray(uvw, dtype=np.float64)
    syn = np.empty_like(uvw)
    for col in range(uvw.shape[1]):
        syn[:, col] = rng.permutation(uvw[:, col])
    return syn


def default_algorithms() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Default reference clustering callables matching the JoAA benchmark setup."""
    return {
        "dbscan_1p25": lambda x: DBSCAN(eps=1.25, min_samples=10).fit_predict(x),
        "hdbscan_25_leaf": lambda x: HDBSCAN(
            min_cluster_size=25,
            min_samples=10,
            cluster_selection_method="leaf",
            copy=True,
            algorithm="kd_tree",
        ).fit_predict(x),
    }


def run_null_benchmark(
    uvw: np.ndarray,
    algorithms: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
    null_models: Sequence[str] = ("gaussian", "gmm3", "shuffled"),
    n_realizations: int = 20,
    seed: int = 42,
    compact_sigma_kms: float = 3.0,
) -> tuple[dict, pd.DataFrame]:
    """Run featureless null-model false-positive tests across clustering algorithms.

    Returns
    -------
    summary : dict
        Nested dictionary ``summary[null_name][alg_name][metric] = {mean, std, min, max, values}``.
    trials_df : pd.DataFrame
        Tidy per-realization table with one row per ``(null_model, algorithm, trial)``.
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    algs = dict(default_algorithms() if algorithms is None else algorithms)
    rng = np.random.default_rng(seed)

    gmm_cache: dict[str, FittedGMMNull] = {}
    for nm in null_models:
        if nm.startswith("gmm") and nm[3:].isdigit():
            gmm_cache[nm] = fit_gmm_null(uvw, n_components=int(nm[3:]), random_state=seed)
        elif nm not in ("gaussian", "shuffled"):
            raise ValueError(
                f"Unknown null model '{nm}'. Supported: 'gaussian', 'shuffled', 'gmm<K>' (e.g. 'gmm3')."
            )

    summary: dict = {}
    trial_rows: list[dict] = []
    metric_keys = (
        "n_clusters",
        "n_clustered",
        "pct_clustered",
        "largest_cluster_n",
        "n_clusters_ge_15",
        "n_clusters_ge_30",
        "n_compact",
    )

    for nm in null_models:
        by_alg: dict[str, list[dict]] = {a: [] for a in algs}
        for ti in range(int(n_realizations)):
            if nm == "gaussian":
                syn = sample_gaussian_null(uvw, rng)
            elif nm == "shuffled":
                syn = sample_shuffled_null(uvw, rng)
            else:
                syn = sample_gmm_null(len(uvw), gmm_cache[nm], rng)

            for alg_name, fn in algs.items():
                labels = fn(syn)
                stats = cluster_summary(syn, labels, compact_sigma_kms=compact_sigma_kms)
                by_alg[alg_name].append(stats)
                trial_rows.append(
                    {
                        "null_model": nm,
                        "algorithm": alg_name,
                        "trial": ti,
                        **stats,
                    }
                )

        summary[nm] = {}
        for alg_name, runs in by_alg.items():
            summary[nm][alg_name] = {
                key: {
                    "mean": float(np.mean([r[key] for r in runs])),
                    "std": float(np.std([r[key] for r in runs], ddof=0)),
                    "min": float(np.min([r[key] for r in runs])),
                    "max": float(np.max([r[key] for r in runs])),
                    "values": [float(r[key]) for r in runs],
                }
                for key in metric_keys
            }

    return summary, pd.DataFrame(trial_rows)

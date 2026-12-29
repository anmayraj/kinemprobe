"""Okabe-Ito colorblind-safe diagnostic plotting helpers (headless Agg safe)."""

from __future__ import annotations

from typing import Mapping

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OKABE_ITO = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#000000",  # black
)


def plot_k_distance(
    curves: Mapping[int, np.ndarray],
    highlight_band: tuple[float, float] | None = (1.0, 1.5),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot sorted k-NN distance curves for DBSCAN radius selection."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (k, d) in enumerate(sorted(curves.items())):
        ax.plot(np.arange(len(d)), d, label=f"k = {k}", color=OKABE_ITO[i % len(OKABE_ITO)], lw=1.6)
    if highlight_band is not None:
        ax.axhspan(highlight_band[0], highlight_band[1], color="#009E73", alpha=0.12, label="Pre-percolation band")
    ax.set_xlabel("Stars sorted by k-NN distance")
    ax.set_ylabel(r"$k$-NN velocity distance ($\mathrm{km\,s^{-1}}$)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    return ax


def plot_percolation_curve(
    sweep_df: pd.DataFrame,
    minpts: int = 10,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot cluster count and largest-cluster size vs. DBSCAN epsilon."""
    sub = sweep_df[sweep_df["minpts"] == int(minpts)].sort_values("eps_kms")
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.2))
    ax2 = ax.twinx()
    l1 = ax.plot(sub["eps_kms"], sub["n_clusters"], "-o", color=OKABE_ITO[0], label="Cluster count")
    l2 = ax2.plot(
        sub["eps_kms"],
        sub["largest_cluster_n"],
        "-s",
        color=OKABE_ITO[1],
        label="Largest cluster N",
    )
    ax.set_xlabel(r"DBSCAN $\varepsilon$ ($\mathrm{km\,s^{-1}}$)")
    ax.set_ylabel("Number of clusters", color=OKABE_ITO[0])
    ax2.set_ylabel("Largest cluster size", color=OKABE_ITO[1])
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=False)
    ax.grid(True, alpha=0.25)
    return ax


def plot_null_comparison(
    summary: dict,
    metric: str = "n_clusters",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Bar chart comparing mean +/- std false-positive counts across null models."""
    null_names = list(summary.keys())
    alg_names = list(next(iter(summary.values())).keys()) if null_names else []
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(null_names))
    width = 0.78 / max(len(alg_names), 1)
    for i, alg in enumerate(alg_names):
        means = [summary[nm][alg][metric]["mean"] for nm in null_names]
        stds = [summary[nm][alg][metric]["std"] for nm in null_names]
        ax.bar(
            x + (i - (len(alg_names) - 1) / 2.0) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            color=OKABE_ITO[i % len(OKABE_ITO)],
            label=alg,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(null_names)
    ax.set_ylabel(metric.replace("_", " "))
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    return ax

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kinemprobe.cli import main
from kinemprobe.metrics import k_distance_curves
from kinemprobe.plotting import plot_k_distance, plot_null_comparison, plot_percolation_curve


def _make_csv(path):
    rng = np.random.default_rng(2026)
    n = 150
    df = pd.DataFrame(
        {
            "ra": rng.uniform(0.0, 360.0, n),
            "dec": rng.uniform(-80.0, 80.0, n),
            "parallax": rng.uniform(21.0, 80.0, n),
            "parallax_error": rng.uniform(0.01, 0.2, n),
            "pmra": rng.normal(0.0, 40.0, n),
            "pmra_error": rng.uniform(0.02, 0.2, n),
            "pmdec": rng.normal(0.0, 40.0, n),
            "pmdec_error": rng.uniform(0.02, 0.2, n),
            "radial_velocity": rng.normal(0.0, 20.0, n),
            "radial_velocity_error": rng.uniform(0.1, 1.5, n),
            "ruwe": rng.uniform(0.9, 1.6, n),
            "phot_g_mean_mag": rng.uniform(7.0, 14.0, n),
            "phot_bp_mean_mag": rng.uniform(7.5, 15.0, n),
            "phot_rp_mean_mag": rng.uniform(6.5, 13.0, n),
        }
    )
    df.to_csv(path, index=False)


def test_cli_audit_sweep_nulls(tmp_path):
    csv_path = tmp_path / "sample.csv"
    audit_json = tmp_path / "audit.json"
    sweep_csv = tmp_path / "sweep.csv"
    nulls_json = tmp_path / "nulls.json"
    _make_csv(csv_path)

    assert main(["audit", str(csv_path), "--out", str(audit_json)]) == 0
    assert json.loads(audit_json.read_text(encoding="utf-8"))["n_total"] == 150

    assert main(["sweep", str(csv_path), "--eps", "1.5", "3.0", "--minpts", "5", "--out", str(sweep_csv)]) == 0
    df_sweep = pd.read_csv(sweep_csv)
    assert len(df_sweep) == 2

    assert main(["nulls", str(csv_path), "--trials", "2", "--models", "gaussian", "--out", str(nulls_json)]) == 0
    nulls = json.loads(nulls_json.read_text(encoding="utf-8"))
    assert "gaussian" in nulls


def test_plotting_helpers_headless():
    rng = np.random.default_rng(1)
    uvw = rng.normal(0.0, 10.0, (80, 3))
    curves = k_distance_curves(uvw, (5, 10))
    ax1 = plot_k_distance(curves)
    assert ax1.get_ylabel()

    sweep_df = pd.DataFrame(
        {
            "eps_kms": [1.0, 2.0],
            "minpts": [10, 10],
            "n_clusters": [2, 1],
            "largest_cluster_n": [20, 60],
        }
    )
    ax2 = plot_percolation_curve(sweep_df, minpts=10)
    assert ax2.get_xlabel()

    summary = {"gaussian": {"dbscan": {"n_clusters": {"mean": 0.0, "std": 0.0}}}}
    ax3 = plot_null_comparison(summary)
    assert len(ax3.patches) == 1
    plt.close("all")

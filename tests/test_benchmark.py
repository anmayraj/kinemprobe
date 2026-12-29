import numpy as np
from sklearn.cluster import DBSCAN

from kinemprobe.benchmark import (
    benchmark_algorithms,
    detect_percolation_onset,
    run_quality_cut_sensitivity,
    run_subsample_stability,
    sweep_dbscan,
)
from kinemprobe.references import CANONICAL_BANYAN_2018


def _synthetic_moving_groups() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    hya = np.array(CANONICAL_BANYAN_2018["Hyades"]["uvw"]) + rng.normal(0.0, 0.5, (50, 3))
    uma = np.array(CANONICAL_BANYAN_2018["Ursa Major"]["uvw"]) + rng.normal(0.0, 0.5, (40, 3))
    disc = rng.normal([0.0, -10.0, -5.0], [12.0, 10.0, 8.0], (400, 3))
    uvw = np.vstack([hya, uma, disc])
    xyz = rng.normal(0.0, 20.0, uvw.shape)
    return uvw, xyz


def test_sweep_dbscan_and_percolation_detection():
    uvw, xyz = _synthetic_moving_groups()
    df_sweep = sweep_dbscan(uvw, eps_grid=[1.5, 2.5, 8.0], minpts_grid=[10], xyz=xyz)
    assert len(df_sweep) == 3
    assert {"eps_kms", "minpts", "n_clusters", "n_matched", "n_matched_compact"}.issubset(df_sweep.columns)
    onset = detect_percolation_onset(df_sweep, minpts=10, max_largest_pct=20.0, max_sigma3d_kms=4.0)
    assert onset["first_percolated_eps_kms"] == 8.0


def test_benchmark_algorithms_runs_all_families():
    uvw, xyz = _synthetic_moving_groups()
    table, details = benchmark_algorithms(
        uvw,
        xyz=xyz,
        dbscan_configs=((2.0, 10),),
        hdbscan_configs=((20, 8, "leaf", 0.0, 0.0),),
        optics_xi_values=(0.05,),
        gmm_k_range=(1, 2, 3),
        velocity_clip_kms=100.0,
        random_state=42,
    )
    assert set(table["algorithm"]) == {"DBSCAN", "HDBSCAN", "OPTICS", "GMM"}
    assert "gmm_best_k" in details
    assert len(details["gmm_bic"]) == 3


def test_subsample_stability_recovers_tight_group():
    uvw, _ = _synthetic_moving_groups()
    mask_hya = np.zeros(len(uvw), dtype=bool)
    mask_hya[:50] = True
    stab = run_subsample_stability(uvw, {"Hyades": mask_hya}, frac=0.8, n_trials=10, eps=2.0, min_samples=10, seed=5)
    assert stab["Hyades"]["jaccard_mean"] > 0.7
    assert 0.0 <= stab["Hyades"]["precision_mean"] <= 1.0


def test_quality_cut_sensitivity_shape():
    uvw, xyz = _synthetic_moving_groups()
    full_mask = np.ones(len(uvw), dtype=bool)
    half_mask = np.zeros(len(uvw), dtype=bool)
    half_mask[:250] = True
    df_q = run_quality_cut_sensitivity(uvw, {"full": full_mask, "half": half_mask}, xyz=xyz, eps=2.0, min_samples=10)
    assert len(df_q) == 2
    assert list(df_q["subset"]) == ["full", "half"]
    # Sanity check DBSCAN directly matches count
    labels_full = DBSCAN(eps=2.0, min_samples=10).fit_predict(uvw)
    assert df_q.iloc[0]["n_clusters"] == len({k for k in labels_full if k >= 0})

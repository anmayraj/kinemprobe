"""Quickstart example: run kinemprobe diagnostics on any Gaia DR3 6D CSV."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from kinemprobe import (
    add_phase_space_columns,
    detect_percolation_onset,
    run_null_benchmark,
    sweep_dbscan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run kinemprobe quickstart on a Gaia DR3 CSV.")
    parser.add_argument("csv", help="Path to Gaia-like CSV with 6D astrometry and radial velocities.")
    parser.add_argument("--null-trials", type=int, default=5, help="Realizations per null model.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df_ps, xyz, uvw, audit = add_phase_space_columns(df, verify_astropy=True)
    print(f"Loaded {audit['n_total']} stars (max UVW diff vs Astropy = {audit['fast_transform_max_uvw_err_kms']:.2e} km/s)")

    sweep_df = sweep_dbscan(uvw, xyz=xyz, minpts_grid=(10,))
    onset = detect_percolation_onset(sweep_df, minpts=10)
    print("Percolation onset (MinPts=10):", json.dumps(onset, indent=2))

    null_summary, _ = run_null_benchmark(uvw, n_realizations=args.null_trials, seed=42)
    for nm, algs in null_summary.items():
        db = algs["dbscan_1p25"]["n_clusters"]
        hdb = algs["hdbscan_25_leaf"]["n_clusters"]
        print(f"Null '{nm}': DBSCAN={db['mean']:.2f}+/-{db['std']:.2f}, HDBSCAN-leaf={hdb['mean']:.2f}+/-{hdb['std']:.2f}")


if __name__ == "__main__":
    main()

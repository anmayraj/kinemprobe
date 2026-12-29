# kinemprobe

**Diagnostic percolation mapping, multi-algorithm benchmarking, featureless null testing, and empirical CMD validation for Galactic velocity-space clustering.**

`kinemprobe` is a lightweight, reproducible Python package and CLI designed for researchers applying unsupervised clustering (DBSCAN, HDBSCAN, OPTICS, GMM) to Gaia-like 6D astrometric catalogs.

---

## Features

- **Exact 6D phase-space transformations (`kinemprobe.phase_space`):** Vectorized ICRS → heliocentric Galactic `(X, Y, Z)` [pc] and `(U, V, W)` [km s⁻¹] transformation cross-verified against `astropy.coordinates.SkyCoord` to machine precision, plus Monte Carlo error propagation.
- **Reference catalogs & matching (`kinemprobe.references`):** Verbatim 2018 BANYAN Σ 6D centroids (Gagné et al. 2018; Zenodo `10.5281/zenodo.1165085`), CSV/JSON custom catalog loader, greedy 1-to-1 nearest-centroid matching, and Jaccard overlap scoring.
- **Percolation & multi-algorithm benchmarking (`kinemprobe.benchmark`):** Full `(eps, MinPts)` DBSCAN sweeps, programmatic percolation-onset detection, side-by-side DBSCAN / HDBSCAN (including `cluster_selection_epsilon` and membership-probability filtering) / OPTICS (`xi` sweep) / full-covariance GMM benchmarks, velocity clipping, error-propagation stability, subsampling stability, and quality-cut sensitivity.
- **Featureless null-model false-positive suite (`kinemprobe.nulls`):** Independent single-Gaussian, multi-component GMM Schwarzschild disc (using explicit `numpy.random.Generator` draws to avoid scikit-learn's repeated-seed bug), and coordinate-shuffled velocity null benchmarks.
- **Empirical CMD validation (`kinemprobe.cmd_validation`):** Non-parametric PCHIP empirical main-sequence ridge fitting with explicit cluster-exclusion support and colour-matched field bootstrap tests (`Delta M_G`, MAD, `p_brighter`, `p_tighter_mad`).
- **Colorblind-safe plots (`kinemprobe.plotting`) & CLI (`kinemprobe`).**

---

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python `>=3.10`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `astropy`, and `matplotlib`.

---

## Quickstart (Python)

```python
import pandas as pd
from kinemprobe import (
    add_phase_space_columns,
    detect_percolation_onset,
    evaluate_cmd_residuals,
    fit_empirical_ms_ridge,
    run_null_benchmark,
    sweep_dbscan,
)

df = pd.read_csv("gaia_dr3_50pc.csv")
df_ps, xyz, uvw, audit = add_phase_space_columns(df, verify_astropy=True)

sweep = sweep_dbscan(uvw, xyz=xyz, minpts_grid=(10,))
print(detect_percolation_onset(sweep, minpts=10))

null_summary, trials_df = run_null_benchmark(uvw, n_realizations=20, seed=42)
```

## Quickstart (CLI)

```bash
kinemprobe audit gaia_dr3_50pc.csv --out audit.json
kinemprobe sweep gaia_dr3_50pc.csv --out sweep.csv
kinemprobe nulls gaia_dr3_50pc.csv --trials 20 --out nulls.json
kinemprobe cmd gaia_dr3_50pc.csv --labels labels.csv --exclude-clustered --out cmd.json
```

---

## Running Tests

```bash
pytest -v
```

---

## Related Publication & Data Archive

`kinemprobe` generalizes the methodology developed for the accompanying benchmark study (*"Density-Dependent Percolation, Multi-Algorithm Benchmarking, and Astrophysical Validation of Unsupervised Moving-Group Recovery in the Gaia DR3 50 pc Sample"*, submitted to *Journal of Astrophysics and Astronomy*; archival reproduction code/data: https://doi.org/10.5281/zenodo.25741428).

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Licensed under the **MIT License** ([LICENSE](LICENSE)).

## Author

Anmay Raj — Independent Researcher, Department of Physics, Begusarai, Bihar, India (`anmayraj20@gmail.com`, ORCID: [0009-0002-2678-7967](https://orcid.org/0009-0002-2678-7967)).

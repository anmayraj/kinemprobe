---
title: 'kinemprobe: Percolation mapping, multi-algorithm benchmarking, and null testing for Galactic velocity-space clustering'
tags:
  - Python
  - astronomy
  - astrophysics
  - Gaia
  - clustering
  - moving groups
  - reproducibility
authors:
  - name: Anmay Raj
    orcid: 0009-0002-2678-7967
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, Department of Physics, Begusarai, Bihar, India
    index: 1
date: 29 December 2026
bibliography: paper.bib
---

# Summary

`kinemprobe` is a modular, reproducible Python package and command-line interface (CLI) for diagnosing the behavior of unsupervised clustering algorithms applied to three-dimensional heliocentric Galactic velocity spaces $(U, V, W)$. Built for Gaia-like six-dimensional astrometric catalogs, the library couples machine-precision ICRS-to-Galactic phase-space transformations with systematic DBSCAN percolation sweeps [@Ester1996], multi-algorithm benchmarking across DBSCAN, HDBSCAN [@Campello2013; @McInnes2017], OPTICS [@Ankerst1999], and Gaussian mixture models [@Pedregosa2011], featureless null-model false-positive testing, Monte Carlo measurement-error stability analysis, and non-circular empirical colour--magnitude diagram (CMD) validation.

# Statement of Need

With the release of complete six-dimensional astrometry and radial velocities for large local stellar samples in *Gaia* Data Release 3 [@GaiaVallenari2023], unsupervised density-based clustering is widely used to recover nearby moving groups, stellar streams, and open-cluster candidates [@HuntReffert2023]. In practice, however, applying clustering algorithms directly to dense Galactic disc velocity distributions introduces three recurring methodological pitfalls:

1. **Percolation sensitivity in fixed-radius clustering:** Small changes in the DBSCAN neighborhood radius $\varepsilon$ can abruptly bridge isolated moving groups into a multi-thousand-star field core.
2. **Unquantified false-positive rates in adaptive clustering:** Hierarchical density estimators such as leaf-selected HDBSCAN can partition smooth Poisson fluctuations in dense velocity cores into dozens of seemingly populous or compact clusters unless tested against featureless background nulls.
3. **Circular photometric validation:** Constructing an empirical main-sequence ridge from the same sample that contains candidate moving-group members risks contaminating the reference baseline used to test youth or coevality.

`kinemprobe` provides a standardized, reusable diagnostic workflow that quantifies these behaviors reproducibly on any user-supplied stellar catalog before astrophysical claims are made.

# State of the Field

Several established open-source packages address adjacent components of this workflow, but none integrates end-to-end percolation diagnostics, featureless null-model benchmarking, and non-circular CMD validation in a single lightweight package:

- **Astropy** [@Astropy2022] supplies accurate astronomical coordinate transformations (`SkyCoord`) and unit handling, which `kinemprobe` leverages directly to derive and cross-verify its vectorized transformation matrix to machine precision ($\sim 10^{-13}\,\mathrm{km\,s^{-1}}$).
- **scikit-learn** [@Pedregosa2011] and **hdbscan** [@McInnes2017] implement core clustering algorithms (`DBSCAN`, `HDBSCAN`, `OPTICS`, `GaussianMixture`), partition metrics (`adjusted_rand_score`), and nearest-neighbor queries. `kinemprobe` wraps these estimators with astrophysics-native units, velocity-space compactness criteria ($\sigma_{3\mathrm{D}}$), percolation-onset detection, and explicit `numpy.random.Generator` GMM sampling that avoids repeated-seed artifacts when running many synthetic null trials.
- **BANYAN $\Sigma$** [@Gagne2018_XI] performs supervised multivariate Bayesian membership assignment against known young associations. Rather than replacing supervised membership tools, `kinemprobe` uses verbatim 2018 BANYAN $\Sigma$ centroids (or user-provided CSV/JSON reference catalogs) strictly for objective kinematic cross-matching during unsupervised algorithm benchmarking.

By composing `astropy` and `scikit-learn` into a focused diagnostic layer, `kinemprobe` avoids reimplementing low-level clustering engines while filling the validation gap between raw cluster labels and trustworthy astrophysical substructure.

# Software Design

`kinemprobe` follows a flat `src/` package layout (`pyproject.toml`, MIT license) with pure, deterministic APIs that accept explicit seeds or `numpy.random.Generator` instances and avoid hardcoded dataset paths:

- `kinemprobe.phase_space`: Vectorized 6D ICRS-to-heliocentric Galactic Cartesian transformations (`icrs_to_galactic_6d`), runtime verification against `astropy.coordinates.SkyCoord` (`add_phase_space_columns`), quality auditing, and Gaussian uncertainty propagation (`propagate_measurement_errors`).
- `kinemprobe.references`: Built-in 2018 BANYAN $\Sigma$ reference centroids, custom CSV/JSON catalog loading (`load_reference_catalog`), greedy one-to-one nearest-centroid matching (`match_clusters_to_references`), and Jaccard overlap scoring (`best_jaccard_overlap`).
- `kinemprobe.metrics`: Physical cluster summaries (`cluster_summary`), multi-scope Adjusted Rand Index agreement (`partition_agreement`), and sorted $k$-NN distance diagnostics (`k_distance_curves`).
- `kinemprobe.benchmark`: DBSCAN $(\varepsilon, \mathrm{MinPts})$ percolation grid sweeps (`sweep_dbscan`), automatic percolation-onset detection (`detect_percolation_onset`), unified multi-algorithm benchmarking including HDBSCAN `cluster_selection_epsilon`/probability pruning, OPTICS $\xi$ sweeps, and velocity-clipped GMMs (`benchmark_algorithms`), plus error-propagation stability, subsampling stability, and quality-cut sensitivity runners.
- `kinemprobe.nulls`: Single-Gaussian, multi-component GMM Schwarzschild disc (`fit_gmm_null` / `sample_gmm_null`), and coordinate-shuffled null generators driven by `run_null_benchmark`.
- `kinemprobe.cmd_validation`: Monotonic-safe PCHIP empirical main-sequence ridge fitting with explicit exclusion masks (`fit_empirical_ms_ridge`) and colour-matched field bootstrap residual tests (`evaluate_cmd_residuals`).
- `kinemprobe.plotting` and `kinemprobe.cli`: Colorblind-safe Okabe--Ito Matplotlib helpers (headless `Agg`-compatible) and the `kinemprobe` CLI (`audit`, `sweep`, `nulls`, `cmd`).

All public functions are covered by an automated `pytest` suite executed via GitHub Actions across Python 3.11--3.13.

# Research Impact Statement

`kinemprobe` generalizes the validation methodology developed for the *Journal of Astrophysics and Astronomy* benchmark study on moving-group recovery in the *Gaia* DR3 50 pc sample (accompanying archival data and scripts: Zenodo `10.5281/zenodo.25741428`). Verified directly on the 27,723-star *Gaia* DR3 50 pc sample, the package reproduces the full vectorized-vs-Astropy check ($\max|\Delta v| = 1.14 \times 10^{-13}\,\mathrm{km\,s^{-1}}$), exact DBSCAN percolation counts (16 compact clusters / 937 stars at $\varepsilon = 1.25\,\mathrm{km\,s^{-1}}$ transitioning to a 4,219-star percolated core at $\varepsilon = 2.00\,\mathrm{km\,s^{-1}}$), and automated onset detection ($\varepsilon = 1.75\,\mathrm{km\,s^{-1}}$). Beyond solar-neighborhood moving groups, researchers can apply the same API to deeper *Gaia* volumes, custom reference catalogs, or synthetic Galactic simulations.

# Acknowledgements

This package builds on `astropy` [@Astropy2022], `scikit-learn` [@Pedregosa2011], `numpy`, `scipy`, `pandas`, and `matplotlib`, and makes use of public reference parameters from BANYAN $\Sigma$ [@Gagne2018_XI] and data from the ESA *Gaia* mission [@GaiaVallenari2023].

# References

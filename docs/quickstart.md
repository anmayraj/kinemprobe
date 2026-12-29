# Quickstart Guide

This guide walks through auditing a Gaia DR3 6D catalog, mapping DBSCAN percolation, comparing clustering algorithms, running featureless null tests, and validating candidate moving groups on an empirical colour–magnitude diagram (CMD).

## 1. Load & Verify 6D Phase Space

Input CSV files require the columns `ra`, `dec`, `parallax`, `pmra`, `pmdec`, and `radial_velocity` (with optional `parallax_error`, `pmra_error`, `pmdec_error`, `radial_velocity_error`, `ruwe`, `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag`).

```python
import pandas as pd
from kinemprobe import add_phase_space_columns

df = pd.read_csv("gaia_dr3_50pc.csv")
df_ps, xyz, uvw, audit = add_phase_space_columns(df, verify_astropy=True)
print(audit["fast_transform_max_uvw_err_kms"])
```

## 2. Map DBSCAN Percolation

```python
from kinemprobe import detect_percolation_onset, sweep_dbscan

sweep_df = sweep_dbscan(uvw, xyz=xyz)
onset = detect_percolation_onset(sweep_df, minpts=10)
```

## 3. Featureless Null-Model False-Positive Tests

```python
from kinemprobe import run_null_benchmark

summary, trials_df = run_null_benchmark(
    uvw,
    null_models=("gaussian", "gmm3", "shuffled"),
    n_realizations=20,
    seed=20260401,
)
```

## 4. Non-Circular Empirical CMD Validation

Exclude candidate moving-group stars when fitting the main-sequence ridge to prevent self-contamination:

```python
from kinemprobe import evaluate_cmd_residuals, fit_empirical_ms_ridge

clustered_mask = labels >= 0
ridge = fit_empirical_ms_ridge(
    df_ps["bp_rp"].to_numpy(),
    df_ps["M_G"].to_numpy(),
    exclude_mask=clustered_mask,
)
cmd_results = evaluate_cmd_residuals(
    df_ps["bp_rp"].to_numpy(),
    df_ps["M_G"].to_numpy(),
    group_masks={"Hyades": labels == 0},
    ridge=ridge,
    field_exclude_mask=clustered_mask,
)
```

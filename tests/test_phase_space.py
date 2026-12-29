import numpy as np
import pandas as pd
import pytest

from kinemprobe.phase_space import (
    T_ICRS_TO_GAL,
    add_phase_space_columns,
    icrs_to_galactic_6d,
    icrs_to_galactic_astropy,
    propagate_measurement_errors,
)


def _sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n = 40
    return pd.DataFrame(
        {
            "ra": rng.uniform(0.0, 360.0, n),
            "dec": rng.uniform(-85.0, 85.0, n),
            "parallax": rng.uniform(20.5, 120.0, n),
            "parallax_error": rng.uniform(0.01, 0.2, n),
            "pmra": rng.normal(0.0, 60.0, n),
            "pmra_error": rng.uniform(0.02, 0.2, n),
            "pmdec": rng.normal(0.0, 60.0, n),
            "pmdec_error": rng.uniform(0.02, 0.2, n),
            "radial_velocity": rng.normal(0.0, 30.0, n),
            "radial_velocity_error": rng.uniform(0.1, 2.5, n),
            "phot_g_mean_mag": rng.uniform(6.0, 14.0, n),
            "phot_bp_mean_mag": rng.uniform(6.5, 15.0, n),
            "phot_rp_mean_mag": rng.uniform(5.5, 13.0, n),
            "ruwe": rng.uniform(0.9, 1.8, n),
        }
    )


def test_rotation_matrix_is_orthonormal():
    eye = T_ICRS_TO_GAL @ T_ICRS_TO_GAL.T
    assert np.allclose(eye, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(T_ICRS_TO_GAL), 1.0, atol=1e-12)


def test_fast_transform_matches_astropy_machine_precision():
    df = _sample_df()
    xyz_ap, uvw_ap = icrs_to_galactic_astropy(df)
    xyz_fast, uvw_fast = icrs_to_galactic_6d(
        df["ra"], df["dec"], df["parallax"], df["pmra"], df["pmdec"], df["radial_velocity"]
    )
    assert np.max(np.abs(xyz_fast - xyz_ap)) < 1e-10
    assert np.max(np.abs(uvw_fast - uvw_ap)) < 1e-10


def test_non_positive_parallax_raises():
    with pytest.raises(ValueError, match="strictly positive"):
        icrs_to_galactic_6d([10.0], [20.0], [0.0], [1.0], [1.0], [5.0])


def test_add_phase_space_columns_and_audit():
    df = _sample_df()
    out, xyz, uvw, audit = add_phase_space_columns(df, verify_astropy=True)
    assert xyz.shape == (len(df), 3)
    assert uvw.shape == (len(df), 3)
    assert {"distance_pc", "X_pc", "Y_pc", "Z_pc", "U_kms", "V_kms", "W_kms", "M_G", "bp_rp"}.issubset(
        out.columns
    )
    assert audit["n_total"] == len(df)
    assert audit["astropy_verified"] is True
    assert audit["fast_transform_max_uvw_err_kms"] < 1e-10


def test_propagate_measurement_errors_is_reproducible_and_distinct():
    df = _sample_df()
    _, uvw1 = propagate_measurement_errors(df, np.random.default_rng(7))
    _, uvw2 = propagate_measurement_errors(df, np.random.default_rng(7))
    _, uvw3 = propagate_measurement_errors(df, np.random.default_rng(8))
    assert np.array_equal(uvw1, uvw2)
    assert not np.array_equal(uvw1, uvw3)

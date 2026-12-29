"""6D ICRS-to-heliocentric Galactic Cartesian transformations and quality auditing.

Coordinate convention (right-handed heliocentric Galactic Cartesian):
  +X, +U: toward the Galactic Centre (l = 0 deg, b = 0 deg)
  +Y, +V: in the direction of Galactic rotation (l = 90 deg, b = 0 deg)
  +Z, +W: toward the North Galactic Pole (b = +90 deg)

No solar-motion correction is applied (heliocentric UVW, matching Gagne et al. 2018 / BANYAN Sigma).
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

REQUIRED_ASTROMETRY_COLS = (
    "ra",
    "dec",
    "parallax",
    "pmra",
    "pmdec",
    "radial_velocity",
)
ERROR_COLS = (
    "parallax_error",
    "pmra_error",
    "pmdec_error",
    "radial_velocity_error",
)


def _get_icrs_to_galactic_matrix() -> tuple[np.ndarray, float]:
    """Derive exact ICRS -> Galactic orthonormal rotation matrix from Astropy."""
    basis = SkyCoord(
        x=[1.0, 0.0, 0.0] * u.pc,
        y=[0.0, 1.0, 0.0] * u.pc,
        z=[0.0, 0.0, 1.0] * u.pc,
        representation_type="cartesian",
        frame="icrs",
    ).galactic
    basis.representation_type = "cartesian"
    matrix = np.vstack([
        basis.u.to_value(u.pc),
        basis.v.to_value(u.pc),
        basis.w.to_value(u.pc),
    ])
    k_kms_per_auyr = float((u.au / u.yr).to(u.km / u.s))
    return matrix, k_kms_per_auyr


T_ICRS_TO_GAL, K_PM_FACTOR = _get_icrs_to_galactic_matrix()


def icrs_to_galactic_6d(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    plx_mas: np.ndarray,
    pmra_masyr: np.ndarray,
    pmdec_masyr: np.ndarray,
    rv_kms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ICRS -> heliocentric Galactic Cartesian ``(X, Y, Z)`` [pc] and ``(U, V, W)`` [km/s].

    Agrees with ``astropy.coordinates.SkyCoord.galactic`` to machine precision (~1e-13 km/s).

    Parameters
    ----------
    ra_deg, dec_deg : array_like
        Right ascension and declination in degrees (ICRS).
    plx_mas : array_like
        Positive parallaxes in milliarcseconds.
    pmra_masyr, pmdec_masyr : array_like
        Proper motions ``pm_ra * cos(dec)`` and ``pm_dec`` in mas/yr.
    rv_kms : array_like
        Heliocentric radial velocities in km/s.

    Returns
    -------
    xyz : ndarray, shape (N, 3)
        Heliocentric Galactic Cartesian positions ``(X, Y, Z)`` in parsecs.
    uvw : ndarray, shape (N, 3)
        Heliocentric Galactic Cartesian velocities ``(U, V, W)`` in km/s.
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    plx = np.asarray(plx_mas, dtype=np.float64)
    pmra = np.asarray(pmra_masyr, dtype=np.float64)
    pmdec = np.asarray(pmdec_masyr, dtype=np.float64)
    rv = np.asarray(rv_kms, dtype=np.float64)

    if np.any(plx <= 0) or not np.all(np.isfinite(plx)):
        raise ValueError("All parallaxes must be finite and strictly positive (mas).")

    ca, sa = np.cos(ra), np.sin(ra)
    cd, sd = np.cos(dec), np.sin(dec)
    d_pc = 1000.0 / plx

    rx = d_pc * cd * ca
    ry = d_pc * cd * sa
    rz = d_pc * sd

    v_ra = K_PM_FACTOR * d_pc * pmra * 1e-3
    v_dec = K_PM_FACTOR * d_pc * pmdec * 1e-3

    vx = rv * cd * ca - v_ra * sa - v_dec * sd * ca
    vy = rv * cd * sa + v_ra * ca - v_dec * sd * sa
    vz = rv * sd + v_dec * cd

    xyz = (T_ICRS_TO_GAL @ np.vstack([rx, ry, rz])).T
    uvw = (T_ICRS_TO_GAL @ np.vstack([vx, vy, vz])).T
    return xyz, uvw


def icrs_to_galactic_astropy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact heliocentric ``(X, Y, Z)`` [pc] and ``(U, V, W)`` [km/s] via Astropy."""
    _validate_columns(df, REQUIRED_ASTROMETRY_COLS)
    plx = df["parallax"].to_numpy(dtype=np.float64)
    if np.any(plx <= 0) or not np.all(np.isfinite(plx)):
        raise ValueError("All parallaxes must be finite and strictly positive (mas).")

    dist_pc = 1000.0 / plx
    sc = SkyCoord(
        ra=df["ra"].to_numpy(dtype=np.float64) * u.deg,
        dec=df["dec"].to_numpy(dtype=np.float64) * u.deg,
        distance=dist_pc * u.pc,
        pm_ra_cosdec=df["pmra"].to_numpy(dtype=np.float64) * u.mas / u.yr,
        pm_dec=df["pmdec"].to_numpy(dtype=np.float64) * u.mas / u.yr,
        radial_velocity=df["radial_velocity"].to_numpy(dtype=np.float64) * u.km / u.s,
        frame="icrs",
    )
    gal = sc.galactic
    gal.representation_type = "cartesian"
    xyz = np.column_stack([
        gal.u.to_value(u.pc),
        gal.v.to_value(u.pc),
        gal.w.to_value(u.pc),
    ])
    uvw = np.column_stack([
        gal.U.to_value(u.km / u.s),
        gal.V.to_value(u.km / u.s),
        gal.W.to_value(u.km / u.s),
    ])
    return xyz, uvw


def add_phase_space_columns(
    df: pd.DataFrame,
    verify_astropy: bool = True,
    tol: float = 1e-8,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Attach 6D Galactic coordinates (and photometry when present) plus a quality audit dict.

    Returns a copy of ``df`` with ``distance_pc``, ``X_pc``, ``Y_pc``, ``Z_pc``,
    ``U_kms``, ``V_kms``, ``W_kms`` (and ``M_G``, ``bp_rp`` if Gaia photometry columns exist).
    """
    _validate_columns(df, REQUIRED_ASTROMETRY_COLS)
    out = df.copy()

    xyz_fast, uvw_fast = icrs_to_galactic_6d(
        out["ra"].to_numpy(dtype=np.float64),
        out["dec"].to_numpy(dtype=np.float64),
        out["parallax"].to_numpy(dtype=np.float64),
        out["pmra"].to_numpy(dtype=np.float64),
        out["pmdec"].to_numpy(dtype=np.float64),
        out["radial_velocity"].to_numpy(dtype=np.float64),
    )
    max_xyz_err = 0.0
    max_uvw_err = 0.0
    if verify_astropy:
        xyz_ap, uvw_ap = icrs_to_galactic_astropy(out)
        max_xyz_err = float(np.max(np.abs(xyz_fast - xyz_ap)))
        max_uvw_err = float(np.max(np.abs(uvw_fast - uvw_ap)))
        if max_xyz_err >= tol or max_uvw_err >= tol:
            raise AssertionError(
                f"Vectorized transform diverged from Astropy: "
                f"max_xyz_err={max_xyz_err:.3e} pc, max_uvw_err={max_uvw_err:.3e} km/s"
            )
        xyz, uvw = xyz_ap, uvw_ap
    else:
        xyz, uvw = xyz_fast, uvw_fast

    out["distance_pc"] = 1000.0 / out["parallax"].to_numpy(dtype=np.float64)
    out["X_pc"], out["Y_pc"], out["Z_pc"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out["U_kms"], out["V_kms"], out["W_kms"] = uvw[:, 0], uvw[:, 1], uvw[:, 2]

    if {"phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"}.issubset(out.columns):
        out["M_G"] = out["phot_g_mean_mag"] + 5.0 * np.log10(out["parallax"] / 1000.0) + 5.0
        out["bp_rp"] = out["phot_bp_mean_mag"] - out["phot_rp_mean_mag"]

    audit: dict = {
        "n_total": int(len(out)),
        "min_distance_pc": float(out["distance_pc"].min()),
        "max_distance_pc": float(out["distance_pc"].max()),
        "median_distance_pc": float(out["distance_pc"].median()),
        "uvw_mean_kms": [float(x) for x in np.mean(uvw, axis=0)],
        "uvw_std_kms": [float(x) for x in np.std(uvw, axis=0)],
        "uvw_median_kms": [float(x) for x in np.median(uvw, axis=0)],
        "n_max_uvw_gt_200": int(np.sum(np.max(np.abs(uvw), axis=1) > 200.0)),
        "astropy_verified": bool(verify_astropy),
        "fast_transform_max_xyz_err_pc": max_xyz_err,
        "fast_transform_max_uvw_err_kms": max_uvw_err,
    }
    if "parallax_error" in out.columns:
        rel_err = out["parallax_error"].to_numpy(dtype=np.float64) / out["parallax"].to_numpy(dtype=np.float64)
        audit["max_rel_parallax_err"] = float(np.nanmax(rel_err))
        audit["median_rel_parallax_err"] = float(np.nanmedian(rel_err))
    if "ruwe" in out.columns:
        ruwe = out["ruwe"].to_numpy(dtype=np.float64)
        audit["median_ruwe"] = float(np.nanmedian(ruwe))
        audit["n_ruwe_lt_1p4"] = int(np.sum(ruwe < 1.4))
        audit["n_ruwe_gt_1p4"] = int(np.sum(ruwe > 1.4))
    if "radial_velocity_error" in out.columns:
        rve = out["radial_velocity_error"].to_numpy(dtype=np.float64)
        audit["median_rv_err_kms"] = float(np.nanmedian(rve))
        audit["n_rv_err_lt_2p0"] = int(np.sum(rve < 2.0))
    if {"ruwe", "radial_velocity_error"}.issubset(out.columns):
        audit["n_clean_ruwe_rv"] = int(
            np.sum((out["ruwe"].to_numpy() < 1.4) & (out["radial_velocity_error"].to_numpy() < 2.0))
        )
    if {"M_G", "bp_rp"}.issubset(out.columns):
        audit["n_valid_cmd"] = int((out["M_G"].notna() & out["bp_rp"].notna()).sum())
    present_err = [c for c in ERROR_COLS if c in out.columns]
    if present_err:
        audit["n_missing_errors"] = int(out[present_err].isna().any(axis=1).sum())
    return out, xyz, uvw, audit


def propagate_measurement_errors(
    df: pd.DataFrame,
    rng: np.random.Generator,
    min_parallax_mas: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one independent Gaussian realization of ``(parallax, pmra, pmdec, radial_velocity)``.

    Returns perturbed ``(xyz, uvw)`` using :func:`icrs_to_galactic_6d`.
    """
    _validate_columns(df, REQUIRED_ASTROMETRY_COLS + ERROR_COLS)
    ra = df["ra"].to_numpy(dtype=np.float64)
    dec = df["dec"].to_numpy(dtype=np.float64)
    plx = df["parallax"].to_numpy(dtype=np.float64) + rng.normal(
        0.0, df["parallax_error"].to_numpy(dtype=np.float64)
    )
    plx = np.clip(plx, min_parallax_mas, None)
    pmra = df["pmra"].to_numpy(dtype=np.float64) + rng.normal(
        0.0, df["pmra_error"].to_numpy(dtype=np.float64)
    )
    pmdec = df["pmdec"].to_numpy(dtype=np.float64) + rng.normal(
        0.0, df["pmdec_error"].to_numpy(dtype=np.float64)
    )
    rv = df["radial_velocity"].to_numpy(dtype=np.float64) + rng.normal(
        0.0, df["radial_velocity_error"].to_numpy(dtype=np.float64)
    )
    return icrs_to_galactic_6d(ra, dec, plx, pmra, pmdec, rv)


def _validate_columns(df: pd.DataFrame, required: tuple[str, ...]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")

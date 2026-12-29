"""Empirical Gaia colour-magnitude diagram (CMD) main-sequence ridge validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class EmpiricalMSRidge:
    """Non-parametric PCHIP empirical main-sequence ridge ``M_G(BP - RP)``."""

    color_nodes: np.ndarray
    mg_nodes: np.ndarray
    interpolator: PchipInterpolator
    n_pool_stars: int

    @property
    def color_range(self) -> tuple[float, float]:
        return float(self.color_nodes[0]), float(self.color_nodes[-1])

    def evaluate(self, bp_rp: np.ndarray) -> np.ndarray:
        return self.interpolator(np.asarray(bp_rp, dtype=np.float64))

    def residuals(self, bp_rp: np.ndarray, m_g: np.ndarray) -> np.ndarray:
        return np.asarray(m_g, dtype=np.float64) - self.evaluate(bp_rp)


def default_main_sequence_mask(
    bp_rp: np.ndarray,
    m_g: np.ndarray,
    color_min: float = 0.35,
    color_max: float = 3.30,
) -> np.ndarray:
    """Select main-sequence stars by excluding white dwarfs and red giants."""
    c = np.asarray(bp_rp, dtype=np.float64)
    mg = np.asarray(m_g, dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(mg)
    is_wd = (mg > 10.5) & (c < 1.35)
    is_giant = (mg < 3.5) & (c > 1.0)
    return valid & (~is_wd) & (~is_giant) & (c >= color_min) & (c <= color_max)


def fit_empirical_ms_ridge(
    bp_rp: np.ndarray,
    m_g: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    selection_mask: np.ndarray | None = None,
    bin_step: float = 0.05,
    half_width: float = 0.10,
    min_bin_count: int = 30,
    color_min: float = 0.35,
    color_max: float = 3.30,
) -> EmpiricalMSRidge:
    """Fit a monotonic-safe PCHIP main-sequence ridge using sliding colour medians.

    Pass ``exclude_mask`` (e.g., all clustered stars) to avoid self-contamination when
    testing candidate moving groups against the empirical ridge.
    """
    c = np.asarray(bp_rp, dtype=np.float64)
    mg = np.asarray(m_g, dtype=np.float64)
    ms_mask = default_main_sequence_mask(c, mg, color_min=color_min, color_max=color_max)
    if selection_mask is not None:
        ms_mask &= np.asarray(selection_mask, dtype=bool)
    if exclude_mask is not None:
        ms_mask &= ~np.asarray(exclude_mask, dtype=bool)

    centers = np.arange(color_min + half_width, color_max - half_width + 1e-9, bin_step)
    rx, ry = [], []
    for cen in centers:
        bm = ms_mask & (c >= cen - half_width) & (c < cen + half_width)
        if int(bm.sum()) >= min_bin_count:
            rx.append(float(np.median(c[bm])))
            ry.append(float(np.median(mg[bm])))

    if len(rx) < 3:
        raise ValueError(
            f"Insufficient populated colour bins ({len(rx)}) to fit a PCHIP ridge "
            f"(min_bin_count={min_bin_count})."
        )

    ridge_x = np.asarray(rx, dtype=np.float64)
    ridge_y = np.asarray(ry, dtype=np.float64)
    order = np.argsort(ridge_x)
    ridge_x, ridge_y = ridge_x[order], ridge_y[order]
    keep = np.concatenate([[True], np.diff(ridge_x) > 1e-4])
    ridge_x, ridge_y = ridge_x[keep], ridge_y[keep]

    interp = PchipInterpolator(ridge_x, ridge_y, extrapolate=False)
    pool_mask = ms_mask & (c >= ridge_x[0]) & (c <= ridge_x[-1])
    return EmpiricalMSRidge(
        color_nodes=ridge_x,
        mg_nodes=ridge_y,
        interpolator=interp,
        n_pool_stars=int(pool_mask.sum()),
    )


def evaluate_cmd_residuals(
    bp_rp: np.ndarray,
    m_g: np.ndarray,
    group_masks: Mapping[str, np.ndarray],
    ridge: EmpiricalMSRidge,
    field_exclude_mask: np.ndarray | None = None,
    selection_mask: np.ndarray | None = None,
    color_bin_width: float = 0.25,
    n_draws: int = 1000,
    min_group_size: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float | int]]:
    """Compute CMD residual tests (median ``Delta M_G``, MAD, colour-matched field p-values).

    Negative ``Delta M_G`` means brighter than the empirical main-sequence ridge (e.g., pre-MS
    youth, super-solar metallicity, or unresolved binaries).
    """
    c = np.asarray(bp_rp, dtype=np.float64)
    mg = np.asarray(m_g, dtype=np.float64)
    lo_c, hi_c = ridge.color_range

    in_domain = default_main_sequence_mask(c, mg, color_min=lo_c, color_max=hi_c)
    if selection_mask is not None:
        in_domain &= np.asarray(selection_mask, dtype=bool)

    field_pool = in_domain.copy()
    if field_exclude_mask is not None:
        field_pool &= ~np.asarray(field_exclude_mask, dtype=bool)

    residuals = ridge.residuals(c, mg)
    edges = np.arange(lo_c, hi_c + color_bin_width, color_bin_width)
    field_idx_by_bin = {
        bi: np.where(field_pool & (c >= edges[bi]) & (c < edges[bi + 1]))[0]
        for bi in range(len(edges) - 1)
    }

    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, float | int]] = {}
    for gname, gmask in group_masks.items():
        gm = np.asarray(gmask, dtype=bool) & in_domain
        n_g = int(gm.sum())
        if n_g < min_group_size:
            continue
        g_c = c[gm]
        g_res = residuals[gm]
        g_med = float(np.median(g_res))
        g_mad = float(np.median(np.abs(g_res - g_med)))
        g_iqr = float(np.percentile(g_res, 75) - np.percentile(g_res, 25))

        bin_ids = np.clip(np.digitize(g_c, edges) - 1, 0, len(edges) - 2)
        bin_counts = {int(bi): int(np.sum(bin_ids == bi)) for bi in np.unique(bin_ids)}

        # Ensure every occupied colour bin has at least one field star to sample
        if any(len(field_idx_by_bin[bi]) == 0 for bi in bin_counts):
            p_bright = float("nan")
            p_tight = float("nan")
            field_med_mean = float("nan")
            field_mad_mean = float("nan")
        else:
            draw_meds = np.empty(n_draws, dtype=np.float64)
            draw_mads = np.empty(n_draws, dtype=np.float64)
            for i in range(n_draws):
                picks = [
                    rng.choice(
                        field_idx_by_bin[bi],
                        size=cnt,
                        replace=(len(field_idx_by_bin[bi]) < cnt),
                    )
                    for bi, cnt in bin_counts.items()
                ]
                rs = residuals[np.concatenate(picks)]
                med_s = np.median(rs)
                draw_meds[i] = med_s
                draw_mads[i] = np.median(np.abs(rs - med_s))
            p_bright = float(np.mean(draw_meds <= g_med))
            p_tight = float(np.mean(draw_mads <= g_mad))
            field_med_mean = float(np.mean(draw_meds))
            field_mad_mean = float(np.mean(draw_mads))

        results[str(gname)] = {
            "n_cmd_ms": n_g,
            "n_field_pool": int(field_pool.sum()),
            "median_delta_mg": g_med,
            "mad_delta_mg": g_mad,
            "iqr_delta_mg": g_iqr,
            "frac_above_ms": float(np.mean(g_res < 0.0)),
            "frac_bright_0p3_mag": float(np.mean(g_res < -0.3)),
            "field_median_delta_mg": field_med_mean,
            "field_mad_delta_mg": field_mad_mean,
            "p_brighter": p_bright,
            "p_tighter_mad": p_tight,
        }
    return results

import numpy as np

from kinemprobe.cmd_validation import evaluate_cmd_residuals, fit_empirical_ms_ridge


def test_cmd_ridge_and_bright_group_detection():
    rng = np.random.default_rng(77)
    n_field = 1800
    c_field = rng.uniform(0.4, 3.2, n_field)
    mg_field = 1.5 + 3.2 * c_field + rng.normal(0.0, 0.25, n_field)

    n_young = 60
    c_young = rng.uniform(0.8, 2.2, n_young)
    mg_young = 1.5 + 3.2 * c_young - 0.9 + rng.normal(0.0, 0.12, n_young)

    c = np.concatenate([c_field, c_young])
    mg = np.concatenate([mg_field, mg_young])
    young_mask = np.zeros(len(c), dtype=bool)
    young_mask[n_field:] = True

    ridge = fit_empirical_ms_ridge(c, mg, exclude_mask=young_mask, min_bin_count=20)
    assert ridge.n_pool_stars > 1000
    res = evaluate_cmd_residuals(
        c, mg, {"YoungGroup": young_mask}, ridge, field_exclude_mask=young_mask, n_draws=200, seed=5
    )
    yg = res["YoungGroup"]
    assert yg["median_delta_mg"] < -0.7
    assert yg["p_brighter"] < 0.01

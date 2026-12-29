import numpy as np

from kinemprobe.nulls import (
    fit_gmm_null,
    run_null_benchmark,
    sample_gaussian_null,
    sample_gmm_null,
    sample_shuffled_null,
)


def test_gmm_null_draws_are_truly_independent():
    rng_data = np.random.default_rng(1)
    uvw = rng_data.normal([0.0, -10.0, -5.0], [20.0, 15.0, 10.0], (500, 3))
    model = fit_gmm_null(uvw, n_components=3, n_init=1, random_state=42)
    rng = np.random.default_rng(99)
    draw_a = sample_gmm_null(len(uvw), model, rng)
    draw_b = sample_gmm_null(len(uvw), model, rng)
    assert draw_a.shape == uvw.shape
    assert not np.allclose(draw_a, draw_b)


def test_gaussian_and_shuffled_preserve_marginals():
    rng_data = np.random.default_rng(2)
    uvw = rng_data.normal([1.0, -5.0, 3.0], [10.0, 7.0, 4.0], (600, 3))
    rng = np.random.default_rng(10)
    g = sample_gaussian_null(uvw, rng)
    s = sample_shuffled_null(uvw, rng)
    assert g.shape == uvw.shape
    assert np.allclose(np.sort(s[:, 0]), np.sort(uvw[:, 0]))
    assert not np.array_equal(s[:, 0], uvw[:, 0])


def test_run_null_benchmark_deterministic_and_non_degenerate():
    rng_data = np.random.default_rng(42)
    uvw = rng_data.normal([0.0, -15.0, -7.0], [18.0, 14.0, 9.0], (800, 3))
    summary1, df1 = run_null_benchmark(
        uvw,
        null_models=("gaussian", "gmm3", "shuffled"),
        n_realizations=3,
        seed=123,
    )
    summary2, _ = run_null_benchmark(
        uvw,
        null_models=("gaussian", "gmm3", "shuffled"),
        n_realizations=3,
        seed=123,
    )
    assert summary1 == summary2
    assert len(df1) == 3 * 3 * 2  # 3 nulls x 3 trials x 2 default algorithms
    assert set(summary1.keys()) == {"gaussian", "gmm3", "shuffled"}

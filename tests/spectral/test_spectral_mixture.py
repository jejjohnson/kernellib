"""`SpectralMixture`: the kernel, its spectrum, its features and its start values."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import kernellib as kl


MIXTURE_1D = kl.SpectralMixture(
    jnp.array([1.0, 0.4]), jnp.array([[0.3], [1.1]]), jnp.array([[0.05], [0.2]])
)
MIXTURE_2D = kl.SpectralMixture(
    jnp.array([1.0, 0.4]),
    jnp.array([[0.3, 0.2], [0.5, -0.4]]),
    jnp.array([[0.05, 0.1], [0.2, 0.1]]),
)


def test_one_dimension_is_the_sum_of_rbf_times_cosine():
    X = jnp.linspace(0.0, 9.0, 30)[:, None]
    expected = kl.RBF(1 / (2 * jnp.pi * 0.05)) * kl.Cosine(1.0, 1 / 0.3) + kl.RBF(
        1 / (2 * jnp.pi * 0.2)
    ) * kl.Cosine(0.4, 1 / 1.1)
    assert jnp.allclose(MIXTURE_1D(X, X), expected(X, X), atol=1e-13)


@pytest.mark.parametrize("kernel", [MIXTURE_1D, MIXTURE_2D], ids=["1d", "2d"])
def test_the_density_inverts_to_the_kernel(kernel):
    # k(τ) = (2π)^-D ∫ S(ω) cos(ωᵀτ) dω, by a sum over a grid to 20 σ of the bumps
    d = kernel.frequencies.shape[1]
    axis = 2 * jnp.pi * jnp.linspace(-3.0, 3.0, 2001 if d == 1 else 401)
    omega = jnp.stack(jnp.meshgrid(*[axis] * d, indexing="ij"), -1).reshape(-1, d)
    cell = ((axis[1] - axis[0]) / (2 * jnp.pi)) ** d
    lags = jr.normal(jr.key(0), (5, d))
    waves = jnp.cos(omega @ lags.T)
    got = cell * kernel.spectral_density(omega) @ waves
    assert jnp.allclose(got, kernel(lags, jnp.zeros((1, d)))[:, 0], atol=1e-10)
    assert jnp.allclose(kernel.spectral_variance, 1.4)


def test_random_features_converge_to_the_gram():
    X = jr.normal(jr.key(0), (20, 2))
    features = kl.RandomFourierFeatures(20_000, key=jr.key(1)).fit(MIXTURE_2D, X)(X)
    # a mean of 10^4 cosines per bump: five standard errors of 1.4 √(1/2e4)
    assert jnp.abs(features @ features.T - MIXTURE_2D(X, X)).max() < 0.05
    draws = MIXTURE_2D.sample_frequencies(jr.key(2), 20_000, 2)
    lag = jnp.array([0.4, -0.7])
    expected = MIXTURE_2D.pairwise(lag, jnp.zeros(2)) / 1.4
    assert abs(jnp.cos(draws @ lag).mean() - expected) < 0.025


def test_fitted_features_follow_the_hyperparameters():
    X = jnp.array([[0.0], [0.9]])
    kernel = kl.SpectralMixture([1.0], [[0.3]], [[0.05]])
    fitted = kl.RandomFourierFeatures(20_000, key=jr.key(0)).fit(kernel, X)

    def entry(theta, features):
        moved = kl.SpectralMixture(theta[:1], theta[1:2, None], theta[2:, None])
        if not features:
            return moved(X, X)[0, 1]
        phi = eqx.tree_at(lambda m: m.kernel, fitted, moved)(X)
        return phi[0] @ phi[1]

    theta = jnp.array([1.0, 0.3, 0.05])
    slopes = jax.grad(entry)(theta, True)
    # the means of 2·10^4 terms of size 2π·0.9
    assert jnp.allclose(slopes, jax.grad(entry)(theta, False), atol=0.15)


def test_maps_that_lose_the_direction_refuse_it():
    X = jnp.ones((4, 2))
    for features in (
        kl.OrthogonalRandomFeatures(8, key=jr.key(0)),
        kl.FastFoodFeatures(8, key=jr.key(0)),
        kl.LaplaceEigenfunctionFeatures(4),
    ):
        with pytest.raises(NotImplementedError, match="RandomFourierFeatures"):
            features.fit(MIXTURE_2D, X)
    # one dimension has no direction
    line = jnp.linspace(-1.0, 1.0, 9)[:, None]
    basis = kl.LaplaceEigenfunctionFeatures(200, L=8.0).fit(MIXTURE_1D, line)(line)
    assert jnp.allclose(basis @ basis.T, MIXTURE_1D(line, line), atol=1e-3)


def test_float32_keeps_the_phase_of_dates():
    # hours since 1950: a phase of 1e5 radians, of which float32 keeps 1e-2
    hours = jnp.asarray(6.0e5 + jnp.arange(5.0)[:, None], jnp.float32)
    tide = kl.SpectralMixture(
        *(jnp.asarray(v, jnp.float32) for v in ([1.0], [[1 / 12.42]], [[1e-4]]))
    )
    expected = jnp.cos(2 * jnp.pi * jnp.arange(5.0) / 12.42)
    assert jnp.allclose(tide(hours, hours)[0], expected, atol=1e-5)


def test_start_finds_two_tides_in_a_record_with_gaps():
    hours = np.arange(0.0, 60 * 24.0)
    keep = np.random.default_rng(0).random(hours.size) > 0.3
    hours = hours[keep]
    level = np.sin(2 * np.pi * hours / 12.42) + 0.4 * np.cos(2 * np.pi * hours / 23.93)
    level += 0.3 * np.random.default_rng(1).normal(size=hours.size)
    start = kl.spectral_mixture_start(hours[:, None], level, 2)
    one_bin = 1.0 / (60 * 24)
    assert abs(start.frequencies[0, 0] - 1 / 12.42) < one_bin
    assert abs(start.frequencies[1, 0] - 1 / 23.93) < one_bin
    assert jnp.allclose(start.variances.sum(), jnp.var(level))
    assert start.variances[0] > 4 * start.variances[1]


def test_start_finds_the_direction_of_a_swell():
    # wavelength 120 m towards 30 degrees, in a scattered sample of a 1 km image
    X = 1000.0 * jr.uniform(jr.key(0), (600, 2))
    kappa = jnp.array([jnp.cos(jnp.pi / 6), jnp.sin(jnp.pi / 6)]) / 120.0
    y = jnp.cos(2 * jnp.pi * X @ kappa + 0.3) + 0.5 * jr.normal(jr.key(1), (600,))
    start = kl.spectral_mixture_start(X, y, 1, max_frequency=0.02)
    assert jnp.abs(start.frequencies[0] - kappa).max() < 1e-3  # one bin


def test_start_does_not_find_the_mirror_image_of_a_wave():
    axis = jnp.arange(20.0)
    X = jnp.stack(jnp.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    waves = 2 * jnp.pi * X @ jnp.array([[0.0, 0.2], [0.31, 0.1]])
    y = jnp.cos(waves[:, 0]) + 0.15 * jnp.cos(waves[:, 1])
    start = kl.spectral_mixture_start(X, y, 2, max_frequency=0.5)
    assert jnp.allclose(jnp.abs(start.frequencies[0]), jnp.array([0, 0.31]), atol=0.03)
    assert jnp.allclose(start.frequencies[1], jnp.array([0.2, 0.1]), atol=0.03)


def test_start_takes_whole_hours():
    hours = jnp.arange(0, 720, 2)
    start = kl.spectral_mixture_start(
        hours[:, None], jnp.sin(2 * jnp.pi * hours / 12.42), 1
    )
    assert abs(start.frequencies[0, 0] - 1 / 12.42) < 1 / 720
    assert start.bandwidths[0, 0] > 0


def test_start_errors():
    with pytest.raises(ValueError, match="readings y"):
        kl.spectral_mixture_start(jnp.arange(9.0)[:, None], jnp.full(9, 0.1), 1)
    X = jnp.linspace(0.0, 1.0, 9)[:, None]
    with pytest.raises(ValueError, match="separate peaks"):
        kl.spectral_mixture_start(X, X[:, 0], 9)
    with pytest.raises(ValueError, match="lower max_frequency"):
        kl.spectral_mixture_start(X, X[:, 0], 1, max_frequency=1e6)
    with pytest.raises(ValueError, match="more than one value"):
        kl.spectral_mixture_start(jnp.ones((4, 1)), jnp.ones(4), 1)
    with pytest.raises(ValueError, match=r"variances \(Q,\)"):
        kl.SpectralMixture(jnp.ones(2), jnp.ones((3, 1)), jnp.ones((3, 1)))


def test_start_does_not_take_the_flank_of_a_wide_peak_for_a_rhythm():
    # eddies, inertial circles that forget after 50 hours, and a tide
    hours = 2.0 * jnp.arange(240.0)[:, None]
    memory = jnp.array([60.0, 50.0, 1000.0])
    truth = kl.SpectralMixture(
        jnp.array([25.0, 36.0, 25.0]),
        jnp.array([[1e-4], [1 / 16.97], [1 / 12.42]]),
        1 / (2 * jnp.pi * memory[:, None]),
    )
    K = np.asarray(truth(hours, hours), dtype=np.float64) + 4.0 * np.eye(240)
    root = np.linalg.cholesky(K)
    found = 0
    for seed in range(20):
        y = jnp.asarray(root @ np.random.default_rng(seed).normal(size=240))
        periods = 1 / kl.spectral_mixture_start(hours, y, 3).frequencies[:, 0]
        slow, tide = periods > 100.0, jnp.abs(periods - 12.42) < 0.4
        found += bool(slow.any() & tide.any() & (~slow & ~tide).any())
    # recorded: all three rhythms in 15 of 20 records, and in 12 if two peaks may be
    # two cycles per record apart instead of three
    assert found >= 14, found

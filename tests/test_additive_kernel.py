"""`Orthogonal`, `Additive` and the Sobol shares of its terms."""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import kernellib as kl


POINTS = jnp.array([-1.0, -0.2, 0.1, 0.9, 2.0])
X5 = jnp.arange(5.0)[:, None]
WEIGHTS = jnp.array([0.1, 0.3, 0.2, 0.3, 0.1])


def _hermite(density, order=60):
    import numpy as np

    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    return density.mean + density.scale * nodes, weights / math.sqrt(2 * math.pi)


GAUSSIAN = kl.Orthogonal(kl.RBF(0.9, 1.3), kl.GaussianDensity(0.4, 1.2))
EMPIRICAL = kl.Orthogonal(kl.Matern(0.7, nu=1.5), kl.EmpiricalDensity(POINTS, WEIGHTS))


@pytest.mark.parametrize("kernel", [GAUSSIAN, EMPIRICAL], ids=["gaussian", "points"])
def test_constrained_kernel_has_mean_zero_and_the_right_second_moment(kernel):
    if kernel is GAUSSIAN:
        nodes, weights = _hermite(kernel.density)
    else:
        nodes, weights = POINTS, WEIGHTS
    X = jnp.linspace(-2.0, 3.0, 7)[:, None]
    C = kernel(nodes[:, None], X)
    assert jnp.abs(weights @ C).max() < 1e-12
    moment = kernel.density._second_moment(kernel.kernel, X)
    assert jnp.allclose(moment, (C * weights[:, None]).T @ C, atol=1e-12)
    assert jnp.allclose(kernel.diag(X), jnp.diag(kernel(X, X)), atol=1e-14)


def test_gaussian_means_are_those_of_the_rbf():
    rbf, X = kl.RBF(jnp.array([0.9]), 1.3), jnp.linspace(-2.0, 3.0, 7)[:, None]
    means, both = kl.GaussianDensity(0.4, 1.2)._means(rbf, X)
    measure = jnp.array([0.4]), jnp.array([[1.44]])
    assert jnp.allclose(means, rbf.gaussian_kernel_mean(*measure, X), atol=1e-14)
    assert jnp.allclose(both, rbf.gaussian_initial_error(*measure), atol=1e-14)
    assert GAUSSIAN.pairwise(X[0], X[1]).shape == ()


def test_the_two_forms_of_the_second_moment_meet():
    X = jnp.linspace(-2.0, 3.0, 7)[:, None]
    density = kl.GaussianDensity(0.4, 1.2)
    rbf = kl.RBF(1.3)  # just on the side of the quadrature rule
    closed = density._closed_second_moment(rbf, X)
    assert jnp.allclose(density._second_moment(rbf, X), closed, atol=1e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_kernel_with_mean_zero_already_stays(dtype):
    points = jnp.linspace(-1.0, 1.0, 9, dtype=dtype)

    def gram(scale):
        kernel = kl.Orthogonal(kl.Linear(scale), kl.EmpiricalDensity(points))
        return kernel(points[:, None], points[:, None])

    one = jnp.ones((), dtype)
    assert jnp.allclose(gram(one), jnp.outer(points, points), atol=1e-6)
    slope = jax.grad(lambda s: gram(s)[0, 0])(one)
    assert jnp.allclose(slope, 1.0, atol=1e-6)


def test_whole_number_points():
    whole = kl.Orthogonal(kl.RBF(), kl.EmpiricalDensity(jnp.arange(5)))
    real = kl.Orthogonal(kl.RBF(), kl.EmpiricalDensity(jnp.arange(5.0)))
    assert jnp.allclose(whole(X5, X5), real(X5, X5))


def test_float32_shares_of_long_lengthscales():
    X = jr.normal(jr.key(0), (200, 3))
    y = jnp.sin(X[:, 0]) + 0.5 * X[:, 1]
    term = kl.Orthogonal(kl.RBF(5.0), kl.GaussianDensity(0.0, 1.0))
    kernel = kl.Additive((term,) * 3, jnp.ones(2))
    alpha = jnp.linalg.solve(kernel(X, X) + 1e-4 * jnp.eye(200), y)
    single = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), (kernel, X, alpha))
    for u, share in kl.sobol_shares(kernel, X, alpha).items():
        assert abs(kl.sobol_shares(*single)[u] - share) < 0.01


def _additive(dims, order, dtype=jnp.float64):
    kernels = [
        kl.Orthogonal(
            kl.RBF(jnp.asarray(0.5 + 0.1 * d, dtype)),
            kl.GaussianDensity(jnp.asarray(0.1 * d, dtype), jnp.asarray(1.0, dtype)),
        )
        for d in range(dims)
    ]
    return kl.Additive(kernels, jnp.linspace(1.0, 0.4, order + 1, dtype=dtype))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("order", range(6))
def test_recursion_equals_the_sum_over_the_subsets(order, dtype):
    kernel = _additive(5, order, dtype)
    X = jr.normal(jr.key(0), (8, 5), dtype)
    expected = sum(
        kernel.component(u)(X, X)
        for r in range(order + 1)
        for u in itertools.combinations(range(5), r)
    )
    got = kernel(X, X)
    assert got.dtype == dtype
    # some hundreds of products of numbers of order one
    assert jnp.allclose(got, expected, rtol=0, atol=200 * jnp.finfo(dtype).eps)
    pairs = jax.vmap(lambda x: jax.vmap(lambda y: kernel.pairwise(x, y))(X))(X)
    assert jnp.allclose(pairs, got, rtol=0, atol=200 * jnp.finfo(dtype).eps)


def test_shares_match_the_variance_of_the_terms_and_sum_to_one():
    kernel = _additive(3, 3)
    X = jr.normal(jr.key(1), (12, 3))
    alpha = jr.normal(jr.key(2), (12,))
    subsets = [u for r in (1, 2, 3) for u in itertools.combinations(range(3), r)]
    shares = kl.sobol_shares(kernel, X, alpha, subsets)
    assert jnp.allclose(sum(shares.values()), 1.0)
    draws = jnp.array([0.0, 0.1, 0.2]) + jr.normal(jr.key(3), (100_000, 3))
    variances = {u: jnp.var(kernel.component(u)(draws, X) @ alpha) for u in subsets}
    total = jnp.var((kernel(draws, X)) @ alpha)
    # five standard errors of a variance from 1e5 draws, about 5 √(kurtosis / 1e5)
    for u in subsets:
        assert abs(shares[u] - variances[u] / total) < 0.04, u


@pytest.mark.slow
def test_first_order_shares_of_the_ishigami_function():
    # Ishigami & Homma (1990): S_1 = 0.314, S_2 = 0.442, S_3 = 0, S_13 = 0.244
    X = jr.uniform(jr.key(0), (400, 3), minval=-jnp.pi, maxval=jnp.pi)
    y = (
        jnp.sin(X[:, 0])
        + 7.0 * jnp.sin(X[:, 1]) ** 2
        + 0.1 * X[:, 2] ** 4 * jnp.sin(X[:, 0])
    )
    even = kl.EmpiricalDensity(jnp.linspace(-jnp.pi, jnp.pi, 65))
    term = kl.Orthogonal(kl.RBF(1.0), even)
    kernel = kl.Additive((term,) * 3, jnp.array([10.0, 10.0, 10.0]))
    alpha = jnp.linalg.solve(kernel(X, X) + 1e-4 * jnp.eye(400), y - y.mean())
    shares = kl.sobol_shares(kernel, X, alpha)
    for u, known in {(0,): 0.314, (1,): 0.442, (2,): 0.0, (0, 2): 0.244}.items():
        assert abs(shares[u] - known) < 0.03, (u, shares[u])


def test_errors_name_the_problem():
    with pytest.raises(TypeError, match="EmpiricalDensity"):
        kl.Orthogonal(kl.Matern(), kl.GaussianDensity())
    with pytest.raises(ValueError, match="one input"):
        GAUSSIAN(jnp.zeros((2, 2)), jnp.zeros((2, 2)))
    kernel = _additive(3, 2)
    with pytest.raises(ValueError, match="3 kernels"):
        kernel(jnp.zeros((2, 2)), jnp.zeros((2, 2)))
    with pytest.raises(ValueError, match="up to order 2"):
        kernel.component((0, 1, 2))
    with pytest.raises(ValueError, match="different columns"):
        kernel.component((1, 1))
    with pytest.raises(ValueError, match="order_variances"):
        kl.Additive(kernel.kernels, jnp.ones(5))
    with pytest.raises(TypeError, match="Orthogonal"):
        kl.sobol_shares(
            kl.Additive((kl.RBF(),), jnp.ones(2)), jnp.zeros((2, 1)), jnp.zeros(2)
        )


def test_a_part_of_variance_zero_is_zero():
    X = jnp.linspace(-1.0, 1.0, 5)[:, None]
    kernel = kl.Orthogonal(kl.RBF(1.0, variance=0.0), kl.GaussianDensity())
    assert jnp.array_equal(kernel(X, X), jnp.zeros((5, 5)))
    assert jnp.array_equal(kernel.diag(X), jnp.zeros(5))
    assert kernel.pairwise(X[0], X[1]) == 0.0

    def total(variance):
        part = kl.Orthogonal(kl.RBF(1.0, variance=variance), kl.GaussianDensity())
        return part(X, X).sum()

    assert jnp.isfinite(jax.grad(total)(0.0))

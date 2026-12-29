"""Derivative kernels (#58)."""

from __future__ import annotations

import gaussx_linalg
import jax
import jax.numpy as jnp
import pytest

import kernellib as kl


ELL, VAR = 0.7, 1.3
X = jax.random.normal(jax.random.key(0), (6, 2))


def _rbf_blocks(x, y):
    # Closed-form RBF derivatives, tau = x - y.
    tau = x - y
    k = VAR * jnp.exp(-0.5 * jnp.sum(tau**2) / ELL**2)
    dx = -tau / ELL**2 * k
    dxdy = (jnp.eye(2) / ELL**2 - jnp.outer(tau, tau) / ELL**4) * k
    return k, dx, -dx, dxdy


@pytest.mark.slow
def test_derivative_matches_closed_form_rbf():
    k = kl.RBF(lengthscale=ELL, variance=VAR)
    x, y = X[0], X[3]
    _, dx, dy, dxdy = _rbf_blocks(x, y)
    for i in range(2):
        assert jnp.allclose(kl.Derivative(k, dx=i).pairwise(x, y), dx[i])
        assert jnp.allclose(kl.Derivative(k, dy=i).pairwise(x, y), dy[i])
        for j in range(2):
            got = kl.Derivative(k, dx=i, dy=j).pairwise(x, y)
            assert jnp.allclose(got, dxdy[i, j])


@pytest.mark.slow
@pytest.mark.parametrize(
    "kernel",
    [kl.Matern(nu=2.5, lengthscale=0.6), kl.RationalQuadratic(alpha=1.5)],
    ids=["matern25", "rq"],
)
def test_derivative_matches_finite_differences(kernel):
    x, y, eps = X[1], X[4], 1e-5
    e = jnp.eye(2)
    fd = (
        kernel.pairwise(x + eps * e[0], y + eps * e[1])
        - kernel.pairwise(x + eps * e[0], y - eps * e[1])
        - kernel.pairwise(x - eps * e[0], y + eps * e[1])
        + kernel.pairwise(x - eps * e[0], y - eps * e[1])
    ) / (4 * eps**2)
    got = kl.Derivative(kernel, dx=0, dy=1).pairwise(x, y)
    assert jnp.allclose(got, fd, rtol=1e-5)


@pytest.mark.slow
def test_indexed_gram_is_the_block_covariance_and_psd():
    k = kl.RBF(lengthscale=ELL, variance=VAR)
    Xa = kl.derivative_inputs(X)
    K = kl.DerivativeIndexed(k)(Xa, Xa)
    assert K.shape == (18, 18)
    n = X.shape[0]
    # Value block, gradient-value block and a gradient-gradient block.
    assert jnp.allclose(K[:n, :n], k(X, X))
    assert jnp.allclose(K[n : 2 * n, :n], kl.Derivative(k, dx=0)(X, X))
    assert jnp.allclose(K[n : 2 * n, 2 * n :], kl.Derivative(k, dx=0, dy=1)(X, X))
    assert jnp.allclose(K, K.T)
    assert jnp.linalg.eigvalsh(K)[0] > -1e-10


@pytest.mark.slow
def test_diagonal_is_finite_at_coincident_points():
    Xa = kl.derivative_inputs(X)
    for k in (kl.RBF(), kl.Matern(nu=1.5), kl.Matern(nu=2.5), kl.Periodic()):
        d = kl.DerivativeIndexed(k).diag(Xa)
        assert jnp.all(jnp.isfinite(d)) and jnp.all(d > 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("d", [1, 2])
def test_gp_conditioned_on_gradients_recovers_the_function(d):
    # f(x) = sum_d sin(2 x_d): observe the value at 3 points and the gradient
    # at 24 d points, predict values elsewhere. The 3 values alone are far
    # off (max error ~1.7 in 2-D); the gradients pin f down.
    f = lambda x: jnp.sum(jnp.sin(2.0 * x))
    X_obs = jax.random.uniform(jax.random.key(d), (24 * d, d), minval=-1.5, maxval=1.5)
    X_test = jax.random.uniform(jax.random.key(12), (20, d), minval=-1.0, maxval=1.0)
    k = kl.DerivativeIndexed(kl.RBF(lengthscale=0.6, variance=1.0))

    def max_error(Xa, y):
        alpha = gaussx_linalg.solve(kl.to_operator(k, Xa, noise=1e-8), y)
        pred = k(kl.derivative_inputs(X_test, dims=()), Xa) @ alpha
        return jnp.max(jnp.abs(pred - jax.vmap(f)(X_test)))

    values = kl.derivative_inputs(X_obs[:3], dims=())
    Xa = jnp.concatenate([values, kl.derivative_inputs(X_obs, values=False)])
    grads = jax.vmap(jax.grad(f))(X_obs)
    y = jnp.concatenate([jax.vmap(f)(X_obs[:3]), grads.T.ravel()])
    with_gradients = max_error(Xa, y)
    assert with_gradients < 5e-3
    if d == 2:
        assert max_error(values, jax.vmap(f)(X_obs[:3])) > 100 * with_gradients


@pytest.mark.parametrize(
    "kernel",
    [
        kl.Matern(nu=0.5),
        kl.RBF() + kl.White(0.1),
        2.0 * kl.Matern(nu=0.5),
        kl.Distance(exponent=1.5),
        kl.RBF() + kl.Distance(),
    ],
    ids=["matern05", "white", "scaled-matern05", "distance15", "sum-distance"],
)
def test_rough_kernels_are_rejected(kernel):
    with pytest.raises(ValueError, match="mean-square differentiable"):
        kl.Derivative(kernel, dx=0)
    with pytest.raises(ValueError, match="mean-square differentiable"):
        kl.DerivativeIndexed(kernel)


def test_distance_with_exponent_two_is_differentiable():
    # Distance(exponent=2) is the linear kernel: its GP is differentiable.
    k = kl.Derivative(kl.Distance(exponent=2.0), dx=0, dy=0)
    assert float(k.pairwise(jnp.zeros(1), jnp.zeros(1))) == 1.0


def test_config_errors():
    with pytest.raises(ValueError, match="dx, dy"):
        kl.Derivative(kl.RBF())
    with pytest.raises(ValueError, match="out of range"):
        kl.Derivative(kl.RBF(), dx=5).pairwise(X[0], X[1])
    with pytest.raises(ValueError, match="dims"):
        kl.derivative_inputs(X, dims=[2])
    with pytest.raises(TypeError, match="Gram-only"):

        class _GramOnly(kl.AbstractKernel):
            def __call__(self, A, B):
                return A @ B.T

        kl.Derivative(_GramOnly(), dx=0)


@pytest.mark.slow
def test_hyperparameter_gradients_are_finite():
    Xa = kl.derivative_inputs(X)
    y = jnp.linspace(-1.0, 1.0, Xa.shape[0])

    def nll(ell):
        op = kl.to_operator(
            kl.DerivativeIndexed(kl.RBF(lengthscale=ell)), Xa, noise=1e-3
        )
        return gaussx_linalg.logdet(op) + y @ gaussx_linalg.solve(op, y)

    g = jax.jit(jax.grad(nll))(jnp.array(0.8))
    assert jnp.isfinite(g) and g != 0.0


@pytest.mark.parametrize("values", [True, False])
@pytest.mark.parametrize(
    "kernel",
    [
        kl.RBF(0.7),
        kl.Matern(0.7, nu=1.5),
        kl.Matern(0.7, nu=2.5),
        kl.RBF(0.7) + kl.Linear(0.3),
        kl.RBF(0.7) * kl.Linear(0.3, 1.0),
    ],
    ids=["rbf", "matern32", "matern52", "sum", "product"],
)
def test_gram_blocks_equals_the_gram_of_all_rows(kernel, values):
    X1 = jax.random.normal(jax.random.key(0), (4, 2))
    X2 = jnp.concatenate([X1[:1], jax.random.normal(jax.random.key(1), (2, 2))])
    indexed = kl.DerivativeIndexed(kernel)
    rows1, rows2 = (kl.derivative_inputs(X, values=values) for X in (X1, X2))
    got = indexed.gram_blocks(X1, X2, values=values)
    assert jnp.isfinite(got).all()  # X1 and X2 share a point
    assert jnp.allclose(got, indexed(rows1, rows2), atol=1e-12)


@pytest.mark.slow
def test_gram_blocks_gradient_matches_finite_differences():
    X = jax.random.normal(jax.random.key(0), (4, 2))
    weights = jax.random.normal(jax.random.key(1), (12, 12))

    def loss(ell):
        kernel = kl.DerivativeIndexed(kl.Matern(ell, nu=2.5))
        return jnp.sum(weights * kernel.gram_blocks(X, X))

    step = 1e-5
    slope = (loss(0.8 + step) - loss(0.8 - step)) / (2 * step)
    assert jnp.allclose(jax.grad(loss)(0.8), slope, rtol=1e-6)


def test_gram_blocks_builds_each_block_once():
    kernel = kl.DerivativeIndexed(kl.RBF(0.7))

    def flops(f, *args):
        cost = jax.jit(lambda *a: f(*a)).lower(*args).compile().cost_analysis()
        return cost["flops"]

    small, large = jnp.ones((10, 3)), jnp.ones((20, 3))
    blocks = flops(kernel.gram_blocks, small, small)
    assert flops(kernel.gram_blocks, large, large) < 4.5 * blocks
    rows = kl.derivative_inputs(small)
    # (D + 1)² = 16 entries per block, so up to 16 times the work
    assert flops(kernel, rows, rows) > 8 * blocks


def test_gram_blocks_refuses_a_rough_column():
    kernel = kl.DerivativeIndexed(
        kl.RBF().select((0,)) * kl.Index(jnp.ones((2, 1)), jnp.zeros(2)).select((1,))
    )
    with pytest.raises(ValueError, match="no derivative along column 1"):
        kernel.gram_blocks(jnp.zeros((2, 2)), jnp.zeros((2, 2)))


@pytest.mark.parametrize("nu", [1.5, 2.5])
def test_a_second_derivative_needs_a_second_order_smooth_kernel(nu):
    # autodiff returns a variance of 0 for f'' of a Matern-3/2, which has none
    once = kl.Derivative(kl.Matern(nu=nu), dx=0, dy=0)
    # one derivative per argument, in two steps, is still a first derivative
    split = kl.Derivative(kl.Derivative(kl.Matern(nu=nu), dx=0), dy=0)
    x = jnp.array([0.4])
    assert jnp.allclose(split.pairwise(x, x), once.pairwise(x, x))
    for inner in (once, once + kl.RBF(), kl.Derivative(kl.Matern(nu=nu), dx=0)):
        if nu < 2.0:
            with pytest.raises(ValueError, match="2 times mean-square"):
                kl.Derivative(inner, dx=0)
        else:
            kl.Derivative(inner, dx=0)
    if nu > 2.0:  # 3 nu^2 / ((nu - 1) (nu - 2)) = 25
        twice = kl.Derivative(once, dx=0, dy=0)
        assert jnp.allclose(twice.pairwise(x, x), 25.0, rtol=1e-4)


def test_nested_derivatives_give_the_covariance_of_a_laplacian():
    k, X = kl.RBF(), jax.random.normal(jax.random.key(0), (6, 2))

    def second(i, j):
        return kl.Derivative(kl.Derivative(k, dx=i, dy=j), dx=i, dy=j)

    got = (second(0, 0) + second(0, 1) + second(1, 0) + second(1, 1))(X, X)
    s = jnp.sum((X[:, None] - X[None]) ** 2, axis=-1)
    assert jnp.allclose(got, (s**2 - 8 * s + 8) * jnp.exp(-s / 2), atol=1e-4)
    assert jnp.linalg.eigvalsh(got).min() > 0

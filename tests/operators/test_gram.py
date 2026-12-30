"""`GramOperator`, the diagonal next to it, and weighted sums, against dense algebra."""

from __future__ import annotations

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import kernellib as kl
from kernellib._einx import einsum
from kernellib._testing import tree_allclose


N = 11
MASK = jnp.array([True, True, False, True, True, True, False, False, True, True, True])


def _X(n=N, key=0, dtype=None):
    return jr.uniform(jr.key(key), (n, 2), dtype=dtype)


def _kernel(lengthscale=0.4, variance=1.3):
    return kl.Matern(nu=1.5, lengthscale=lengthscale, variance=variance)


def _dense(kernel, X, mask):
    K = np.array(kernel(X, X))
    if mask is not None:
        K[~np.asarray(mask)] = 0.0
        K[:, ~np.asarray(mask)] = 0.0
    return K


class _GramOnly(kl.AbstractKernel):
    """A kernel that only gives whole blocks."""

    def __call__(self, X1, X2):
        return _kernel()(X1, X2)


@pytest.mark.parametrize("mask", [None, MASK], ids=["all", "masked"])
def test_operator_matches_the_dense_gram(mask):
    X, kernel = _X(), _kernel()
    K = _dense(kernel, X, mask)
    # 4 rows per step: 11 rows leave a last block of 3
    gram = kl.GramOperator(kernel, X, mask=mask, block_size=4)
    v = jr.normal(jr.key(1), (N,))
    assert jnp.allclose(gram.mv(v), K @ v)
    assert jnp.allclose(gram.as_matrix(), K)
    assert gram.T is gram
    assert jnp.allclose(lx.diagonal(gram), jnp.diag(K))
    for got, offset in zip(lx.tridiagonal(gram), (0, -1, 1), strict=True):
        assert jnp.allclose(got, jnp.diag(K, k=offset))
    rows, cols = jnp.array([4, 2, 0, -1]), jnp.array([1, 4])
    block = gaussx_linalg.submatrix(gram, rows, cols)
    assert jnp.allclose(block, K[np.ix_(rows, cols)])
    empty = jnp.array([], dtype=int)
    assert gaussx_linalg.submatrix(gram, empty, cols).shape == (0, 2)
    assert gaussx_linalg.submatrix(gram, rows, empty).shape == (4, 0)


def test_blocks_are_read_without_forming_the_matrix(monkeypatch):
    system = kl.gram_plus_diagonal(_kernel(), _X(), 0.1)
    rows, cols = jnp.array([4, 0]), jnp.array([1, 4])
    expected = system.as_matrix()[jnp.ix_(rows, cols)]

    def refuse(self):
        raise AssertionError("the kernel matrix was formed")

    monkeypatch.setattr(kl.GramOperator, "as_matrix", refuse)
    assert jnp.allclose(gaussx_linalg.submatrix(system, rows, cols), expected)


def test_predicates_and_tags():
    gram = kl.GramOperator(_kernel(), _X())
    assert lx.is_symmetric(gram) and lx.is_positive_semidefinite(gram)
    for predicate in (
        lx.is_negative_semidefinite,
        lx.is_diagonal,
        lx.is_tridiagonal,
        lx.is_lower_triangular,
        lx.is_upper_triangular,
        lx.has_unit_diagonal,
    ):
        assert not predicate(gram)
    assert lx.conj(gram) is gram
    assert lx.materialise(gram) is gram
    with pytest.warns(UserWarning, match="not positive semidefinite"):
        indefinite = kl.gram_plus_diagonal(kl.Tanh(), _X(), 0.1)
    assert lx.is_symmetric(indefinite)
    assert not lx.is_positive_semidefinite(indefinite)


@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "per-row"])
def test_masked_system_equals_the_observed_rows(scalar):
    """Solve and log-determinant, with NaN readings where rows are missing."""
    X, kernel = _X(), _kernel()
    noise = 0.1 if scalar else jnp.linspace(0.1, 0.4, N)
    y = jnp.where(MASK, jnp.sin(6.0 * X[:, 0]), jnp.nan)
    seen = np.flatnonzero(MASK)
    K = kernel(X[seen], X[seen]) + jnp.diag(jnp.broadcast_to(noise, (N,))[seen])
    system = kl.gram_plus_diagonal(kernel, X, noise, mask=MASK)
    # the product is not reached by a value in a missing row
    assert jnp.all(jnp.isfinite(kl.GramOperator(kernel, X, mask=MASK).mv(y)))
    solver = gaussx_linalg.CGSolver(rtol=1e-10, atol=1e-10)
    x = solver.solve(system, jnp.where(MASK, y, 0.0))
    # CG stops at a residual of 1e-10 * |y|; the smallest eigenvalue is at least 0.1
    assert jnp.allclose(x[seen], jnp.linalg.solve(K, y[seen]), atol=1e-7)
    assert jnp.allclose(x[~MASK], 0.0)
    dense = jnp.linalg.slogdet(system.as_matrix())[1]
    assert jnp.allclose(dense, jnp.linalg.slogdet(K)[1])


def test_gaussx_reads_the_kernel_and_the_diagonal_apart():
    noise = jnp.linspace(0.1, 0.4, N)
    split = gaussx_linalg.split_diagonal(
        kl.gram_plus_diagonal(_kernel(), _X(), noise, mask=MASK)
    )
    assert split is not None
    assert jnp.allclose(split.diagonal, jnp.where(MASK, noise, 1.0))
    assert jnp.allclose(split.base.as_matrix(), _dense(_kernel(), _X(), MASK))


@pytest.mark.parametrize("mask", [None, MASK], ids=["all", "masked"])
def test_gradients_match_dense(mask):
    """In the kernel, the inputs and the noise, by reverse mode under jit."""
    X, v = _X(), jr.normal(jr.key(1), (N,))

    def quadratic(build):
        def value(kernel, X, noise):
            return jnp.dot(v, build(kernel, X, noise))

        return jax.jit(jax.grad(value, argnums=(0, 1, 2)))

    def matrix_free(kernel, X, noise):
        system = kl.gram_plus_diagonal(kernel, X, noise, mask=mask, block_size=4)
        return system.mv(v)

    def dense(kernel, X, noise):
        K = kernel(X, X) + noise * jnp.eye(N)
        if mask is None:
            return K @ v
        both = einsum(mask * 1.0, mask * 1.0, "i, j -> i j")
        return jnp.where(both > 0, K, 0.0) @ v + jnp.where(mask, 0.0, v)

    arguments = (_kernel(), X, jnp.asarray(0.1))
    assert tree_allclose(
        quadratic(matrix_free)(*arguments), quadratic(dense)(*arguments)
    )


def test_gram_only_kernel_and_vmap():
    """A kernel without `pairwise` works, and a batch of days goes through vmap."""
    days = jnp.stack([_X(key=1), _X(key=2)])
    masks = jnp.stack([MASK, ~MASK])
    v = jr.normal(jr.key(3), (N,))
    kernel = _kernel()

    def product(X, mask):
        return kl.GramOperator(kernel, X, mask=mask).mv(v)

    batched = jax.vmap(product)(days, masks)
    looped = jnp.stack([product(X, m) for X, m in zip(days, masks, strict=True)])
    assert jnp.allclose(batched, looped)

    gram_only = _GramOnly()
    assert not gram_only.is_pointwise
    product = kl.GramOperator(gram_only, days[0]).mv(v)
    assert jnp.allclose(product, gram_only(days[0], days[0]) @ v)


def test_float32_inputs_stay_float32():
    """A float64 hyperparameter under x64 must not change the dtype."""
    X = _X(dtype=jnp.float32)
    kernel = _kernel(lengthscale=jnp.asarray(0.4, jnp.float64))
    gram = kl.GramOperator(kernel, X)
    v = jnp.ones(N, jnp.float32)
    index = jnp.arange(3)
    for value in (
        gram.mv(v),
        gram.as_matrix(),
        lx.diagonal(gram),
        gaussx_linalg.submatrix(gram, index, index),
        kl.gram_plus_diagonal(kernel, X, 0.1).mv(v),
    ):
        assert value.dtype == jnp.float32


def test_integer_inputs_do_not_round_the_kernel():
    """Node indices of a graph, and days since a date."""
    graph = kl.GraphMatern(kl.grid_graph((5,)), nu=1.5, lengthscale=2.0)
    nodes = jnp.array([[0], [1], [4]])
    v = jnp.array([0.5, 0.25, 1.0])
    K = graph(nodes, nodes)
    assert jnp.allclose(kl.GramOperator(graph, nodes).mv(v), K @ v)
    assert jnp.allclose(kl.weighted_cross(graph, v[None], nodes, nodes), v @ K)
    system = kl.gram_plus_diagonal(graph, nodes, 0.1 * v)
    assert jnp.allclose(system.mv(v), K @ v + 0.1 * v * v)
    assert jnp.allclose(lx.diagonal(system), jnp.diag(K) + 0.1 * v)


def test_nan_coordinates_of_missing_rows_do_not_spread():
    X = _X()
    bad = jnp.where(MASK[:, None], X, jnp.nan)
    v = jr.normal(jr.key(1), (N,))

    def value(lengthscale, X):
        return v @ kl.GramOperator(_kernel(lengthscale), X, mask=MASK).mv(v)

    expected = jax.value_and_grad(value)(0.4, X)
    assert tree_allclose(jax.value_and_grad(value)(0.4, bad), expected)


def test_empty_inputs():
    empty = kl.GramOperator(_kernel(), jnp.zeros((0, 2)))
    assert empty.mv(jnp.zeros(0)).shape == (0,)
    assert empty.as_matrix().shape == (0, 0)
    assert kl.weighted_cross(
        _kernel(), jnp.zeros((3, 0)), jnp.zeros((0, 2)), _X()
    ).shape == (3, N)


def test_diagonal_of_a_gram_only_kernel_is_linear_in_n():
    class OneRow(_GramOnly):
        def __call__(self, X1, X2):
            assert X1.shape[0] == X2.shape[0] == 1
            return super().__call__(X1, X2)

    assert jnp.allclose(lx.diagonal(kl.GramOperator(OneRow(), _X())), 1.3)


def test_weighted_cross_matches_dense():
    X1, X2, kernel = _X(), _X(5, key=4), _kernel()
    W = jr.normal(jr.key(5), (3, N))
    got = kl.weighted_cross(kernel, W, X1, X2, block_size=2)
    assert jnp.allclose(got, W @ kernel(X1, X2))


def test_bad_arguments_raise():
    with pytest.raises(ValueError, match="X must have shape"):
        kl.GramOperator(_kernel(), jnp.ones(3))
    with pytest.raises(ValueError, match="mask must have shape"):
        kl.GramOperator(_kernel(), _X(), mask=MASK[:3])
    with pytest.raises(ValueError, match="block_size"):
        kl.GramOperator(_kernel(), _X(), block_size=0)

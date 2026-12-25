"""Blocks K[I, J] of the kernel operators, read without forming K."""

from __future__ import annotations

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

import kernellib as kl
from kernellib._testing import tree_allclose


X = jr.normal(jr.key(0), (30, 2))
Z = jr.normal(jr.key(1), (7, 2))
ROWS, COLS = jnp.array([4, 0, -1]), jnp.array([1, 4])
KERNEL = kl.Matern(nu=1.5)


def _rbf(params, x, y):
    return params * jnp.exp(-0.5 * jnp.sum((x - y) ** 2))


OPERATORS = {
    "implicit": kl.ImplicitKernelOperator(KERNEL.pairwise, X, noise_var=0.3),
    "implicit_params": kl.ImplicitKernelOperator(_rbf, X, params=jnp.asarray(2.0)),
    "kernel": kl.KernelOperator(_rbf, X, Z, jnp.asarray(2.0)),
    "cross": kl.ImplicitCrossKernelOperator(KERNEL.pairwise, X, Z),
    "bridge": kl.to_operator(KERNEL, X, noise=0.3, implicit=True),
}


@pytest.mark.parametrize("name", OPERATORS)
def test_block_matches_the_dense_matrix(name, monkeypatch):
    operator = OPERATORS[name]
    expected = operator.as_matrix()[ROWS][:, COLS]

    def refuse(self):
        raise AssertionError("the kernel matrix was formed")

    monkeypatch.setattr(type(operator), "as_matrix", refuse)
    block = jax.jit(gaussx_linalg.submatrix)(operator, ROWS, COLS)
    assert tree_allclose(block, expected)


def test_the_fused_noise_is_on_the_diagonal():
    index = jnp.array([2, 5])
    block = gaussx_linalg.submatrix(OPERATORS["implicit"], index, index)
    assert tree_allclose(jnp.diag(block), KERNEL.diag(X[index]) + 0.3)


def test_stochastic_dual_descent_solves_an_implicit_kernel():
    operator = kl.to_operator(KERNEL, X, noise=0.3, implicit=True)
    assert lx.is_positive_semidefinite(operator)
    y = jnp.sin(X[:, 0])
    solver = gaussx_linalg.StochasticDualDescentSolver(
        jr.key(0), passes=400, batch_size=6
    )
    exact = jnp.linalg.solve(operator.as_matrix(), y)
    assert tree_allclose(solver.solve(operator, y), exact, atol=1e-4)


@pytest.mark.parametrize("name", OPERATORS)
def test_an_empty_index_gives_an_empty_block(name):
    empty = jnp.array([], dtype=int)
    assert gaussx_linalg.submatrix(OPERATORS[name], empty, COLS).shape == (0, 2)


def test_a_batched_operator_is_refused():
    batched = kl.KernelOperator(_rbf, jnp.stack([X, X + 1]), jnp.stack([Z, Z]), 2.0)
    with pytest.raises(ValueError, match="batch"):
        gaussx_linalg.submatrix(batched, ROWS, COLS)

"""Averages of the kernels at an uncertain input, in closed form (#418)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

import kernellib as kl


KERNELS = [
    kl.RBF(lengthscale=0.9, variance=1.3),
    kl.RBF(lengthscale=jnp.array([0.8, 1.5]), variance=0.7),
    kl.Linear(variance=0.6, bias=0.4),
    kl.Constant(variance=1.7),
]
MEAN = jnp.array([0.3, -0.5])
NODES = jnp.array([[-1.0, 0.2], [0.4, -0.7], [1.2, 1.1]])
VAR = jnp.array([0.2, 0.5])
COVS = [
    lx.DiagonalLinearOperator(VAR),
    lx.MatrixLinearOperator(
        jnp.array([[0.4, 0.15], [0.15, 0.2]]), lx.positive_semidefinite_tag
    ),
]


class State(NamedTuple):
    """What the methods read of a Gaussian."""

    mean: jax.Array
    cov: lx.AbstractLinearOperator


def _all(kernel, state, nodes=NODES):
    return kernel.psi0(state), kernel.psi1(state, nodes), kernel.psi2(state, nodes)


@pytest.mark.parametrize("cov", COVS, ids=["diagonal", "full"])
@pytest.mark.parametrize("kernel", KERNELS, ids=["rbf", "ard", "linear", "constant"])
def test_averages_equal_gauss_hermite(kernel, cov):
    points, weights = np.polynomial.hermite_e.hermegauss(40)
    unit = np.stack(np.meshgrid(points, points, indexing="ij"), -1).reshape(-1, 2)
    weights = np.outer(weights, weights).ravel() / (2 * np.pi)
    draws = MEAN + unit @ np.linalg.cholesky(cov.as_matrix()).T
    cross = np.asarray(kernel(draws, NODES))
    want = weights @ kernel.diag(draws), weights @ cross, (cross.T * weights) @ cross
    state = State(MEAN, cov)
    for got, expected in zip(_all(kernel, state), want, strict=True):
        # 1e-10: 40 nodes per dimension resolve these smooth integrands to round-off
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kernel", KERNELS, ids=["rbf", "ard", "linear", "constant"])
def test_a_certain_input_gives_the_kernel_with_finite_gradients(kernel):
    def averages(mean, var):
        state = State(mean, lx.DiagonalLinearOperator(var))
        return _all(kernel, state)

    zero = jnp.zeros(2)
    column = kernel(NODES, MEAN[None])[:, 0]
    want = kernel.diag(MEAN[None])[0], column, jnp.outer(column, column)
    for got, expected in zip(averages(MEAN, zero), want, strict=True):
        np.testing.assert_allclose(got, expected, rtol=1e-12)
    slopes = jax.jacobian(averages, argnums=(0, 1))(MEAN, zero)
    assert all(jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(slopes))

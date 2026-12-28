"""Distances far from the origin (gh-398): dates in years, coordinates in km.

A stationary kernel sees only differences, so moving every input by the same
amount must not change the Gram, also in float32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kernellib as kl
from kernellib._einx import rearrange
from kernellib.functional._distances import _pairwise_sq_dist


KERNELS = [kl.Matern(nu=0.5), kl.Matern(nu=1.5), kl.RBF()]


@pytest.mark.parametrize("dim", [1, 2, 6])
@pytest.mark.parametrize("kernel", KERNELS, ids=["matern12", "matern32", "rbf"])
def test_gram_ignores_a_common_offset_in_float32(kernel, dim):
    """24 months in a row, from year 0 and from year 2000.

    float32 holds 2000 plus a month to 6e-5 years, so a difference is off by
    at most 1.2e-4 per dimension; the slope of these kernels is at most 1 per
    unit distance, which leaves 1.2e-4 sqrt(2) = 2e-4. In six dimensions the
    squares are multiplied out: eps * spread² = 6e-8 * 48 of a squared
    distance is round-off, and Matérn 1/2 takes the root of it, 1.7e-3.
    """
    atol = 1e-3 if dim <= 4 else 3e-3
    months = np.outer(np.arange(24) / 12, np.ones(dim))
    near = jnp.asarray(months, jnp.float32)
    far = jnp.asarray(months + 2000.0, jnp.float32)
    K = kernel(far, far)
    assert K.dtype == jnp.float32
    np.testing.assert_allclose(K, kernel(near, near), rtol=0, atol=atol)
    assert np.linalg.eigvalsh(np.asarray(K, np.float64)).min() > -atol


def test_ard_gram_ignores_a_common_offset_in_float32():
    months = np.outer(np.arange(24) / 12, np.ones(2))
    kernel = kl.RBF(lengthscale=jnp.array([0.5, 2.0], jnp.float32))
    near = jnp.asarray(months, jnp.float32)
    far = jnp.asarray(months + 2000.0, jnp.float32)
    np.testing.assert_allclose(kernel(far, far), kernel(near, near), atol=1e-3)


def test_points_one_km_apart_on_the_earth_in_float32():
    """Coordinates in km from the Earth's centre: exp(-1/2), not 1.

    float32 holds 6371 km to 2.4e-4 km, so the 1 km is right to 5e-4.
    """
    angle = 1 / 6371
    two = 6371 * np.array([[1, 0, 0], [np.cos(angle), np.sin(angle), 0]])
    X = jnp.asarray(two, jnp.float32)
    assert kl.RBF()(X, X)[0, 1] == pytest.approx(np.exp(-0.5), abs=1e-3)


@pytest.mark.parametrize("dim", [1, 3, 6])
def test_swapping_the_inputs_transposes(dim):
    rng = np.random.default_rng(0)
    X1 = jnp.asarray(2000 + rng.standard_normal((7, dim)), jnp.float32)
    X2 = jnp.asarray(2000 + rng.standard_normal((5, dim)), jnp.float32)
    # Six dimensions go through a matrix product, whose transpose may round
    # differently, by a few float32 eps of the squared norms (about 10).
    np.testing.assert_allclose(
        _pairwise_sq_dist(X1, X2),
        rearrange(_pairwise_sq_dist(X2, X1), "m n -> n m"),
        rtol=0,
        atol=0 if dim < 6 else 1e-5,
    )


@pytest.mark.parametrize("dim", [2, 6])
def test_hessian_at_coincident_points(dim):
    x = jnp.full(dim, 2000.0)
    row = rearrange(x, "d -> 1 d")

    def squared_distance(a):
        return _pairwise_sq_dist(rearrange(a, "d -> 1 d"), row)[0, 0]

    hessian = jax.hessian(squared_distance)(x)
    np.testing.assert_allclose(hessian, 2.0 * np.eye(dim), atol=1e-12)


def test_nearest_neighbors_far_from_the_origin_in_float32():
    """Points 1 m apart at a UTM northing of 5,000 km."""
    metres = jnp.asarray(5e6 + np.outer(np.arange(6.0) ** 2, [0, 1]), jnp.float32)
    graph = kl.nearest_neighbors(metres, 1)
    assert graph.indices[:, 0].tolist() == [1, 0, 1, 2, 3, 4]
    np.testing.assert_allclose(graph.distances[:, 0], [1, 1, 3, 5, 7, 9])

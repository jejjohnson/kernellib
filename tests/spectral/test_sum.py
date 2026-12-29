"""SumFeatures: one feature map per part of a sum, each on its own columns."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kernellib as kl
from kernellib._einx import einsum, rearrange


# columns: time, x, y
X = jax.random.uniform(jax.random.key(0), (30, 3), minval=-1.0)
SEASON = kl.ActiveDims(kl.Periodic(period=1.0, lengthscale=1.2), dims=(0,))
EDDIES = kl.ActiveDims(kl.RBF(lengthscale=0.6, variance=1.4), dims=(1, 2))
PERIODIC = kl.PeriodicFeatures(12)
LAPLACE = kl.LaplaceEigenfunctionFeatures(20, boundary_factor=3.0)


def _gram(phi):
    return einsum(phi, phi, "n r, m r -> n m")


@pytest.mark.parametrize(
    "kernel",
    [
        SEASON + EDDIES,
        2.5 * SEASON + EDDIES,
        0.3 * (SEASON + 2.0 * EDDIES),
        kl.Sum(kl.Sum(SEASON), 1.7 * EDDIES),
        kl.ActiveDims(2.0 * SEASON.kernel, dims=(0,)) + EDDIES,
        kl.ActiveDims(SEASON, dims=(2, 0)) + EDDIES,
    ],
    ids=["sum", "scaled part", "scaled sum", "nested", "scale inside", "dims twice"],
)
def test_gram_is_the_kernel(kernel):
    phi = kl.SumFeatures(PERIODIC, LAPLACE).fit(kernel, X)
    assert phi(X).shape == (30, 25 + 400)
    # the Laplace tail at 20 sines per axis is below 1e-5 for this lengthscale
    np.testing.assert_allclose(_gram(phi(X)), kernel(X, X), atol=1e-5)


def test_each_block_is_its_own_map():
    key = jax.random.key(1)
    rff = kl.RandomFourierFeatures(8, key)
    phi = kl.SumFeatures(rff, PERIODIC).fit(4.0 * EDDIES + SEASON, X)(X)
    # the columns of the part alone, times the root of its scale
    alone = rff.fit(EDDIES.kernel, X[:, 1:])(X[:, 1:])
    np.testing.assert_allclose(phi[:, :16], 2.0 * alone, rtol=1e-12)


def test_one_map_takes_active_dims():
    rff = kl.RandomFourierFeatures(16, jax.random.key(2))
    with pytest.raises(NotImplementedError):
        rff.fit(EDDIES, X)
    phi = kl.SumFeatures(rff).fit(EDDIES, X)
    # time has no part in it
    np.testing.assert_allclose(phi(X), phi(X.at[:, 0].set(9.0)), rtol=1e-12)
    np.testing.assert_allclose(jnp.diagonal(_gram(phi(X))), 1.4, rtol=1e-12)


def test_a_product_can_be_a_part():
    line = kl.LaplaceEigenfunctionFeatures(24, boundary_factor=3.0)
    space_time = kl.ActiveDims(kl.RBF(lengthscale=0.6), dims=(0,)) * kl.ActiveDims(
        kl.RBF(lengthscale=0.6), dims=(1, 2)
    )
    kernel = SEASON + space_time
    phi = kl.SumFeatures(PERIODIC, kl.KroneckerFeatures(line, LAPLACE, space_dims=1))
    phi = phi.fit(kernel, X)
    np.testing.assert_allclose(_gram(phi(X)), kernel(X, X), atol=1e-4)


def test_gradients_reach_every_part():
    def total(season_scale, period, lengthscale):
        kernel = season_scale * kl.ActiveDims(
            kl.Periodic(period=period), dims=(0,)
        ) + kl.ActiveDims(kl.RBF(lengthscale=lengthscale), dims=(1, 2))
        phi = kl.SumFeatures(PERIODIC, LAPLACE).fit(kernel, X)
        return _gram(phi(X))[0, 1:].sum(), kernel(X, X)[0, 1:].sum()

    args = (jnp.asarray(0.7), jnp.asarray(1.1), jnp.asarray(0.6))
    ours = jax.grad(lambda *a: total(*a)[0], argnums=(0, 1, 2))(*args)
    exact = jax.grad(lambda *a: total(*a)[1], argnums=(0, 1, 2))(*args)
    np.testing.assert_allclose(jnp.stack(ours), jnp.stack(exact), rtol=1e-3)
    assert bool(jnp.all(jnp.abs(jnp.stack(exact)) > 1e-3))


def test_fitted_map_jits_and_keeps_float32():
    X32 = X.astype(jnp.float32)
    phi = kl.SumFeatures(PERIODIC, LAPLACE).fit(0.5 * SEASON + EDDIES, X)
    np.testing.assert_allclose(eqx.filter_jit(phi)(X), phi(X), rtol=1e-12, atol=1e-12)
    kernel32 = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), SEASON + EDDIES)
    phi32 = kl.SumFeatures(PERIODIC, LAPLACE).fit(0.5 * kernel32, X32)
    assert phi32(X32).dtype == jnp.float32


def test_integer_inputs_keep_the_scale():
    days = rearrange(jnp.arange(8), "n -> n 1")
    landmarks = kl.NystromFeatures(8, jax.random.key(4))
    phi = kl.SumFeatures(landmarks).fit(0.5 * kl.RBF(lengthscale=3.0), days)
    np.testing.assert_allclose(jnp.diagonal(_gram(phi(days))), 0.5, atol=1e-5)


def test_dependence_measures_draw_twice():
    # hsic splits the key of its map, also when a SumFeatures holds it
    rff = kl.RandomFourierFeatures(4, jax.random.key(3))
    bare = kl.hsic(kl.RBF(), kl.RBF(), X, X, approx=rff)
    summed = kl.hsic(kl.RBF(), kl.RBF(), X, X, approx=kl.SumFeatures(rff))
    np.testing.assert_allclose(summed, bare, rtol=1e-12)


def test_errors_name_the_problem():
    with pytest.raises(ValueError, match="at least one"):
        kl.SumFeatures()
    with pytest.raises(ValueError, match=r"2 parts \(Periodic, RBF\).*1 maps"):
        kl.SumFeatures(PERIODIC).fit(SEASON + EDDIES, X)
    with pytest.raises(ValueError, match="X has 2 columns"):
        kl.SumFeatures(PERIODIC, LAPLACE).fit(SEASON + EDDIES, X[:, :2])
    with pytest.raises(RuntimeError, match="not fitted"):
        kl.SumFeatures(PERIODIC)(X)

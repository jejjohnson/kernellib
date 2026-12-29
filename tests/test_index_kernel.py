"""`Index`: the covariance between fields that are read at different places."""

from __future__ import annotations

import equinox as eqx
import gaussx_linalg
import jax.numpy as jnp
import jax.random as jr
import pytest

import kernellib as kl


W = jnp.array([[1.0, 0.2], [0.5, -1.0], [-0.3, 0.7]])
KAPPA = jnp.array([0.1, 0.0, 2.0])
B = W @ W.T + jnp.diag(KAPPA)
PLACES = jr.normal(jr.key(0), (5, 2))


def _rows(labels, places):
    return jnp.concatenate([jnp.asarray(labels, float)[:, None], places], axis=1)


def _model(index):
    return index.select((0,)) * kl.Matern(nu=1.5).select((1, 2))


def test_shared_places_give_the_kronecker_product():
    rows = _rows(jnp.repeat(jnp.arange(3), 5), jnp.tile(PLACES, (3, 1)))
    gram = _model(kl.Index(W, KAPPA))(rows, rows)
    expected = jnp.kron(B, kl.Matern(nu=1.5)(PLACES, PLACES))
    assert jnp.allclose(gram, expected, atol=1e-14)


def test_scattered_readings_match_the_recipe_with_feature_kernels():
    labels = jnp.array([2, 0, 0, 2, 1])
    rows = _rows(labels, PLACES)
    space = kl.Matern(nu=1.5).select((1, 2))
    by_hand = kl.FeatureKernel(lambda p: W[p[0].astype(int)]) * space
    for field in range(3):
        own = kl.FeatureKernel(
            lambda p, field=field: jnp.sqrt(KAPPA[field]) * (p[0] == field)
        )
        by_hand = by_hand + own * space
    kernel = _model(kl.Index(W, KAPPA))
    assert jnp.allclose(kernel(rows, rows), by_hand(rows, rows), atol=1e-14)
    assert jnp.allclose(kernel.diag(rows), jnp.diag(kernel(rows, rows)))


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("label", [-1.0, 3.0, 0.5, jnp.nan])
def test_a_wrong_label_raises(label, jit):
    # JAX would clamp it and read another field
    kernel = kl.Index(W, KAPPA)
    gram = eqx.filter_jit(kernel) if jit else kernel
    with pytest.raises(Exception, match="whole numbers from 0 to 2"):
        gram(jnp.array([[0.0], [label]]), jnp.zeros((1, 1))).block_until_ready()


def test_float32_labels_pass():
    X = jnp.array([[0.0], [2.0]], dtype=jnp.float32)
    assert jnp.allclose(
        kl.Index(W, KAPPA)(X, X), B[jnp.ix_(jnp.r_[0, 2], jnp.r_[0, 2])]
    )


def test_wrong_shapes_raise():
    with pytest.raises(ValueError, match=r"weights \(P, R\)"):
        kl.Index(W, KAPPA[:2])
    with pytest.raises(ValueError, match="column of labels alone"):
        kl.Index(W, KAPPA)(jnp.zeros((3, 2)), jnp.zeros((3, 2)))


def test_the_operator_keeps_the_low_rank():
    X = jnp.tile(jnp.arange(3.0), 4)[:, None]
    operator = kl.to_operator(kl.Index(W, KAPPA), X, noise=0.1)
    assert isinstance(operator, gaussx_linalg.LowRankUpdate)
    dense = kl.Index(W, KAPPA)(X, X) + 0.1 * jnp.eye(12)
    assert jnp.allclose(operator.as_matrix(), dense)


def test_no_derivative_along_the_labels():
    kernel = _model(kl.Index(W, KAPPA))
    with pytest.raises(ValueError, match="no derivative along column 0"):
        kl.Derivative(kernel, dx=0)
    slope = kl.Derivative(kernel, dx=1)
    assert jnp.isfinite(
        slope(_rows([0, 1], PLACES[:2]), _rows([2, 1], PLACES[:2]))
    ).all()

"""FeatureKernel and Modulated (#57), ChangePoints (#409)."""

from __future__ import annotations

import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import pytest

import kernellib as kl


X = jax.random.normal(jax.random.key(0), (25, 3))


@pytest.mark.slow
def test_identity_features_are_the_linear_kernel():
    k = kl.FeatureKernel(lambda x: x)
    assert jnp.allclose(k(X, X), kl.Linear()(X, X))
    assert jnp.allclose(k.diag(X), kl.Linear().diag(X))
    assert jnp.allclose(k.pairwise(X[1], X[4]), X[1] @ X[4])


def test_scalar_features_are_an_outer_product():
    f = lambda x: jnp.sin(x[0]) + x[1]
    fx = jax.vmap(f)(X)
    assert jnp.allclose(kl.FeatureKernel(f)(X, X), jnp.outer(fx, fx))


@pytest.mark.slow
@pytest.mark.parametrize(
    "make",
    [
        lambda: kl.RandomFourierFeatures(64, jax.random.key(1)),
        lambda: kl.NystromFeatures(10, jax.random.key(1)),
    ],
    ids=["rff", "nystrom"],
)
def test_a_fitted_feature_map_is_its_approximation_as_a_kernel(make):
    fmap = make().fit(kl.Matern(nu=1.5), X)
    k = kl.FeatureKernel(fmap)
    Phi = fmap(X)
    assert jnp.allclose(k(X, X), Phi @ Phi.T, atol=1e-10)
    assert jnp.allclose(k.pairwise(X[0], X[3]), Phi[0] @ Phi[3], atol=1e-10)


@pytest.mark.slow
def test_feature_kernel_stays_low_rank_in_to_operator():
    k = kl.FeatureKernel(lambda x: jnp.concatenate([x, x**2])) + kl.White(0.1)
    op = kl.to_operator(k, X)
    assert isinstance(op, gaussx_linalg.LowRankUpdate)
    assert op.U.shape == (25, 6)
    assert jnp.allclose(op.as_matrix(), k(X, X), atol=1e-12)


@pytest.mark.slow
def test_modulated_is_a_congruence():
    a = lambda x: 1.0 + x[0] ** 2
    k = kl.Modulated(kl.RBF(lengthscale=0.7), amplitude=a)
    ax = jax.vmap(a)(X)
    K = k(X, X)
    assert jnp.allclose(K, ax[:, None] * kl.RBF(lengthscale=0.7)(X, X) * ax[None, :])
    assert jnp.allclose(k.diag(X), ax**2)
    assert jnp.allclose(K[2, 7], k.pairwise(X[2], X[7]))
    assert jnp.linalg.eigvalsh(K).min() > -1e-10
    assert k.is_pointwise


def test_constant_amplitude_is_scaling():
    k = kl.Modulated(kl.Matern(), amplitude=lambda x: 3.0)
    assert jnp.allclose(k(X, X), 9.0 * kl.Matern()(X, X))


def test_modulated_keeps_structure():
    k = kl.Modulated(kl.Linear() + kl.White(0.2), amplitude=lambda x: jnp.exp(x[0]))
    op = kl.to_operator(k, X)
    assert isinstance(op, gaussx_linalg.LowRankUpdate)
    assert jnp.allclose(op.as_matrix(), k(X, X), atol=1e-10)


@pytest.mark.slow
def test_gradients_reach_neural_features_and_amplitudes():
    mlp = eqx.nn.MLP(3, 4, width_size=8, depth=1, key=jax.random.key(2))
    amp = eqx.nn.MLP(3, "scalar", width_size=8, depth=1, key=jax.random.key(3))
    kernel = kl.Modulated(kl.FeatureKernel(mlp) + kl.RBF(), amplitude=amp)

    @eqx.filter_jit
    @eqx.filter_grad
    def grad(k):
        op = kl.to_operator(k, X, noise=0.1)
        return gaussx_linalg.logdet(op)

    g = grad(kernel)
    leaves = jax.tree.leaves(eqx.filter(g, eqx.is_inexact_array))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    assert jnp.any(g.amplitude.layers[0].weight != 0.0)
    assert jnp.any(g.kernel.kernels[0].features.layers[0].weight != 0.0)


# ---------------------------------------------------------------------------
# Nyström and residual kernels (#59)
# ---------------------------------------------------------------------------

Z = X[:6]


@pytest.mark.slow
def test_nystrom_kernel_matches_the_nystrom_operator():
    k = kl.RBF(lengthscale=0.8)
    kz = kl.nystrom_kernel(k, Z, jitter=1e-10)
    expected = kl.nystrom_operator(k(X, Z), kl.to_operator(k, Z)).as_matrix()
    assert jnp.allclose(kz(X, X), expected, atol=1e-6)


@pytest.mark.slow
def test_from_landmarks_equals_a_fit_with_those_landmarks():
    k = kl.Matern(nu=2.5)
    given = kl.NystromFeatures.from_landmarks(k, Z)
    fitted = kl.NystromFeatures(6, jax.random.key(0)).fit(k, X)
    fitted = eqx.tree_at(lambda m: m.landmarks, fitted, Z)
    assert jnp.allclose(given(X), fitted(X))


@pytest.mark.slow
def test_nystrom_residual_is_psd_and_vanishes_on_the_landmarks():
    k = kl.RBF(lengthscale=0.8)
    r = kl.Residual(k, kl.nystrom_kernel(k, Z))
    R = r(X, X)
    assert jnp.linalg.eigvalsh(R).min() > -1e-6
    assert jnp.all(jnp.abs(r.diag(Z)) < 1e-5)
    assert jnp.allclose(r.diag(X), jnp.diag(R), atol=1e-10)
    assert jnp.allclose(R[3, 9], r.pairwise(X[3], X[9]), atol=1e-10)


def test_residual_diag_never_forms_the_gram():
    n = 2048
    Xn = jax.random.normal(jax.random.key(5), (n, 2))
    k = kl.RBF()
    r = kl.Residual(k, kl.nystrom_kernel(k, Xn[:32]))
    assert f"{n},{n}" not in str(jax.make_jaxpr(r.diag)(Xn))


def test_nystrom_kernel_plus_noise_is_low_rank_with_dense_logdet():
    k = kl.nystrom_kernel(kl.RBF(lengthscale=0.8), Z) + kl.White(0.1)
    op = kl.to_operator(k, X)
    assert isinstance(op, gaussx_linalg.LowRankUpdate)
    dense = k(X, X)
    assert jnp.allclose(
        gaussx_linalg.logdet(op), jnp.linalg.slogdet(dense)[1], rtol=1e-8
    )


@pytest.mark.slow
def test_nystrom_kernel_hyperparameters_are_differentiable():
    def loss(ell):
        k = kl.nystrom_kernel(kl.RBF(lengthscale=ell), Z) + kl.White(0.1)
        return gaussx_linalg.logdet(kl.to_operator(k, X))

    g = jax.grad(loss)(jnp.array(0.8))
    assert jnp.isfinite(g) and g != 0.0


# ---------------------------------------------------------------------------
# ChangePoints (#409)
# ---------------------------------------------------------------------------


def _regime_weights(x, places, width):
    """The weights of the formula, regime by regime, ``(J + 1, N)``."""
    steps = [jax.nn.sigmoid((x - place) / width) for place in places]
    starts = [jnp.ones_like(x), *steps]
    ends = [*steps, jnp.zeros_like(x)]
    return [start * (1.0 - end) for start, end in zip(starts, ends, strict=True)]


@pytest.mark.parametrize("places", [(0.2,), (-1.0, 0.1, 0.9)], ids=["one", "three"])
def test_change_points_match_the_formula(places):
    parts = [kl.RBF(0.5), kl.Matern(1.5), kl.Linear(), kl.RBF(2.0, 0.3)]
    parts = parts[: len(places) + 1]
    k = kl.ChangePoints(parts, locations=places, width=0.3, dim=1)
    weights = _regime_weights(X[:, 1], places, 0.3)
    dense = sum(
        jnp.outer(g, g) * part(X, X) for g, part in zip(weights, parts, strict=True)
    )
    K = k(X, X)
    assert jnp.allclose(K, dense, atol=1e-12)
    assert jnp.allclose(k.diag(X), jnp.diag(K), atol=1e-12)
    assert jnp.allclose(k.pairwise(X[2], X[7]), K[2, 7], atol=1e-12)
    assert jnp.linalg.eigvalsh(K).min() > -1e-10
    assert k.is_pointwise and k.is_psd and not k.is_stationary


def test_change_points_are_one_kernel_far_from_the_place():
    upper, deep = kl.Matern(8.0), kl.Matern(80.0)
    k = kl.ChangePoints((upper, deep), locations=[60.0], width=1.0)
    above = jnp.linspace(0.0, 20.0, 6)[:, None]
    below = jnp.linspace(100.0, 200.0, 6)[:, None]
    # sigmoid(-40) = 4e-18
    assert jnp.allclose(k(above, above), upper(above, above), atol=1e-12)
    assert jnp.allclose(k(below, below), deep(below, below), atol=1e-12)
    assert jnp.abs(k(above, below)).max() < 1e-12


def test_change_points_do_not_depend_on_the_order_of_the_places():
    parts = (kl.RBF(0.5), kl.Matern(1.5), kl.RBF(2.0))
    a = kl.ChangePoints(parts, locations=[-0.5, 0.7], width=0.2)
    b = kl.ChangePoints(parts, locations=[0.7, -0.5], width=0.2)
    assert jnp.allclose(a(X, X), b(X, X))


def test_change_points_agree_with_the_matrix_free_operator():
    k = kl.ChangePoints((kl.RBF(0.5), kl.Matern(1.5)), locations=[0.1], width=0.2)
    v = jax.random.normal(jax.random.key(5), (25,))
    dense = kl.to_operator(k, X, noise=0.1).mv(v)
    implicit = kl.to_operator(k, X, noise=0.1, implicit=True).mv(v)
    assert jnp.allclose(implicit, dense, atol=1e-10)


def test_change_points_keep_structure():
    k = kl.ChangePoints((kl.Linear(), kl.White(0.2)), locations=[0.1], width=0.2)
    op = kl.to_operator(k, X)
    assert isinstance(op, gaussx_linalg.LowRankUpdate)
    assert jnp.allclose(op.as_matrix(), k(X, X), atol=1e-10)


def test_change_points_have_finite_gradients_with_a_point_on_the_place():
    points = jnp.array([[0.1], [0.3], [2.0], [300.0]])

    def loss(places, width):
        parts = (kl.RBF(0.5), kl.Matern(1.5))
        return jnp.sum(kl.ChangePoints(parts, places, width)(points, points))

    grads = jax.grad(loss, argnums=(0, 1))(jnp.array([0.1]), jnp.array(0.2))
    assert all(jnp.all(jnp.isfinite(g)) and jnp.any(g != 0.0) for g in grads)


def test_change_points_reject_wrong_arguments():
    parts = (kl.RBF(), kl.Matern())
    with pytest.raises(ValueError, match="needs locations of shape"):
        kl.ChangePoints(parts, locations=[0.0, 1.0], width=0.1)
    with pytest.raises(TypeError, match="takes kernels"):
        kl.ChangePoints((kl.RBF(), 3.0), locations=[0.0], width=0.1)
    with pytest.raises(ValueError, match="out of range"):
        kl.ChangePoints(parts, locations=[0.0], width=0.1, dim=3)(X, X)


def test_change_points_train_places_given_as_whole_numbers():
    k = kl.ChangePoints((kl.RBF(), kl.Matern()), locations=[1], width=0.5)
    grads = eqx.filter_grad(lambda k: jnp.sum(k(X, X)))(k)
    assert jnp.all(jnp.isfinite(grads.locations)) and jnp.all(grads.locations != 0.0)

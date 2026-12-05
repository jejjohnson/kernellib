"""Tests for the localisation tapers and `localization_matrix` (gh-325).

Inputs come from pinned keys: the randomness is incidental, so the tolerances
are deterministic.
"""

from __future__ import annotations

import functools

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import kernellib as kl
from kernellib import functional as F
from kernellib._einx import rearrange


TAPERS = [F.gaspari_cohn, F.gaussian_taper, F.soar_taper]


@pytest.mark.parametrize("taper", TAPERS)
def test_a_taper_is_one_at_zero_distance(taper) -> None:
    assert float(taper(jnp.array(0.0), 1.7)) == 1.0


@pytest.mark.parametrize("taper", TAPERS)
def test_a_taper_is_even_and_within_the_unit_interval(taper) -> None:
    r = jnp.linspace(-6.0, 6.0, 1201)
    values = taper(r, 1.7)
    assert jnp.array_equal(values, taper(-r, 1.7))
    assert float(values.min()) >= 0.0
    assert float(values.max()) <= 1.0


@pytest.mark.parametrize("taper", TAPERS)
def test_a_taper_keeps_the_shape_and_dtype_of_the_distance(taper) -> None:
    r = jnp.ones((3, 4, 2), dtype=jnp.float32)
    values = taper(r, 2.0)
    assert values.shape == r.shape
    assert values.dtype == jnp.float32


def test_gaspari_cohn_is_zero_from_the_support_radius_on() -> None:
    c = 2.0
    r = jnp.linspace(c, 5.0 * c, 401)
    assert jnp.array_equal(F.gaspari_cohn(r, c), jnp.zeros_like(r))
    assert float(F.gaspari_cohn(jnp.array(0.999 * c), c)) > 0.0


def test_gaspari_cohn_is_non_negative_in_float32() -> None:
    # Unclamped, the middle branch rounds to about -1e-6 just inside the
    # support edge in float32 (filterax#182).
    r = jnp.linspace(1.5, 2.0, 20001, dtype=jnp.float32)
    values = F.gaspari_cohn(r, jnp.float32(2.0))
    assert values.dtype == jnp.float32
    assert float(values.min()) >= 0.0


def test_gaspari_cohn_is_continuous_at_its_knots() -> None:
    c, eps = 2.0, 1e-9
    for knot in (0.5 * c, c):
        below = F.gaspari_cohn(jnp.array(knot - eps), c)
        above = F.gaspari_cohn(jnp.array(knot + eps), c)
        assert jnp.allclose(below, above, atol=1e-7)
    # At z = 1 the near branch is −1/4 + 1/2 + 5/8 − 5/3 + 1 = 5/24
    assert jnp.allclose(F.gaspari_cohn(jnp.array(0.5 * c), c), 5.0 / 24.0, atol=1e-12)


def test_gaussian_and_soar_tapers_match_their_formulas() -> None:
    r, L = jnp.linspace(0.0, 9.0, 91), 1.3
    assert jnp.allclose(F.gaussian_taper(r, L), jnp.exp(-0.5 * (r / L) ** 2))
    assert jnp.allclose(F.soar_taper(r, L), (1.0 + r / L) * jnp.exp(-r / L))
    # The decay quoted in the docstring (filterax#183).
    assert round(float(F.soar_taper(jnp.array(5.0), 1.0)), 4) == 0.0404
    assert float(F.soar_taper(jnp.array(6.64), 1.0)) < 0.01
    assert float(F.soar_taper(jnp.array(6.63), 1.0)) > 0.01


def test_the_gaussian_taper_is_the_rbf_kernel_of_the_distance() -> None:
    X = jr.normal(jr.key(0), (6, 2))
    distance = kl.localization_matrix.__defaults__[0](X, X)
    K = F.rbf_kernel(X, X, jnp.array(1.0), jnp.array(1.3))
    assert jnp.allclose(F.gaussian_taper(distance, 1.3), K, atol=1e-12)


@pytest.mark.parametrize("taper", TAPERS)
def test_the_gradient_of_a_taper_is_finite_at_zero(taper) -> None:
    for wrt in (0, 1):
        grad = jax.grad(taper, argnums=wrt)(jnp.array(0.0), jnp.array(1.7))
        assert jnp.isfinite(grad)
    second = jax.grad(jax.grad(taper))(jnp.array(0.0), jnp.array(1.7))
    assert jnp.isfinite(second)


@pytest.mark.parametrize("taper", [F.gaussian_taper, F.soar_taper])
def test_an_infinite_distance_gives_zero_with_finite_gradients(taper) -> None:
    r = jnp.array(jnp.inf)
    assert float(taper(r, 2.0)) == 0.0
    for wrt in (0, 1):
        assert jnp.isfinite(jax.grad(taper, argnums=wrt)(r, jnp.array(2.0)))


def test_the_soar_taper_has_curvature_minus_one_over_l_squared_at_zero() -> None:
    L = 1.7
    second = jax.grad(jax.grad(F.soar_taper))(jnp.array(0.0), L)
    assert jnp.allclose(second, -1.0 / L**2)


@pytest.mark.parametrize("name", ["gaspari_cohn", "gaussian_taper", "soar_taper"])
def test_a_taper_equals_the_gaussx_copy(name: str) -> None:
    # gaussx removes its copies in gaussx#930; the pinned release may also
    # predate one of them.
    theirs = getattr(gaussx_infer, name, None)
    if theirs is None:
        pytest.skip(f"this gaussx has no {name}")
    r = jnp.linspace(0.0, 5.0, 5001)
    assert jnp.allclose(getattr(F, name)(r, 2.0), theirs(r, 2.0), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("taper", TAPERS)
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_the_taper_matrix_of_random_points_is_positive_semidefinite(
    taper, dim: int
) -> None:
    X = jr.uniform(jr.key(dim), (50, dim))
    distance = kl.localization_matrix.__defaults__[0](X, X)
    eigenvalues = jnp.linalg.eigvalsh(taper(distance, 0.6))
    assert float(eigenvalues.min()) > -1e-6


def test_localization_matrix_is_gaspari_cohn_of_the_euclidean_distance() -> None:
    A = jr.normal(jr.key(0), (7, 3))
    B = jr.normal(jr.key(1), (4, 3))
    T = kl.localization_matrix(A, B, 2.5)
    assert T.shape == (7, 4)
    for n, m in [(0, 0), (3, 2), (6, 3)]:
        distance = jnp.linalg.norm(A[n] - B[m])
        assert jnp.allclose(T[n, m], F.gaspari_cohn(distance, 2.5), atol=1e-12)
    S = kl.localization_matrix(A, A, 2.5)
    assert jnp.allclose(jnp.diag(S), 1.0)
    assert jnp.allclose(S, rearrange(S, "n m -> m n"))


def test_localization_matrix_takes_a_great_circle_metric() -> None:
    lonlat = jnp.array([[0.0, 0.0], [10.0, 0.0], [90.0, 0.0]])
    metric = functools.partial(F.great_circle_distance, radius=kl.EARTH_RADIUS_KM)
    T = kl.localization_matrix(lonlat, lonlat, 3000.0, metric=metric)
    arc = kl.EARTH_RADIUS_KM * jnp.deg2rad(10.0)
    assert jnp.allclose(T[0, 1], F.gaspari_cohn(arc, 3000.0), atol=1e-12)
    assert float(T[0, 2]) == 0.0
    assert jnp.allclose(jnp.diag(T), 1.0)


def test_localization_matrix_differentiates_at_coincident_points() -> None:
    X = jr.normal(jr.key(0), (5, 2))

    def total(coords, c):
        return jnp.sum(kl.localization_matrix(coords, coords, c))

    grad_coords, grad_c = jax.grad(total, argnums=(0, 1))(X, jnp.array(2.0))
    assert jnp.all(jnp.isfinite(grad_coords))
    assert jnp.isfinite(grad_c)


def test_localization_matrix_runs_under_jit() -> None:
    X = jr.normal(jr.key(0), (5, 2))
    eager = kl.localization_matrix(X, X, 2.0)
    assert jnp.allclose(jax.jit(kl.localization_matrix)(X, X, 2.0), eager)


def test_localization_matrix_equals_the_gaussx_copy() -> None:
    theirs = getattr(gaussx_infer, "localization_matrix", None)
    if theirs is None:
        pytest.skip("this gaussx has no localization_matrix")
    A = jr.normal(jr.key(0), (7, 3))
    B = jr.normal(jr.key(1), (4, 3))
    assert jnp.allclose(
        kl.localization_matrix(A, B, 2.5), theirs(A, B, 2.5), rtol=0.0, atol=1e-12
    )

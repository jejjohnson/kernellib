"""Closed-form kernel means and initial errors of RBF and Matern (#321).

Each closed form is compared with SciPy's adaptive quadrature in float64, in
one and two dimensions with ARD lengthscales, and its gradients with central
differences. The Matérn antiderivatives are also checked symbolically.
"""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

import kernellib as kl
from kernellib._einx import rearrange
from kernellib._kernels._stationary import (
    _matern_double_ratio,
    _matern_first_moment,
    _matern_mean_ratio,
    _matern_second_moment,
)


_TOL = 1e-10
_NUS = [0.5, 1.5, 2.5]


def _quad(fn, lower, upper, *breaks):
    """Adaptive quadrature, split at each break inside [lower, upper]."""
    points = sorted({lower, upper, *(min(max(b, lower), upper) for b in breaks)})
    return sum(
        integrate.quad(fn, a, b, epsabs=1e-15, epsrel=1e-14, limit=200)[0]
        for a, b in itertools.pairwise(points)
    )


def _dblquad(fn, x_range, y_range):
    """Adaptive quadrature over a rectangle, fn(x, y)."""
    return integrate.dblquad(
        lambda y, x: fn(x, y), *x_range, *y_range, epsabs=1e-14, epsrel=1e-13
    )[0]


def _matern_profile(nu, ell, var, r):
    """The Matérn kernel as a function of the distance r, in NumPy."""
    a = math.sqrt(2 * nu) * abs(r) / ell
    poly = {0.5: 1.0, 1.5: 1.0 + a, 2.5: 1.0 + a + a * a / 3.0}[nu]
    return var * poly * math.exp(-a)


# --- the Matérn moments ---


@pytest.mark.parametrize("nu", _NUS)
def test_matern_moments_symbolic(nu):
    sympy = pytest.importorskip("sympy")
    s, t = sympy.symbols("s t", positive=True)
    poly = {0.5: 1, 1.5: 1 + s, 2.5: 1 + s + s**2 / 3}[nu]
    first = sympy.integrate(poly * sympy.exp(-s), (s, 0, t))
    second = sympy.integrate(s * poly * sympy.exp(-s), (s, 0, t))
    for value in (0.3, 1.0, 4.5):
        assert math.isclose(
            float(first.subs(t, value)),
            float(_matern_first_moment(nu, jnp.asarray(value))),
            rel_tol=1e-13,
        )
        assert math.isclose(
            float(second.subs(t, value)),
            float(_matern_second_moment(nu, jnp.asarray(value))),
            rel_tol=1e-13,
        )


# --- RBF against a Gaussian ---


def test_rbf_gaussian_1d():
    kernel = kl.RBF(lengthscale=0.7, variance=1.3)
    mean, std = 0.2, 0.6
    nodes = jnp.array([[-0.5], [0.1], [1.4]])
    got = kernel.gaussian_kernel_mean(jnp.array([mean]), jnp.array([[std**2]]), nodes)
    for value, node in zip(got, nodes[:, 0], strict=True):
        node = float(node)

        def fn(x, node=node):
            return (
                1.3
                * math.exp(-0.5 * (x - node) ** 2 / 0.49)
                * stats.norm.pdf(x, mean, std)
            )

        assert abs(float(value) - _quad(fn, mean - 12 * std, mean + 12 * std)) < _TOL
    # x − x′ ~ 𝒩(0, 2σ²)
    spread = math.sqrt(2) * std
    ref = _quad(
        lambda r: 1.3 * math.exp(-0.5 * r * r / 0.49) * stats.norm.pdf(r, 0, spread),
        -12 * spread,
        12 * spread,
    )
    got = kernel.gaussian_initial_error(jnp.array([mean]), jnp.array([[std**2]]))
    assert abs(float(got) - ref) < _TOL


@pytest.mark.slow
def test_rbf_gaussian_2d_ard():
    ell = np.array([0.7, 1.1])
    kernel = kl.RBF(lengthscale=jnp.asarray(ell), variance=0.8)
    mean = np.array([0.2, -0.1])
    cov = np.array([[0.3, 0.1], [0.1, 0.2]])
    density = stats.multivariate_normal(mean, cov)
    nodes = np.array([[0.1, -0.2], [0.9, 0.4]])
    got = kernel.gaussian_kernel_mean(jnp.asarray(mean), jnp.asarray(cov), nodes)
    box = [
        (m - 10 * math.sqrt(c), m + 10 * math.sqrt(c))
        for m, c in zip(mean, np.diag(cov), strict=True)
    ]
    for value, node in zip(got, nodes, strict=True):

        def fn(x, y, node=node):
            diff = (np.array([x, y]) - node) / ell
            return 0.8 * math.exp(-0.5 * diff @ diff) * density.pdf([x, y])

        assert abs(float(value) - _dblquad(fn, *box)) < _TOL
    # x − x′ ~ 𝒩(0, 2Σ)
    spread = stats.multivariate_normal(np.zeros(2), 2 * cov)
    wide = [(-10 * math.sqrt(2 * c), 10 * math.sqrt(2 * c)) for c in np.diag(cov)]

    def initial(x, y):
        diff = np.array([x, y]) / ell
        return 0.8 * math.exp(-0.5 * diff @ diff) * spread.pdf([x, y])

    got = kernel.gaussian_initial_error(jnp.asarray(mean), jnp.asarray(cov))
    assert abs(float(got) - _dblquad(initial, *wide)) < _TOL


# --- RBF on a box ---


def test_rbf_box_1d():
    kernel = kl.RBF(lengthscale=0.7, variance=1.3)
    lower, upper = -0.4, 1.3
    nodes = jnp.array([[-0.9], [0.1], [1.2]])
    got = kernel.box_kernel_mean(jnp.array([lower]), jnp.array([upper]), nodes)
    for value, node in zip(got, nodes[:, 0], strict=True):
        node = float(node)
        ref = _quad(
            lambda x, node=node: 1.3 * math.exp(-0.5 * (x - node) ** 2 / 0.49),
            lower,
            upper,
        )
        assert abs(float(value) - ref / (upper - lower)) < _TOL
    width = upper - lower
    ref = _dblquad(
        lambda x, y: 1.3 * math.exp(-0.5 * (x - y) ** 2 / 0.49) / width**2,
        (lower, upper),
        (lower, upper),
    )
    got = kernel.box_initial_error(jnp.array([lower]), jnp.array([upper]))
    assert abs(float(got) - ref) < _TOL


@pytest.mark.slow
def test_rbf_box_2d_ard():
    ell = np.array([0.7, 1.1])
    kernel = kl.RBF(lengthscale=jnp.asarray(ell), variance=0.8)
    lower, upper = np.array([-0.5, 0.0]), np.array([1.0, 0.8])
    volume = float(np.prod(upper - lower))
    nodes = np.array([[0.1, -0.2], [0.9, 0.4]])
    got = kernel.box_kernel_mean(jnp.asarray(lower), jnp.asarray(upper), nodes)
    ranges = list(zip(lower, upper, strict=True))
    for value, node in zip(got, nodes, strict=True):

        def fn(x, y, node=node):
            diff = (np.array([x, y]) - node) / ell
            return 0.8 * math.exp(-0.5 * diff @ diff)

        assert abs(float(value) - _dblquad(fn, *ranges) / volume) < _TOL
    # the double integral factorises over dimensions, each a 2-D integral
    ref = 0.8
    for d in range(2):
        width = upper[d] - lower[d]
        ref *= _dblquad(
            lambda x, y, d=d, width=width: (
                math.exp(-0.5 * (x - y) ** 2 / ell[d] ** 2) / width**2
            ),
            ranges[d],
            ranges[d],
        )
    got = kernel.box_initial_error(jnp.asarray(lower), jnp.asarray(upper))
    assert abs(float(got) - ref) < _TOL


# --- Matern on an interval ---


@pytest.mark.slow
@pytest.mark.parametrize("nu", _NUS)
def test_matern_box_1d(nu):
    ell, var = 0.7, 1.3
    kernel = kl.Matern(lengthscale=ell, variance=var, nu=nu)
    lower, upper = -0.4, 1.3
    # inside, on the edge and outside the interval
    nodes = jnp.array([[-0.9], [-0.4], [0.1], [1.2], [2.0]])
    got = kernel.box_kernel_mean(jnp.array([lower]), jnp.array([upper]), nodes)
    for value, node in zip(got, nodes[:, 0], strict=True):
        node = float(node)
        ref = _quad(
            lambda x, node=node: _matern_profile(nu, ell, var, x - node),
            lower,
            upper,
            node,
        )
        assert abs(float(value) - ref / (upper - lower)) < _TOL
    # x − x′ has the triangular density (w − |r|)/w² on [−w, w]
    width = upper - lower
    ref = _quad(
        lambda r: _matern_profile(nu, ell, var, r) * (width - abs(r)) / width**2,
        -width,
        width,
        0.0,
    )
    got = kernel.box_initial_error(jnp.array([lower]), jnp.array([upper]))
    assert abs(float(got) - ref) < _TOL


def test_matern_box_is_one_dimensional():
    kernel = kl.Matern()
    with pytest.raises(NotImplementedError, match="one dimension"):
        kernel.box_kernel_mean(jnp.zeros(2), jnp.ones(2), jnp.zeros((1, 2)))
    with pytest.raises(NotImplementedError, match="one dimension"):
        kernel.box_initial_error(jnp.zeros(2), jnp.ones(2))
    assert not hasattr(kernel, "gaussian_kernel_mean")


def test_box_corners_checked():
    with pytest.raises(ValueError, match="lower and upper"):
        kl.RBF().box_kernel_mean(jnp.zeros(2), jnp.ones(3), jnp.zeros((1, 2)))
    with pytest.raises(ValueError, match="lower and upper"):
        kl.Matern().box_initial_error(jnp.zeros(1), jnp.ones(2))


# --- gradients ---


def _methods(kernel_cls, nu=None):
    """Each closed form as a scalar function of (lengthscale, variance)."""
    extra = {} if nu is None else {"nu": nu}
    mean, cov = jnp.array([0.2]), jnp.array([[0.36]])
    lower, upper = jnp.array([-0.4]), jnp.array([1.3])
    nodes = jnp.array([[-0.9], [0.1], [1.2]])

    def build(params):
        return kernel_cls(lengthscale=params[0], variance=params[1], **extra)

    fns = {
        "box_kernel_mean": lambda p: jnp.sum(
            build(p).box_kernel_mean(lower, upper, nodes)
        ),
        "box_initial_error": lambda p: build(p).box_initial_error(lower, upper),
    }
    if kernel_cls is kl.RBF:
        fns["gaussian_kernel_mean"] = lambda p: jnp.sum(
            build(p).gaussian_kernel_mean(mean, cov, nodes)
        )
        fns["gaussian_initial_error"] = lambda p: build(p).gaussian_initial_error(
            mean, cov
        )
    return fns


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kernel_cls", "nu"),
    [(kl.RBF, None), *[(kl.Matern, nu) for nu in _NUS]],
    ids=["rbf", "matern12", "matern32", "matern52"],
)
def test_gradients_match_finite_differences(kernel_cls, nu):
    params = jnp.array([0.7, 1.3])
    step = 1e-6
    for name, fn in _methods(kernel_cls, nu).items():
        grad = jax.grad(fn)(params)
        for index in range(2):
            shift = step * jnp.eye(2)[index]
            fd = (fn(params + shift) - fn(params - shift)) / (2 * step)
            assert jnp.allclose(grad[index], fd, rtol=1e-6, atol=1e-9), name


# --- numerical edges (review of #322) ---


@pytest.mark.parametrize(
    "kernel",
    [kl.RBF(lengthscale=1e8), *(kl.Matern(lengthscale=1e8, nu=nu) for nu in _NUS)],
    ids=["rbf", "matern12", "matern32", "matern52"],
)
def test_huge_lengthscale_is_the_constant_kernel(kernel):
    """ℓ → ∞ makes k constant, so both integrals tend to σ² = 1."""
    lower, upper = jnp.zeros(1), jnp.ones(1)
    initial = kernel.box_initial_error(lower, upper)
    means = kernel.box_kernel_mean(lower, upper, jnp.array([[0.0], [0.4], [3.0]]))
    assert 0.0 < float(initial) <= 1.0
    assert jnp.allclose(initial, 1.0, atol=1e-12)
    assert jnp.allclose(means, 1.0, atol=1e-7)


@pytest.mark.parametrize("nu", _NUS)
def test_matern_node_gradient_at_an_endpoint(nu):
    """dz/dx at x = l is (k(0) − k(u − l)) / w: G′(0) = 1, not 0."""
    ell = 0.8
    kernel = kl.Matern(lengthscale=ell, nu=nu)
    lower, upper = jnp.zeros(1), jnp.ones(1)

    def mean_at(x):
        return kernel.box_kernel_mean(lower, upper, rearrange(x, " -> 1 1"))[0]

    expected = 1.0 - _matern_profile(nu, ell, 1.0, 1.0)
    assert jnp.allclose(jax.grad(mean_at)(jnp.asarray(0.0)), expected, rtol=1e-12)
    assert jnp.allclose(jax.grad(mean_at)(jnp.asarray(1.0)), -expected, rtol=1e-12)


@pytest.mark.parametrize("nu", _NUS)
def test_matern_series_meets_exact_form(nu):
    """The Taylor branch and the exact branch agree where they switch, x = 1."""
    below, above = jnp.asarray(1.0 - 1e-12), jnp.asarray(1.0)
    for ratio in (_matern_mean_ratio, _matern_double_ratio):
        assert jnp.allclose(ratio(nu, below), ratio(nu, above), rtol=1e-11)


@pytest.mark.slow
@pytest.mark.parametrize("nu", _NUS)
def test_matern_box_series_regime(nu):
    """A lengthscale long against the interval takes the series branch."""
    ell, var = 3.0, 1.3
    kernel = kl.Matern(lengthscale=ell, variance=var, nu=nu)
    lower, upper = -0.1, 0.2
    nodes = jnp.array([[-0.05], [0.15], [0.4]])
    got = kernel.box_kernel_mean(jnp.array([lower]), jnp.array([upper]), nodes)
    for value, node in zip(got, nodes[:, 0], strict=True):
        node = float(node)
        ref = _quad(
            lambda x, node=node: _matern_profile(nu, ell, var, x - node),
            lower,
            upper,
            node,
        )
        assert abs(float(value) - ref / (upper - lower)) < _TOL
    width = upper - lower
    ref = _quad(
        lambda r: _matern_profile(nu, ell, var, r) * (width - abs(r)) / width**2,
        -width,
        width,
        0.0,
    )
    got = kernel.box_initial_error(jnp.array([lower]), jnp.array([upper]))
    assert abs(float(got) - ref) < _TOL


@pytest.mark.parametrize("nu", _NUS)
def test_float32_stays_float32(nu):
    """Under x64, float32 parameters and inputs give float32 results."""
    f32 = jnp.float32
    lower, upper = jnp.array([-0.1], f32), jnp.array([0.2], f32)
    nodes = jnp.array([[-0.05], [0.15], [0.4]], f32)
    matern = kl.Matern(lengthscale=f32(3.0), variance=f32(1.3), nu=nu)
    assert matern.box_kernel_mean(lower, upper, nodes).dtype == f32
    assert matern.box_initial_error(lower, upper).dtype == f32
    rbf = kl.RBF(lengthscale=f32(0.7), variance=f32(1.3))
    assert rbf.box_kernel_mean(lower, upper, nodes).dtype == f32
    assert rbf.box_initial_error(lower, upper).dtype == f32

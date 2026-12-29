"""Every public kernel is a covariance where it says so, and its gradients are right."""

from __future__ import annotations

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jax.test_util import check_grads
from kernel_cases import CASES, random_box, smallest_eigenvalue

import kernellib as kl


SPREADS = (0.3, 1.0, 3.0)
NUM_POINTS = 80
# over 5 s on a CI runner, mostly compilation; they run at the merge
SLOW_GRAMS = {"JunStein", "DerivativeIndexed"}
SLOW_GRADIENTS = {"JunStein", "DerivativeIndexed", "PaciorekSchervish"}


def slow_if(slow):
    return pytest.mark.slow if slow else ()


def test_every_public_kernel_has_a_case():
    classes = {
        name
        for name in kl.__all__
        if inspect.isclass(cls := getattr(kl, name))
        and issubclass(cls, kl.AbstractKernel)
        and not inspect.isabstract(cls)
    }
    missing = sorted(classes - set(CASES))
    assert not missing, (
        f"Add a KernelCase to CASES in tests/kernel_cases.py for {missing}: how to "
        "build it, its inputs, and max_dim if it is valid up to some dimension only."
    )


@pytest.mark.parametrize(
    ("name", "num_dims"),
    [
        pytest.param(name, d, marks=slow_if(name in SLOW_GRAMS and d > 1))
        for name, case in CASES.items()
        for d in case.dims
        if case.is_psd and (case.max_dim is None or d <= case.max_dim)
    ],
)
def test_no_negative_eigenvalue(name, num_dims):
    case = CASES[name]
    kernel = case.make(num_dims)
    for i, spread in enumerate(SPREADS):
        X = case.inputs(jr.key(i), NUM_POINTS, num_dims, spread)
        smallest, tolerance = smallest_eigenvalue(kernel(X, X))
        assert smallest >= -tolerance, (spread, smallest)


@pytest.mark.parametrize(
    "name", [n for n, case in CASES.items() if case.max_dim is not None]
)
def test_the_stated_limit_is_real(name):
    case = CASES[name]
    d = case.max_dim + 1
    X = case.inputs(jr.key(0), NUM_POINTS, d, 3.0)
    try:
        gram = case.make(d)(X, X)
    except ValueError as error:
        assert f"D <= {case.max_dim}" in str(error)
        return
    smallest, tolerance = smallest_eigenvalue(gram)
    assert smallest < -1e3 * tolerance


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=slow_if(name in SLOW_GRADIENTS))
        for name, case in CASES.items()
        if case.gradients != "none"
    ],
)
def test_gradients_match_finite_differences(name):
    case = CASES[name]
    d = min(case.dims[-1], 3)
    kernel = case.make(d)
    # apart, so that no kernel is at a kink; coincident points have their own tests
    X1 = case.inputs(jr.key(3), 6, d, 1.0)[:3]
    X2 = case.inputs(jr.key(4), 6, d, 1.0)[-3:]
    weights = jr.normal(jr.key(5), (X1.shape[0], X2.shape[0]))
    params, static = eqx.partition(kernel, eqx.is_inexact_array)

    def loss(params, X1, X2):
        return jnp.sum(weights * eqx.combine(params, static)(X1, X2))

    # central differences of step h are off by h² f‴/6 + eps f/h: 1e-9 here
    check = {"order": 1, "modes": ["rev"], "atol": 1e-6, "rtol": 1e-6, "eps": 1e-5}
    if case.gradients == "all":
        check_grads(loss, (params, X1, X2), **check)
    else:
        check_grads(lambda p: loss(p, X1, X2), (params,), **check)


def test_the_check_finds_a_wrong_power_in_a_gibbs_kernel():
    # the power 1/2 instead of D/2 is right in one dimension only
    def lengthscale(x):
        return 0.1 + 2.0 * (x[0] > 1.5)

    def wrong(x, y):
        a, b = lengthscale(x), lengthscale(y)
        s = a**2 + b**2
        return jnp.sqrt(2 * a * b / s) * jnp.exp(-jnp.sum((x - y) ** 2) / s)

    X = random_box(jr.key(0), NUM_POINTS, 3, 3.0)
    gram = jax.vmap(lambda x: jax.vmap(lambda y: wrong(x, y))(X))(X)
    smallest, tolerance = smallest_eigenvalue(gram)
    assert smallest < -1e3 * tolerance
    right = kl.Gibbs(lengthscale)(X, X)
    smallest, tolerance = smallest_eigenvalue(right)
    assert smallest >= -tolerance

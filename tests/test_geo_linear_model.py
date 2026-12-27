"""`LinearModelKernel`: its special cases (still, drifting, a single wave), the
state-space model written out densely, equal memories, long time axes, slopes in
space and gradients through the constructors."""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import kernellib as kl
from kernellib._einx import einsum, rearrange, reduce


# half of the wavenumbers of a box of 2π, up to 3
_ALL = [(a, b) for a in range(-3, 4) for b in range(-3, 4)]
WAVES = jnp.asarray([k for k in _ALL if k[1] > 0 or (k[1] == 0 and k[0] > 0)], float)
SPECTRUM = jnp.exp(-0.3 * reduce(WAVES**2, "wave d -> wave", "sum"))
MEMORY = 6.0


def _points(n, key=0, days=9.0):
    unit = jax.random.uniform(jax.random.key(key), (n, 3))
    return unit * jnp.array([4.0, 5.0, days])


def _adjoint(a):
    return jnp.conj(rearrange(a, "... i j -> ... j i"))


def _unit(step):
    """Each matrix over its largest singular value."""
    size = jax.vmap(lambda a: jnp.linalg.norm(a, ord=2))(step)
    return einx.divide("wave a b, wave -> wave a b", step, size)


def _random_model(key=0, size=2):
    """A step that forgets and pushes, complex and different for each wave."""
    keys = jax.random.split(jax.random.key(key), 6)
    shape = (len(WAVES), size, size)
    parts = [jax.random.normal(k, shape) for k in keys]
    step = parts[0] + 1j * parts[1]
    step = 0.9 * _unit(step)
    halves = (parts[2] + 1j * parts[3], parts[4] + 1j * parts[5])
    push, start = (a @ _adjoint(a) for a in halves)
    return step, push, start


def _dense(step, push, start, X1, X2, i, j):
    """The covariance at whole steps, from x_{t+1} = F x_t + η written out."""
    F, Q, P = (np.asarray(a) for a in (step, push, start))
    last = int(max(X1[:, 2].max(), X2[:, 2].max()))
    each = [P]
    for _ in range(last):
        each.append(F @ np.asarray(each[-1] @ _adjoint(F)) + Q)
    out = np.zeros((len(X1), len(X2)))
    for a, x in enumerate(np.asarray(X1)):
        for b, y in enumerate(np.asarray(X2)):
            t, s = int(x[2]), int(y[2])
            if t >= s:
                cov = np.linalg.matrix_power(F, t - s) @ each[s]
            else:
                cov = np.linalg.matrix_power(F, s - t) @ each[t]
                cov = np.asarray(_adjoint(cov))
            wave = np.exp(1j * np.asarray(WAVES) @ (x[:2] - y[:2]))
            out[a, b] = np.sum(np.asarray(SPECTRUM) * cov[:, i, j] * wave).real
    return out


def _alone(numbers):
    """One number per wave as a matrix of one part."""
    return rearrange(numbers, "wave -> wave 1 1")


@eqx.filter_jit
def _gram(k, X1, X2):
    """k(X1, X2), which compiles faster than one operation at a time."""
    return k(X1, X2)


def _pairs(k, X1, X2):
    return jax.vmap(lambda x: jax.vmap(lambda y: k.pairwise(x, y))(X2))(X1)


def _whole_days(n, key=0):
    X = _points(n, key)
    return X.at[:, 2].set(jnp.floor(X[:, 2]))


# -- special cases ------------------------------------------------------------


@pytest.mark.parametrize("velocity", [(0.0, 0.0), (0.7, -0.3)])
def test_one_speed_for_all_waves_is_advected_with_a_memory(velocity):
    # under half a turn a day for every wave, so that a daily step can hold it
    v = jnp.array(velocity)
    Z1, Z2 = _points(7), _points(5, key=1)
    k = kl.LinearModelKernel.from_rates(WAVES, -1 / MEMORY - 1j * WAVES @ v, SPECTRUM)
    # the periodic kernel of the spectrum, carried by v
    lag = einx.subtract("n1 d, n2 d -> n1 n2 d", Z1, Z2)
    moved = lag[..., :2] - v * lag[..., 2:]
    space = jnp.cos(einsum(moved, WAVES, "n1 n2 d, wave d -> n1 n2 wave")) @ SPECTRUM
    expected = space * jnp.exp(-jnp.abs(lag[..., 2]) / MEMORY)
    assert jnp.allclose(k(Z1, Z2), expected, atol=1e-12)
    # the same from a daily step
    step = jnp.exp(-1 / MEMORY - 1j * WAVES @ v)
    push = 1.0 - jnp.abs(step) ** 2
    stepped = kl.LinearModelKernel.from_step(
        WAVES, _alone(step), _alone(push), SPECTRUM
    )
    assert jnp.allclose(stepped(Z1, Z2), expected, atol=1e-12)


def test_it_agrees_with_advected():
    """One wave under `Cosine` moves as `Advected` moves it."""
    wave, v = jnp.array([[1.2]]), jnp.array([0.4])
    k = kl.LinearModelKernel.from_rates(wave, -1 / MEMORY - 1j * wave @ v, [0.8])
    cosine = 0.8 * kl.Cosine(period=2 * jnp.pi / 1.2)
    memory = kl.Matern(nu=0.5, lengthscale=MEMORY).select((1,))
    Z = _points(8)[:, 1:]
    expected = cosine(Z @ jnp.array([[1.0], [-0.4]]), Z @ jnp.array([[1.0], [-0.4]]))
    assert jnp.allclose(k(Z, Z), expected * memory(Z, Z), atol=1e-12)


def test_a_wave_moves_at_its_phase_speed():
    wave = jnp.array([[0.6, 0.8]])  # |κ| = 1
    k = kl.LinearModelKernel.from_rates(wave, -1j * jnp.array([0.3]), [2.0])
    here = jnp.array([1.0, 2.0, 5.0])
    crest = here + jnp.array([0.6 * 0.3, 0.8 * 0.3, 1.0]) * 4.0
    assert jnp.allclose(k.pairwise(here, crest), 2.0)
    assert jnp.allclose(k.pairwise(crest, here), 2.0)


# -- the model written out ----------------------------------------------------


@pytest.mark.parametrize("parts", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_it_is_the_state_space_model_written_out(parts):
    step, push, start = _random_model()
    X1, X2 = _whole_days(9), _whole_days(8, key=1)
    k = kl.LinearModelKernel.from_step(
        WAVES, step, push, SPECTRUM, start=start, parts=parts
    )
    expected = _dense(step, push, start, X1, X2, *parts)
    assert jnp.allclose(_gram(k, X1, X2), expected, rtol=1e-10, atol=1e-10)
    assert not k.is_stationary
    assert k.is_psd == (parts[0] == parts[1])


def test_pair_by_pair_it_is_the_same():
    step, push, start = _random_model()
    X1, X2 = _whole_days(9), _whole_days(8, key=1)
    k = kl.LinearModelKernel.from_step(
        WAVES, step, push, SPECTRUM, start=start, parts=(0, 1)
    )
    assert jnp.allclose(_pairs(k, X1, X2), k(X1, X2), rtol=1e-10, atol=1e-10)


def test_without_pushes_the_start_alone_is_carried():
    step, push, start = _random_model()
    step = _unit(step)
    X = _whole_days(8)
    k = kl.LinearModelKernel.from_step(WAVES, step, None, SPECTRUM, start=start)
    expected = _dense(step, 0.0 * push, start, X, X, 0, 0)
    assert jnp.allclose(k(X, X), expected, atol=1e-10)


def test_a_turn_that_never_fades_needs_a_start():
    X = _whole_days(8)
    turn = jnp.exp(1j * _alone(WAVES[:, 0]))
    still = jnp.ones_like(turn)
    k = kl.LinearModelKernel.from_step(WAVES, turn, None, SPECTRUM, start=still)
    assert jnp.allclose(k.diag(X), jnp.sum(SPECTRUM))
    with pytest.raises(Exception, match="sustain no covariance"):
        kl.LinearModelKernel.from_step(WAVES, turn, still, SPECTRUM)


def test_parts_that_never_forget_together_are_refused():
    """Four parts whose mean keeps its size, though each entry of Fⁿ falls to 1/4."""
    step = jnp.stack([0.5 * jnp.eye(4) + jnp.full((4, 4), 0.125)])
    with pytest.raises(Exception, match="sustain no covariance"):
        kl.LinearModelKernel.from_step(
            WAVES[:1], step, jnp.stack([jnp.eye(4)]), SPECTRUM[:1]
        )


def _pushed(memory, other):
    """A field and a push that lasts, which the field adds up."""
    keep, lasts = jnp.exp(-1 / memory), jnp.exp(-1 / other)
    step = jnp.array([[keep, 1.0], [0.0, lasts]])
    push = jnp.diag(jnp.array([0.0, 1.0]))
    shape = (len(WAVES), 2, 2)
    return jnp.broadcast_to(step, shape), jnp.broadcast_to(push, shape)


@pytest.mark.parametrize(
    ("memory", "other", "digits"),
    [
        (8.79, 8.82, 1e-10),
        # equal, where the kernel is the mean of two that have the memories apart
        (8.8, 8.8, 1e-7),
        (8.8, 8.8 + 1e-6, 1e-7),
    ],
)
def test_two_parts_that_forget_alike(memory, other, digits):
    step, push = _pushed(memory, other)
    X = _whole_days(40).at[:, 2].multiply(4.0)
    k = kl.LinearModelKernel.from_step(WAVES, step, push, SPECTRUM)
    # what the pushes sustain, by adding up a thousand days
    daily, pushed = np.asarray(step[0]), np.asarray(push[0])
    onward = np.asarray(_adjoint(step[0])).real
    sustained = pushed
    for _ in range(1000):
        sustained = daily @ sustained @ onward + pushed
    start = jnp.broadcast_to(sustained, step.shape)
    expected = _dense(step, push, start, X, X, 0, 0)
    size = expected[0, 0]
    gram = _gram(k, X, X)
    assert jnp.allclose(gram, expected, rtol=0, atol=digits * size)
    assert jnp.allclose(gram, _adjoint(gram), rtol=0, atol=1e-10 * size)
    assert jnp.linalg.eigvalsh(gram).min() > -digits * len(X) * size
    # a start of the same size changes nothing
    begun = kl.LinearModelKernel.from_step(WAVES, step, push, SPECTRUM, start=start)
    assert jnp.allclose(_gram(begun, X, X), expected, rtol=0, atol=digits * size)


# -- contracts ----------------------------------------------------------------


def _turning(degrees):
    """A state that turns by an angle per day, pushed in its second part."""
    a = jnp.deg2rad(degrees)
    turn = jnp.array([[jnp.cos(a), -jnp.sin(a)], [jnp.sin(a), jnp.cos(a)]])
    shape = (len(WAVES), 2, 2)
    push = jnp.diag(jnp.array([0.0, 1.0]))
    return jnp.broadcast_to(0.9 * turn, shape), jnp.broadcast_to(push, shape)


def test_it_warns_where_the_half_days_are_no_covariance():
    hours = jnp.zeros((60, 3)).at[:, 2].set(0.5 * jnp.arange(60))
    with pytest.warns(UserWarning, match="between whole steps"):
        k = kl.LinearModelKernel.from_step(WAVES, *_turning(140.0), SPECTRUM)
    assert jnp.linalg.eigvalsh(k(hours, hours)).min() < -0.01 * k.diag(hours)[0]
    whole = hours[::2]
    assert jnp.linalg.eigvalsh(k(whole, whole)).min() > 0.0


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("model", [_turning(45.0), _pushed(8.79, 8.82), _pushed(25, 5)])
def test_a_slow_model_is_a_covariance_at_any_time(model):
    k = kl.LinearModelKernel.from_step(WAVES, *model, SPECTRUM)
    times = jnp.sort(jax.random.uniform(jax.random.key(3), (60,), maxval=30.0))
    X = jnp.zeros((60, 3)).at[:, 2].set(times)
    assert jnp.linalg.eigvalsh(k(X, X)).min() > -1e-10 * k.diag(X)[0]


@pytest.mark.parametrize("compiled", [False, True])
def test_single_precision_stays_single_and_keeps_three_digits(compiled):
    step, push = _pushed(8.8, 8.8)
    X = _points(20, days=60.0)
    build = kl.LinearModelKernel.from_step
    exact = _gram(eqx.filter_jit(build)(WAVES, step, push, SPECTRUM), X, X)
    given = [a.astype(jnp.float32) for a in (WAVES, step, push, SPECTRUM)]
    k = (eqx.filter_jit(build) if compiled else build)(*given)
    gram = _gram(k, X.astype(jnp.float32), X.astype(jnp.float32))
    assert k.rates.dtype == jnp.complex64
    assert gram.dtype == jnp.float32
    assert jnp.allclose(gram, exact, rtol=0, atol=2e-3 * exact[0, 0])


def test_it_has_no_slope_in_time():
    k = kl.LinearModelKernel.from_rates(WAVES, 0.0 * SPECTRUM - 0.1, SPECTRUM)
    with pytest.raises(ValueError, match="no derivative along column 2"):
        kl.Derivative(k, dx=2, dy=2)
    # nor has anything built from it, under the number that the column has there
    for composite, column in (
        (2.0 * k, 2),
        (kl.RBF() + k, 2),
        (kl.RBF() * k, 2),
        (kl.Modulated(k, amplitude=lambda x: 1.0 + x[0] ** 2), 2),
        (k.select((1, 2, 0)), 0),
    ):
        with pytest.raises(ValueError, match=f"no derivative along column {column}"):
            kl.Derivative(composite, dx=column, dy=column)
        # a slope in space is fine
        kl.Derivative(composite, dx=1, dy=1)
    with pytest.raises(ValueError, match="no derivative along column 2"):
        kl.CurlFree(k)
    # a column counted from the end has no fixed number
    with pytest.raises(ValueError, match="column -1, which counts from the end"):
        kl.Derivative(k.select((0, 1, -1)), dx=2, dy=2)


def test_a_change_of_inputs_hides_which_column_is_time():
    k = kl.LinearModelKernel.from_rates(WAVES, 0.0 * SPECTRUM - 0.1, SPECTRUM)
    with pytest.raises(ValueError, match="before the inputs change"):
        kl.Derivative(k.transform(lambda x: x[::-1]), dx=2, dy=2)
    with pytest.raises(ValueError, match="before the inputs change"):
        kl.Derivative(k.periodic(3.0), dx=0, dy=0)
    on_sphere = kl.LinearModelKernel.from_rates([[1.0, 0.0]], [-0.1], [1.0])
    with pytest.raises(ValueError, match="before the inputs change"):
        kl.Derivative(kl.Chordal(on_sphere, degrees=False), dx=1, dy=1)
    # a shift or a stretch leaves every column in its place
    kl.Derivative(k.stretch(2.0), dx=0, dy=0)
    with pytest.raises(ValueError, match="no derivative along column 2"):
        kl.Derivative(k.stretch(2.0), dx=2, dy=2)
    # and a smooth kernel may be warped at will
    kl.Derivative(kl.RBF().transform(lambda x: x[::-1]), dx=0, dy=0)


@pytest.mark.parametrize("scale", [None, 2.0])
def test_a_row_cannot_ask_for_the_slope_in_time(scale):
    k = kl.LinearModelKernel.from_rates(WAVES, 0.0 * SPECTRUM - 0.1, SPECTRUM)
    joint = kl.DerivativeIndexed(k if scale is None else scale * k)
    X = _points(3)
    allowed = kl.derivative_inputs(X, dims=(0,))
    asked = kl.derivative_inputs(X, dims=(2,))
    for rows in ((asked, allowed), (allowed, asked)):
        with pytest.raises(eqx.EquinoxRuntimeError, match="along column 2"):
            eqx.filter_jit(joint)(*rows)


@pytest.mark.parametrize("forgets", [1e-8, 1e-5])
def test_equal_memories_of_a_million_steps(forgets):
    """Moving them apart must not make the model grow."""
    shape = (len(WAVES), 2, 2)
    step = jnp.broadcast_to((1.0 - forgets) * jnp.eye(2), shape)
    push = jnp.broadcast_to(jnp.eye(2), shape)
    k = kl.LinearModelKernel.from_step(WAVES, step, push, SPECTRUM)
    assert jnp.real(k.rates).max() < 0.0
    X = jnp.zeros((3, 3)).at[:, 2].set(jnp.array([0.0, 1.0, 5.0]) / (10 * forgets))
    lag = jnp.abs(einx.subtract("a, b -> a b", X[:, 2], X[:, 2]))
    expected = jnp.exp(lag * jnp.log1p(-forgets))
    assert jnp.allclose(k(X, X) / k.diag(X)[0], expected, atol=1e-5)


def test_a_gradient_does_not_keep_every_wave_of_every_pair():
    X = _points(200)

    def total(memory):
        k = kl.LinearModelKernel.from_rates(
            WAVES, 0.0 * SPECTRUM - 1 / memory, SPECTRUM
        )
        return jnp.sum(k.gram(X) ** 2)

    compiled = jax.jit(jax.grad(total)).lower(MEMORY).compile()
    every_pair = 16 * len(X) ** 2 * len(WAVES)  # bytes, one complex number for each
    assert compiled.memory_analysis().temp_size_in_bytes < every_pair


def test_the_gradient_in_the_pushes_alone():
    """The step is not traced then, so the constructor sees it but not the weights."""
    step, push = _pushed(9.0, 4.0)
    X = _points(8)

    def total(sizes):
        k = kl.LinearModelKernel.from_step(
            WAVES, step, sizes[0] * push, sizes[1] * SPECTRUM
        )
        return jnp.sum(k(X, X))

    # the covariance is linear in each of the two
    gradient = jax.grad(total)(jnp.array([2.0, 3.0]))
    whole = total(jnp.array([2.0, 3.0]))
    assert jnp.allclose(gradient, whole / jnp.array([2.0, 3.0]))


@pytest.mark.filterwarnings("ignore:.*between whole steps")
@pytest.mark.parametrize("begins", [False, True])
def test_symmetric_psd_and_its_diagonal(begins):
    step, push, start = _random_model()
    # a model that changes this much in a day is a covariance at whole days alone
    X = _whole_days(30)
    k = kl.LinearModelKernel.from_step(
        WAVES, step, push, SPECTRUM, start=start if begins else None
    )
    gram = _gram(k, X, X)
    assert k.is_pointwise
    assert jnp.allclose(gram, _adjoint(gram), atol=1e-10)
    assert jnp.linalg.eigvalsh(gram).min() > -1e-10 * jnp.trace(gram)
    assert jnp.allclose(k.diag(X), jnp.diag(gram))
    assert k(X[:0], X).shape == (0, 30)


def test_a_span_of_many_memories_neither_overflows_nor_breaks_the_gradient():
    rates = jnp.full(len(WAVES), -1.0 + 0.3j)
    X = _points(6).at[:, 2].set(jnp.array([0.0, 0.5, 1.0, 5e3, 5e3 + 0.5, 1e4]))

    def total(scale):
        k = kl.LinearModelKernel.from_rates(WAVES, scale * rates, SPECTRUM)
        return jnp.sum(k(X, X) ** 2)

    k = kl.LinearModelKernel.from_rates(WAVES, rates, SPECTRUM)
    assert jnp.allclose(k(X, X), _pairs(k, X, X), atol=1e-12)
    assert k(X, X)[0, 5] == 0.0
    slope = jax.grad(total)(1.0)
    finite = (total(1.0 + 1e-5) - total(1.0 - 1e-5)) / 2e-5
    assert jnp.allclose(slope, finite, rtol=1e-6)


@pytest.mark.parametrize("model", ["rates", "step", "start"])
def test_slopes_in_space_match_finite_differences(model):
    step, push, start = _random_model()
    k = {
        "rates": lambda: kl.LinearModelKernel.from_rates(
            WAVES, -1 / MEMORY - 1j * WAVES[:, 0], SPECTRUM
        ),
        "step": lambda: kl.LinearModelKernel.from_step(WAVES, step, push, SPECTRUM),
        "start": lambda: kl.LinearModelKernel.from_step(
            WAVES, step, push, SPECTRUM, start=start
        ),
    }[model]()
    x, y = _points(2)
    h, east, north = 1e-4, jnp.array([1.0, 0, 0]), jnp.array([0, 1.0, 0])

    def moved(a, b):
        return k.pairwise(x + a * h * east, y + b * h * north)

    slopes = eqx.filter_jit(kl.Derivative(k, dx=0, dy=1).pairwise)(x, y)
    finite = moved(1, 1) - moved(1, -1) - moved(-1, 1) + moved(-1, -1)
    assert jnp.allclose(slopes, finite / (4 * h**2), rtol=1e-5)


def test_a_field_and_its_slopes_in_one_covariance():
    k = kl.LinearModelKernel.from_rates(WAVES, -1 / MEMORY - 1j * WAVES[:, 0], SPECTRUM)
    X = _points(4)
    rows = kl.derivative_inputs(X, dims=(0, 1))
    gram = eqx.filter_jit(kl.DerivativeIndexed(k))(rows, rows)
    assert jnp.allclose(gram[:4, :4], k(X, X))
    # the variance of ∂f/∂x is ∑ σ² κ_x²
    assert jnp.allclose(gram[4, 4], jnp.sum(SPECTRUM * WAVES[:, 0] ** 2))
    assert jnp.linalg.eigvalsh(gram).min() > -1e-9


# the memories apart and equal: the gradient must cross the point where they meet
@pytest.mark.parametrize("other", [3.0, 8.0])
def test_the_gradient_through_the_constructors(other):
    X = _points(8)

    def by_step(theta):
        memory, speed, size = theta
        step, push = _pushed(memory, other)
        turn = jnp.exp(-1j * speed * _alone(WAVES[:, 0]))
        k = kl.LinearModelKernel.from_step(WAVES, step * turn, push, size * SPECTRUM)
        return jnp.sum(k(X, X) ** 2)

    def by_rates(theta):
        memory, speed, size = theta
        rates = -1 / memory - 1j * speed * WAVES[:, 0]
        k = kl.LinearModelKernel.from_rates(WAVES, rates, size * SPECTRUM)
        return jnp.sum(k(X, X) ** 2)

    theta = jnp.array([8.0, 0.2, 0.7])
    for loss in (by_step, by_rates):
        loss = jax.jit(loss)
        slope = jax.jit(jax.grad(loss))(theta)
        finite = [
            (loss(theta + 1e-3 * e) - loss(theta - 1e-3 * e)) / 2e-3 for e in jnp.eye(3)
        ]
        # equal memories leave the gradient six digits of its largest entry
        assert jnp.allclose(
            slope, jnp.array(finite), rtol=1e-4, atol=1e-5 * jnp.abs(slope).max()
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"step": jnp.ones((3, 2, 2))}, "one square matrix per wave"),
        ({"push": None}, "the pushes, the start"),
        ({"push": jnp.ones((len(WAVES), 1, 1))}, "push must have the shape"),
        ({"parts": (0, 2)}, "are not among"),
    ],
)
def test_it_refuses_shapes_that_disagree(change, match):
    step, push, _ = _random_model()
    given = {"waves": WAVES, "step": step, "push": push, "weights": SPECTRUM}
    with pytest.raises(ValueError, match=match):
        kl.LinearModelKernel.from_step(**{**given, **change})


def test_it_refuses_the_wrong_columns_and_rates():
    k = kl.LinearModelKernel.from_rates(WAVES, 0.0 * SPECTRUM, SPECTRUM)
    with pytest.raises(ValueError, match="expects"):
        k(jnp.zeros((2, 2)), jnp.zeros((2, 2)))
    with pytest.raises(ValueError, match="one value per wave"):
        kl.LinearModelKernel.from_rates(WAVES, SPECTRUM[:2], SPECTRUM)

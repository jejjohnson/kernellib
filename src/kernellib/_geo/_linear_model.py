r"""The covariance of a field that a linear model steps and random pushes sustain.

Inputs are space-time points stored as ``(N, D + 1)`` arrays
``[space (D) | time (1)]``, as for `Advected`. Each wavenumber $\kappa$ has a
state of a few parts (the layers of an ocean, or a field and the push that
lasts), with its own small step matrix $F(\kappa)$. A drift, waves with a
dispersion relation and a linearised layered model differ in $F$ alone, so one
kernel covers them.
"""

from __future__ import annotations

import warnings
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Complex, Float, Inexact

from kernellib._einx import einsum, rearrange, reduce
from kernellib._kernels._base import AbstractPointwiseKernel


__all__ = ["LinearModelKernel"]

#: Doublings of the sum of F^n Σ_η (F^n)ᴴ: 2⁴⁰ steps, past any memory in use.
_DOUBLINGS = 40


class LinearModelKernel(AbstractPointwiseKernel):
    r"""The covariance that a linear model and random pushes give a field.

    Per wavenumber $\kappa$ the state follows
    $x_{t + \Delta} = F(\kappa)\, x_t + \eta_t$, with pushes
    $\eta_t \sim \mathcal{N}(0, \Sigma_\eta(\kappa))$ that are independent
    from step to step. They sustain the covariance
    $\Sigma_\infty = F \Sigma_\infty F^{\mathsf H} + \Sigma_\eta$, and for
    $t \ge t'$ the parts $i$ and $j$ of the state covary as

    $$
    k\bigl((s, t), (s', t')\bigr) = \operatorname{Re} \sum_\kappa w_\kappa
    \bigl[ F^{(t - t') / \Delta} \Sigma_\infty
    + F^{t / \Delta} (\Sigma_1 - \Sigma_\infty) (F^{t' / \Delta})^{\mathsf H}
    \bigr]_{ij} e^{\mathrm i \kappa^\top (s - s')},
    $$

    and as the adjoint for $t < t'$. The second term is there only if the
    state starts at $t = 0$ from another covariance $\Sigma_1$. Without it the
    kernel is stationary.

    Build it with `from_step`, from $F$ and $\Sigma_\eta$, or with
    `from_rates`, from one rate $-1/T - \mathrm i\omega(\kappa)$ per wave. A
    field and its waves on top add up as kernels do, with ``+``.

    - **Periodic.** The field repeats at the size of the box that the
      wavenumbers belong to. Take a box larger than the region.
    - **Rough in time.** The field has no derivative in time, so take
      derivatives in space only: `Derivative` raises for the time column, and
      `DerivativeIndexed` for a row that asks for one.
    - **Cost.** A Gram matrix takes $N_1 N_2 N_\kappa$ products per part. It is
      a matrix product as long as $e^{(t - t') / T}$ of the fastest memory $T$
      fits the floats, a span of 600 $T$ in double precision and of 70 $T$ in
      single. Beyond it goes pair by pair, which is much slower.

    Attributes:
        waves: $\kappa$, shape ``(N_κ, D)``, one of each pair $\pm\kappa$.
        rates: $\lambda$, shape ``(N_κ, M)``, complex: the logarithms of the
            eigenvalues of $F$ per unit of time.
        weight: What each eigenmode adds to the lasting part for $t \ge t'$.
        swapped: The same with $i$ and $j$ exchanged, for $t < t'$.
        transient: What each pair of eigenmodes adds for the start, or ``None``.
        parts: $(i, j)$. A kernel with $i \ne j$ is a cross-covariance.

    References:
        Särkkä, S. & Solin, A. (2019). *Applied Stochastic Differential
        Equations*. Cambridge University Press, §6 and §12.

    Examples:
        Rossby waves go west, the long ones faster. After ten days a wave has
        moved by $10\,\omega / \kappa$, and its correlation there is what the
        memory leaves, $e^{-10 / 25}$:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> waves = jnp.array([[0.02, 0.0]])  # rad / km
        >>> beta, radius = 1.5e-3, 30.0  # 1 / (km day), km
        >>> omega = -beta * waves[:, 0] / (jnp.sum(waves**2, axis=1) + radius**-2)
        >>> k = kl.LinearModelKernel.from_rates(waves, -1 / 25 - 1j * omega, [1.0])
        >>> moved = 10.0 * float(omega[0] / waves[0, 0])
        >>> round(moved, 1)  # km
        -9.9
        >>> here, there = jnp.array([0.0, 0.0, 0.0]), jnp.array([moved, 0.0, 10.0])
        >>> round(float(k.pairwise(here, there)), 4)
        0.6703
    """

    waves: Float[Array, "wave D"]
    rates: Complex[Array, "wave mode"]
    weight: Complex[Array, "wave mode"]
    swapped: Complex[Array, "wave mode"]
    transient: Complex[Array, "wave mode mode"] | None = None
    parts: tuple[int, int] = eqx.field(default=(0, 0), static=True)

    def __check_init__(self) -> None:
        if self.waves.ndim != 2:
            raise ValueError(
                f"waves must have shape (N_waves, D), got {self.waves.shape}."
            )
        if self.rates.ndim != 2 or len(self.rates) != len(self.waves):
            raise ValueError(
                f"rates must have one row per wave ({len(self.waves)}), got shape "
                f"{self.rates.shape}."
            )

    @classmethod
    def from_rates(
        cls,
        waves: Float[Array, "wave D"],
        rates: Inexact[Array, " wave"],
        variances: Float[Array, " wave"],
    ) -> LinearModelKernel:
        r"""Waves that move and fade on their own, in continuous time.

        $k = \sum_\kappa \sigma^2_\kappa \operatorname{Re}
        e^{\lambda_\kappa (t - t') + \mathrm i \kappa^\top (s - s')}$ for
        $t \ge t'$. Fast waves need this form: a step matrix gives a frequency
        only up to one turn per step, so a daily step cannot hold a tide.

        Args:
            waves: $\kappa$, one of each pair $\pm\kappa$.
            rates: $\lambda = -1/T - \mathrm i\,\omega(\kappa)$, for a crest that
                moves at $\omega / |\kappa|$ along $\kappa$.
            variances: $\sigma^2_\kappa$, which add up to the variance of the
                field.

        Returns:
            The kernel, stationary in space and time.

        Raises:
            ValueError: If the shapes disagree.
        """
        waves, rates, variances = (jnp.asarray(a) for a in (waves, rates, variances))
        if rates.shape != waves.shape[:1] or variances.shape != waves.shape[:1]:
            raise ValueError(
                f"rates and variances need one value per wave ({waves.shape[0]}), "
                f"got shapes {rates.shape} and {variances.shape}."
            )
        kind = jnp.result_type(waves, rates, variances, jnp.complex64)
        rates, weight = (
            rearrange(a.astype(kind), "wave -> wave 1") for a in (rates, variances)
        )
        return cls(waves, rates, weight, weight)

    @classmethod
    def from_step(
        cls,
        waves: Float[Array, "wave D"],
        step: Inexact[Array, "wave part part"],
        push: Inexact[Array, "wave part part"] | None,
        weights: Float[Array, " wave"],
        *,
        time_step: float | Float[Array, ""] = 1.0,
        start: Inexact[Array, "wave part part"] | None = None,
        parts: tuple[int, int] = (0, 0),
    ) -> LinearModelKernel:
        r"""From the step $F$ of the model and the covariance of its pushes.

        $F^{\tau / \Delta}$ comes from the eigenvalues of $F$, each with its
        frequency within half a turn per step; see `from_rates` for faster
        waves.

        **Times between whole steps.** At whole steps the kernel is the
        covariance of the model, and positive semidefinite. Between them it
        carries on smoothly, which is a covariance for models that change
        little in a step, but not for each one: a state that turns by 140
        degrees per step, pushed in one part only, has none. For a kernel
        without a start the constructor looks at the spectrum in time of each
        wave, and warns where it is negative.

        **Two parts with one memory.** Their eigenvectors can become parallel,
        and the sum over them loses all digits. Where two eigenvalues of a wave
        come closer than about 3e-6, the kernel is the mean of two that have
        them moved apart by $\pm\delta$, which is off by about
        $(\delta\,\tau/\Delta)^2 / 8$, or 1e-8 a hundred steps apart, in double
        precision. A model that remembers for more than some 1500 steps has a
        smaller $\delta$, a hundredth of what it forgets in one, so that both stay
        stable. The gradient then keeps about six digits, and fewer with a smaller
        $\delta$. Single precision
        keeps three digits of the kernel, and none that count of the gradient.
        Under ``jit`` or
        ``grad`` the constructor cannot see whether it needs this, so there it
        always keeps twice the modes.

        JAX finds the eigenvectors on the CPU only.

        Args:
            waves: $\kappa$, one of each pair $\pm\kappa$.
            step: $F(\kappa)$, invertible.
            push: $\Sigma_\eta(\kappa)$, Hermitian and positive semidefinite, or
                ``None`` for a model that is never pushed.
            weights: $w_\kappa$, the weight of each wave in the sum: $2/n$ for
                half of the wavenumbers of a periodic box of $n$ cells, under the
                unnormalised Fourier transform and with $\Sigma$ per $n$.
            time_step: $\Delta$, in the unit of the time column.
            start: $\Sigma_1$, the covariance of the state at $t = 0$, or ``None``
                for the one that the pushes sustain. With it, times are at or
                after zero.
            parts: $(i, j)$, the parts of the state at the first and at the
                second point.

        Returns:
            The kernel.

        Raises:
            ValueError: If the shapes disagree, or neither ``push`` nor ``start``
                is given.
            EquinoxRuntimeError: If the pushes sustain no covariance because the
                model does not forget, or ``step`` is singular.
        """
        waves, step, weights = (jnp.asarray(a) for a in (waves, step, weights))
        size = step.shape[-1]
        if step.shape != (waves.shape[0], size, size):
            raise ValueError(
                f"step needs one square matrix per wave ({waves.shape[0]}), got "
                f"shape {step.shape}."
            )
        if push is None and start is None:
            raise ValueError("give the pushes, the start, or both.")
        for name, each in (("push", push), ("start", start)):
            if each is not None and jnp.shape(each) != step.shape:
                raise ValueError(
                    f"{name} must have the shape of step {step.shape}, got "
                    f"{jnp.shape(each)}."
                )
        if not all(0 <= part < size for part in parts):
            raise ValueError(f"parts {parts} are not among the {size} of the state.")
        given = [a for a in (push, start) if a is not None]
        kind = jnp.result_type(waves, step, weights, *given, jnp.complex64)
        step = step.astype(kind)

        sustained = jnp.zeros_like(step)
        if push is not None:
            sustained = _sustained(step, jnp.asarray(push).astype(kind))
        first = None
        if start is not None:
            first = jnp.asarray(start).astype(kind) - sustained

        i, j = parts
        rates, weight, swapped, transient = [], [], [], []
        steps = _with_distinct_modes(step)
        weights = weights.astype(kind) / len(steps)
        for each in steps:
            # F = V diag(λ) V⁻¹
            value, vector = _eigenmodes(each)
            value = eqx.error_if(
                value, value == 0, "LinearModelKernel: a step matrix is singular"
            )
            rates.append(jnp.log(value) / time_step)
            # [F^τ Σ_∞]_ij = ∑_m V_im λ_m^τ [V⁻¹ Σ_∞]_mj
            share = jnp.linalg.solve(vector, sustained)
            for a, b, into in ((i, j, weight), (j, i, swapped)):
                into.append(
                    einx.multiply(
                        "wave, wave mode, wave mode -> wave mode",
                        weights,
                        vector[:, a],
                        share[:, :, b],
                    )
                )
            if first is not None:
                # V⁻¹ (Σ_1 − Σ_∞) V⁻ᴴ, by two solves
                half = jnp.linalg.solve(vector, first)
                middle = _adjoint(jnp.linalg.solve(vector, _adjoint(half)))
                transient.append(
                    einx.multiply(
                        "wave, wave m, wave m l, wave l -> wave m l",
                        weights,
                        vector[:, i],
                        middle,
                        jnp.conj(vector[:, j]),
                    )
                )
        rates, weight, swapped = (
            jnp.concatenate(each, axis=1) for each in (rates, weight, swapped)
        )
        if (
            first is None
            and i == j
            and not any(isinstance(a, Tracer) for a in (rates, weight))
        ):
            _warn_between_steps(rates, weight)
        whole = None
        if transient:
            whole = jax.vmap(jax.scipy.linalg.block_diag)(*transient)
        return cls(waves, rates, weight, swapped, whole, tuple(parts))

    @property
    def space_dims(self) -> int:
        """``D``, the number of spatial columns (from ``waves``)."""
        return self.waves.shape[1]

    @property
    def is_stationary(self) -> bool:
        return self.transient is None

    @property
    def _rough_dims(self) -> tuple[int, ...]:
        return (self.space_dims,)

    @property
    def is_psd(self) -> bool:
        return self.parts[0] == self.parts[1]

    def _check(self, columns: int) -> None:
        if columns != self.space_dims + 1:
            raise ValueError(
                f"LinearModelKernel has D = {self.space_dims} spatial dimensions and "
                f"expects [space | time] inputs with {self.space_dims + 1} columns; "
                f"got {columns}."
            )

    def pairwise(
        self, x: Float[Array, " D1"], y: Float[Array, " D1"]
    ) -> Float[Array, ""]:
        self._check(x.shape[-1])
        d = self.space_dims
        lag = x - y
        # e^{iκ·h}, and e^{λ|τ|} forward or its adjoint
        wave = jnp.exp(1j * einsum(self.waves, lag[:d], "wave d, d -> wave"))
        lasts = jnp.exp(self.rates * jnp.abs(lag[d]))
        later = einsum(self.weight, lasts, "wave mode, wave mode -> wave")
        sooner = jnp.conj(einsum(self.swapped, lasts, "wave mode, wave mode -> wave"))
        there = jnp.where(lag[d] >= 0, later, sooner)
        if self.transient is not None:
            left, right = (jnp.exp(self.rates * z[d]) for z in (x, y))
            there = there + einsum(
                left,
                self.transient,
                jnp.conj(right),
                "wave m, wave m l, wave l -> wave",
            )
        return jnp.real(reduce(there * wave, "wave ->", "sum"))

    def __call__(
        self, X1: Float[Array, "N1 D1"], X2: Float[Array, "N2 D1"]
    ) -> Float[Array, "N1 N2"]:
        self._check(X1.shape[-1])
        self._check(X2.shape[-1])
        if not (len(X1) and len(X2)):
            return jnp.zeros((len(X1), len(X2)), jnp.real(self.weight).dtype)
        if self.transient is not None:
            lasting = eqx.tree_at(
                lambda k: k.transient, self, None, is_leaf=lambda leaf: leaf is None
            )
            started = einsum(
                self._modes(X1, 1.0),
                self.transient,
                "n wave m, wave m l -> n wave l",
            )
            return lasting(X1, X2) + _real_product(
                started, jnp.conj(self._modes(X2, 1.0))
            )
        # e^{λ(t − t')} as a product of two factors, from the middle of the times
        times = jnp.concatenate([X1[:, -1], X2[:, -1]])
        low, high = jnp.min(times), jnp.max(times)
        half = jax.lax.stop_gradient(0.5 * (high - low))
        middle = jax.lax.stop_gradient(low) + half
        fastest = jnp.max(jnp.abs(jnp.real(self.rates)))
        # both factors grow to e^{half · fastest} where the lag has the other sign
        room = 0.45 * jnp.log(jnp.finfo(jnp.real(self.weight).dtype).max)

        def by_product(X1: Array, X2: Array) -> Array:
            forward, back = zip(
                *(
                    (self._modes(X, 1.0, middle), self._modes(X, -1.0, middle))
                    for X in (X1, X2)
                ),
                strict=True,
            )
            later = _real_product(forward[0] * self.weight, back[1])
            sooner = _real_product(back[0] * self.swapped, forward[1])
            is_later = einx.greater_equal("i, j -> i j", X1[:, -1], X2[:, -1])
            return jnp.where(is_later, later, sooner)

        def by_pair(X1: Array, X2: Array) -> Array:
            # a gradient builds each row again: kept, every wave of every pair takes
            # gigabytes, and `cond` sets those aside for the other branch too
            @jax.checkpoint
            def row(x: Array) -> Array:
                return jax.vmap(lambda y: self.pairwise(x, y))(X2)

            return jax.lax.map(row, X1)

        return jax.lax.cond(half * fastest < room, by_product, by_pair, X1, X2)

    def _modes(
        self,
        X: Float[Array, "N D1"],
        sign: float,
        origin: float | Float[Array, ""] = 0.0,
    ) -> Complex[Array, "N wave mode"]:
        """e^{±(iκ·s + λ(t − origin))}."""
        phase = 1j * einsum(X[:, :-1], self.waves, "n d, wave d -> n wave")
        grown = einx.multiply(
            "n, wave mode -> n wave mode", X[:, -1] - origin, self.rates
        )
        return jnp.exp(sign * einx.add("n wave, n wave mode", phase, grown))

    def diag(self, X: Float[Array, "N D1"]) -> Float[Array, " N"]:
        self._check(X.shape[-1])
        if self.transient is not None:
            return super().diag(X)
        size = jnp.real(jnp.sum(self.weight))
        return jnp.broadcast_to(size, X.shape[:1])


def _adjoint(matrix: Complex[Array, "wave a b"]) -> Complex[Array, "wave b a"]:
    return jnp.conj(rearrange(matrix, "wave a b -> wave b a"))


@jax.custom_jvp
def _eigenmodes(
    step: Complex[Array, "wave part part"],
) -> tuple[Complex[Array, "wave mode"], Complex[Array, "wave part mode"]]:
    """The eigenvalues and eigenvectors of each matrix, with derivatives.

    JAX differentiates eigenvectors only from a version above our lowest one, and only
    when asked, since the derivative depends on how they are scaled. Here it keeps the
    part of each along itself, which is free: the kernel holds V beside V⁻¹ alone.
    The eigenvalues must differ, which `_with_distinct_modes` sees to.
    """
    value, vector = jnp.linalg.eig(step)
    return value, vector


@_eigenmodes.defjvp
def _eigenmodes_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple:
    value, vector = _eigenmodes(*primals)
    # V⁻¹ dF V = dΛ + C Λ − Λ C, with dV = V C and no diagonal in C
    moved = jnp.linalg.solve(vector, tangents[0] @ vector)
    apart = einx.subtract("wave b, wave a -> wave a b", value, value)
    same = jnp.eye(value.shape[-1], dtype=bool)
    turned = jnp.where(same, 0.0, moved / jnp.where(same, 1.0, apart))
    moved_value = jnp.diagonal(moved, axis1=1, axis2=2)
    return (value, vector), (moved_value, vector @ turned)


def _real_product(
    left: Complex[Array, "N1 wave mode"], right: Complex[Array, "N2 wave mode"]
) -> Float[Array, "N1 N2"]:
    """Re ∑ left · right over the waves and modes, in real arithmetic."""
    left, right = (
        jnp.concatenate([jnp.real(a), sign * jnp.imag(a)], axis=1)
        for a, sign in ((left, -1.0), (right, 1.0))
    )
    return einsum(left, right, "i wave mode, j wave mode -> i j")


def _sustained(
    step: Complex[Array, "wave part part"], push: Complex[Array, "wave part part"]
) -> Complex[Array, "wave part part"]:
    """Σ_∞ = ∑_n Fⁿ Σ_η (Fⁿ)ᴴ, by doubling the number of terms.

    gaussx's ``discrete_lyapunov_solve`` is for one real matrix, and divides by
    zero where two parts have the same memory. This needs no eigenvectors.
    """

    def double(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        total, power = carry
        return (total + power @ total @ _adjoint(power), power @ power), None

    (total, power), _ = jax.lax.scan(double, (push, step), length=_DOUBLINGS)
    # ‖Fⁿ‖ bounds the size of every eigenvalue of Fⁿ, which no single entry does
    left = jnp.sqrt(reduce(jnp.abs(power) ** 2, "wave a b -> wave", "sum"))
    total = eqx.error_if(
        total,
        ~jnp.all(left < 0.5),
        "LinearModelKernel: the pushes sustain no covariance, because a step matrix "
        "has an eigenvalue of size one or more. Give a model that forgets, or "
        "push=None and a start.",
    )
    return 0.5 * (total + _adjoint(total))


def _with_distinct_modes(
    step: Complex[Array, "wave part part"],
) -> list[Complex[Array, "wave part part"]]:
    """The steps, or two with the diagonal moved by ±δ where eigenvalues meet."""
    size = step.shape[-1]
    if size == 1:
        return [step]
    # an error of (δ τ)² from the mean of the two, of ε/δ from the eigenvectors and of
    # ε/δ² in the gradient. In single precision there is no room for the last one
    eps = float(jnp.finfo(step.dtype).eps)
    widest = eps ** (1.0 / 3.0 if eps < 1e-12 else 0.5)
    value = jnp.linalg.eigvals(jax.lax.stop_gradient(step))
    gap = jnp.abs(einx.subtract("wave a, wave b -> wave a b", value, value))
    gap = gap + 2.0 * jnp.eye(size, dtype=gap.dtype)
    scale = reduce(jnp.abs(value), "wave part -> wave", "max")
    # a model that forgets slowly must still forget once it is moved, and δ τ stay small
    # for as long as it remembers
    margin = jnp.where(scale < 1.0, 1.0 - scale, 1.0)
    apart = jnp.clip(0.01 * margin, eps ** (2.0 / 3.0), widest)
    close = reduce(gap, "wave a b -> wave", "min") < 0.5 * apart * scale
    if not isinstance(close, Tracer) and not bool(jnp.any(close)):
        return [step]
    order = jnp.arange(size, dtype=gap.dtype) - 0.5 * (size - 1)
    move = einx.multiply(
        "wave, a, a b -> wave a b",
        close * apart * scale,
        order,
        jnp.eye(size, dtype=gap.dtype),
    )
    return [step + move, step - move]


def _warn_between_steps(rates: Any, weight: Any) -> None:
    """Warn if the covariance of a wave has a negative spectrum in time.

    That of ∑ W e^{λτ}, τ ≥ 0, and its adjoint is S(ω) = 2 Re ∑ W / (iω − λ).
    """
    rates, weight = np.asarray(rates), np.asarray(weight)
    # each term is a peak at Im λ as wide as −Re λ, and all fall as 1/ω² far away
    width = np.asarray(reduce(np.abs(rates), "wave mode -> wave 1", "max")) + 1e-30
    reach = np.concatenate([[0.0], np.geomspace(1e-3, 1e3, 61)])
    peaks = einx.add(
        "wave mode, wave sample -> wave (mode sample)",
        np.imag(rates),
        width * np.concatenate([-reach, reach]),
    )
    apart = einx.subtract(
        "wave sample, wave mode -> wave sample mode", 1j * peaks, rates
    )
    terms = einx.divide(
        "wave mode, wave sample mode -> wave sample mode", weight, apart
    )
    spectrum = 2.0 * reduce(np.real(terms), "wave sample mode -> wave sample", "sum")
    # S ω², so that the far end counts as much as the peaks
    scaled = spectrum * (width**2 + peaks**2)
    largest = reduce(np.abs(scaled), "wave sample -> wave 1", "max")
    if np.any(scaled < -1e-3 * largest):
        warnings.warn(
            "LinearModelKernel: between whole steps this is not a covariance, so use "
            "it at whole steps only. The state changes too much in a step, or the "
            "pushes reach too few of its parts; a shorter step helps.",
            UserWarning,
            stacklevel=3,
        )

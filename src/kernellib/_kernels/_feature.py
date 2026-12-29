"""Kernels built from functions of the inputs: feature kernels, modulation and
change points.
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float

from kernellib._einx import einsum, reduce
from kernellib._kernels._base import AbstractKernel, AbstractPointwiseKernel, GramParts
from kernellib._kernels._compose import Sum, _check_kernels


__all__ = ["ChangePoints", "FeatureKernel", "Modulated"]


class FeatureKernel(AbstractPointwiseKernel):
    r"""Inner product of features, $k(x, x') = \langle \phi(x), \phi(x') \rangle$.

    ``features`` maps one input point ``(D,)`` to ``(R,)`` (or a scalar, the
    rank-1 $\phi(x)\phi(x')$), and may be a plain function or an equinox
    module with trainable parameters, e.g. the last layer of a deep kernel.
    A fitted `AbstractFeatureMap` also works: it maps a batch ``(N, D)`` to
    ``(N, R)``, so ``FeatureKernel(rff)`` is the random-feature approximation
    of the kernel ``rff`` was fitted to, and ``FeatureKernel(nystrom)`` its
    Nyström approximation, as kernels.

    The Gram $\Phi_1 \Phi_2^\top$ has rank at most ``R``; `to_operator`
    keeps it as a `gaussx_linalg.LowRankUpdate`.

    Attributes:
        features: Pointwise feature function ``(D,) -> (R,)`` or ``()``, or
            a fitted `AbstractFeatureMap`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.FeatureKernel(lambda x: jnp.array([1.0, x[0], x[0] ** 2]))
        >>> X = jnp.array([[0.0], [1.0], [2.0]])
        >>> float(k(X, X)[1, 2])  # 1 + 1*2 + 1*4
        7.0
    """

    features: Callable

    def _batch(self, X: Float[Array, "N D"]) -> Float[Array, "N R"]:
        from kernellib._spectral._base import AbstractFeatureMap

        if isinstance(self.features, AbstractFeatureMap):
            return self.features(X)
        return jax.vmap(lambda x: jnp.atleast_1d(self.features(x)))(X)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        phi = self._batch(jnp.stack([x, y]))
        return jnp.dot(phi[0], phi[1])

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return einsum(self._batch(X1), self._batch(X2), "n r, m r -> n m")

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return reduce(self._batch(X) ** 2, "n r -> n", "sum")

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts:
        Phi = self._batch(X)
        return GramParts(factors=Phi, weights=jnp.ones(Phi.shape[1], dtype=Phi.dtype))


class Modulated(AbstractKernel):
    r"""A kernel with an input-dependent amplitude,
    $k(x, x') = a(x)\, k_0(x, x')\, a(x')$.

    Positive semidefinite whenever ``kernel`` is (a congruence
    $A K_0 A$ with $A = \mathrm{diag}(a(X))$); the variance at $x$ becomes
    $a(x)^2 k_0(x, x)$, so a smooth ``amplitude`` gives a smoothly varying
    signal strength. Not stationary unless ``amplitude`` is constant.

    Attributes:
        kernel: The modulated kernel.
        amplitude: ``(D,) -> ()``, a function or an equinox module.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.Modulated(kl.RBF(), amplitude=lambda x: 1.0 + x[0] ** 2)
        >>> k.diag(jnp.array([[0.0], [1.0]])).tolist()
        [1.0, 4.0]
    """

    kernel: AbstractKernel
    amplitude: Callable

    def _amplitudes(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return jax.vmap(lambda x: jnp.squeeze(self.amplitude(x)))(X)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        a1, a2 = self._amplitudes(X1), self._amplitudes(X2)
        scaled = einx.multiply("n1, n1 n2 -> n1 n2", a1, self.kernel(X1, X2))
        return einx.multiply("n1 n2, n2 -> n1 n2", scaled, a2)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self._amplitudes(X) ** 2 * self.kernel.diag(X)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        a = jnp.squeeze(self.amplitude(x))
        b = jnp.squeeze(self.amplitude(y))
        return a * self.kernel.pairwise(x, y) * b

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts | None:
        parts = self.kernel._gram_structure(X)
        if parts is None:
            return None
        a = self._amplitudes(X)
        return GramParts(
            None if parts.diagonal is None else a**2 * parts.diagonal,
            None
            if parts.factors is None
            else einx.multiply("n, n r -> n r", a, parts.factors),
            parts.weights,
        )

    @property
    def is_psd(self) -> bool:
        return self.kernel.is_psd

    @property
    def is_pointwise(self) -> bool:
        return self.kernel.is_pointwise


def _as_floats(values: ArrayLike) -> Float[Array, ...]:
    """An array that can be trained: whole numbers such as ``[60]`` become floats."""
    array = jnp.asarray(values)
    if jnp.issubdtype(array.dtype, jnp.inexact):
        return array
    return array.astype(jnp.result_type(float))


class ChangePoints(AbstractKernel):
    r"""Change smoothly from one kernel to the next at given places.

    The places $\tau_1 < \dots < \tau_J$ along input column ``dim`` separate
    $J + 1$ regimes. With $s_j(x) = \mathrm{sigmoid}((x_d - \tau_j) / w)$,
    $s_0 = 1$ and $s_{J+1} = 0$ (Lloyd et al., 2014):

    $$
    k(x, x') = \sum_{j=0}^{J} g_j(x)\, k_j(x, x')\, g_j(x'), \qquad
    g_j(x) = s_j(x) (1 - s_{j+1}(x))
    $$

    Each term is a `Modulated` kernel, so the sum is positive semidefinite
    whenever every $k_j$ is. Far from the places it is the kernel of that
    regime, and values in different regimes are nearly independent. At a place
    both sides weigh one half, so the variance dips there: to
    $(k_0(x, x) + k_1(x, x)) / 4$ for a single one.

    A change over a distance of about $4w$ on either side is seen in the
    data; keep the places further apart than that, or a regime never reaches
    its own variance.

    Attributes:
        kernels: The kernels of the regimes, $J + 1$ of them, from low to high
            values of the column.
        locations: The places $\tau$, ``(J,)``. They are sorted at every call,
            so that an optimiser cannot swap the regimes.
        width: The width $w > 0$ of the transitions, in units of the column.
            GPflow's ``steepness`` is $1 / w$.
        dim: The input column that decides the regime (static).

    Examples:
        A temperature profile, inputs (depth in m, day): short vertical scales
        in the mixed layer above 60 m, long ones below.

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.ChangePoints(
        ...     (kl.Matern(lengthscale=8.0), kl.Matern(lengthscale=80.0)),
        ...     locations=[60.0],
        ...     width=2.0,
        ... )
        >>> X = jnp.array([[10.0, 0.0], [20.0, 0.0], [200.0, 0.0], [210.0, 0.0]])
        >>> K = k(X, X)
        >>> bool(K[0, 1] < 0.7 < 0.95 < K[2, 3])
        True
    """

    kernels: tuple[AbstractKernel, ...] = eqx.field(converter=tuple)
    locations: Float[Array, " J"] = eqx.field(converter=_as_floats)
    width: Float[Array, ""] = eqx.field(converter=jnp.asarray)
    dim: int = eqx.field(static=True, default=0)

    def __check_init__(self) -> None:
        _check_kernels(self.kernels, "ChangePoints")
        expected = (len(self.kernels) - 1,)
        if self.locations.shape != expected:
            raise ValueError(
                f"ChangePoints with {len(self.kernels)} kernels needs locations of "
                f"shape {expected}, got {self.locations.shape}."
            )

    def _regimes(self) -> Sum:
        """The kernel as a sum of modulated kernels, one per regime."""
        places = jnp.sort(self.locations)
        gated = [
            Modulated(kernel, _RegimeWeight(places, self.width, regime, self.dim))
            for regime, kernel in enumerate(self.kernels)
        ]
        return Sum(*gated)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return self._regimes()(X1, X2)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self._regimes().diag(X)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self._regimes().pairwise(x, y)

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts | None:
        return self._regimes()._gram_structure(X)

    @property
    def is_psd(self) -> bool:
        return all(k.is_psd for k in self.kernels)

    @property
    def is_pointwise(self) -> bool:
        return all(k.is_pointwise for k in self.kernels)


class _RegimeWeight(eqx.Module):
    r"""The weight $g_j(x) = s_j(x) (1 - s_{j+1}(x))$ of regime $j$."""

    places: Float[Array, " J"]
    width: Float[Array, ""]
    regime: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __call__(self, x: Float[Array, " D"]) -> Float[Array, ""]:
        if not -x.shape[-1] <= self.dim < x.shape[-1]:
            raise ValueError(
                f"ChangePoints dim {self.dim} is out of range for "
                f"{x.shape[-1]}-dimensional inputs."
            )
        # (x_d - tau_j) / w for every place
        steps = (x[self.dim] - self.places) / self.width
        weight = jnp.ones((), dtype=steps.dtype)
        if self.regime > 0:
            weight = weight * jax.nn.sigmoid(steps[self.regime - 1])
        if self.regime < self.places.shape[0]:
            # 1 - sigmoid(u) = sigmoid(-u), without the cancellation
            weight = weight * jax.nn.sigmoid(-steps[self.regime])
        return weight

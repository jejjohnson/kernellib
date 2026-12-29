"""The spectral mixture: a stationary kernel with Gaussian bumps for a spectrum."""

from __future__ import annotations

from typing import ClassVar

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, PRNGKeyArray

from kernellib._einx import reduce
from kernellib._kernels._base import AbstractPointwiseKernel, AbstractStationaryKernel
from kernellib._kernels._compose import _SpectralComposite


__all__ = ["SpectralMixture"]


class _SpectralBump(AbstractStationaryKernel):
    r"""One bump, $\sigma^2 e^{-r^2 / 2} \cos(c^\top \tau / \ell)$, $r = \|\tau/\ell\|$.

    ``centre`` is the frequency of the unit-lengthscale kernel. The part that
    `SpectralMixture` hands to the feature maps.
    """

    lengthscale: Float[Array, " D"]
    variance: Float[Array, ""]
    centre: Float[Array, " D"]

    # a direction, not a length, and not the same in the quadrants of ω
    _radial_unit_spectrum: ClassVar[bool] = False
    _axis_even_spectrum: ClassVar[bool] = False

    def shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        raise NotImplementedError("A spectral bump depends on the direction.")

    def spectral_density(
        self, omega: Float[Array, "*batch D"]
    ) -> Float[Array, "*batch"]:
        omega = jnp.asarray(omega)
        d = omega.shape[-1]
        ell = self._lengthscale_vector(d)
        unit = omega * ell
        # ½ [𝒩(ωℓ; c, I) + 𝒩(ωℓ; -c, I)] · (2π)^D σ² ∏ℓ
        bumps = 0.5 * (
            jnp.exp(-0.5 * reduce((unit - self.centre) ** 2, "... d -> ...", "sum"))
            + jnp.exp(-0.5 * reduce((unit + self.centre) ** 2, "... d -> ...", "sum"))
        )
        return self.variance * jnp.prod(ell) * (2.0 * jnp.pi) ** (d / 2) * bumps

    def sample_unit_frequencies(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        key_noise, key_sign = jax.random.split(key)
        noise = jax.random.normal(key_noise, shape, dtype or float)
        sign = jax.random.rademacher(key_sign, (*shape[:-1], 1), noise.dtype)
        return noise + sign * self.centre.astype(noise.dtype)

    def _feature_draws(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        # from the centre, which is a hyperparameter. No sign: ω and -ω have the
        # same cosine features, and the other bump is the mirror image.
        return jax.random.normal(key, shape, dtype or float)

    def _feature_frequencies(self, draws: Float[Array, "F D"]) -> Float[Array, "F D"]:
        return super()._feature_frequencies(draws + self.centre)


class SpectralMixture(_SpectralComposite, AbstractPointwiseKernel):
    r"""Sum of waves that each forget: a spectrum of ``Q`` Gaussian bumps.

    $$
    k(\tau) = \sum_{q=1}^{Q} \sigma_q^2
        \exp\Bigl(-2 \pi^2 \sum_{d=1}^{D} b_{q,d}^2 \tau_d^2\Bigr)
        \cos(2 \pi \kappa_q^\top \tau), \qquad \tau = x - x'
    $$

    (Wilson & Adams, 2013). Bump $q$ sits at the frequency $\kappa_q$, in cycles
    per unit of ``x``, and has the standard deviation $b_{q,d}$ along input $d$:
    a tide of 12.42 hours is a bump at 1 / 12.42 per hour, and a train of swell in
    an image is one at its wavenumber vector, with a direction. The spectrum is
    nonnegative, so the kernel is positive semidefinite in every dimension.

    In one dimension it is the sum of ``RBF(lengthscale=1 / (2 pi b)) *
    Cosine(period=1 / kappa)``. The sum over bumps is outside the product over
    dimensions, so there are ``Q`` bumps and not ``Q ** D``.

    `spectral_density` takes angular frequencies $\omega = 2 \pi \kappa$ in the
    convention of `AbstractStationaryKernel.spectral_density`, and
    `RandomFourierFeatures` accepts the kernel. `OrthogonalRandomFeatures` and
    `FastFoodFeatures` refuse it, because its spectrum has a direction, and so
    does `LaplaceEigenfunctionFeatures` for ``D > 1``.

    The likelihood of the frequencies has many maxima; `spectral_mixture_start`
    proposes a start from the data.

    Attributes:
        variances: $\sigma_q^2$, shape ``(Q,)``.
        frequencies: $\kappa_q$, shape ``(Q, D)``, cycles per unit of ``x``.
        bandwidths: $b_q > 0$, shape ``(Q, D)``, standard deviations in the same
            unit.

    Raises:
        ValueError: If the shapes disagree.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> # the main lunar and solar tides, on hours
        >>> tides = kl.SpectralMixture(
        ...     jnp.array([1.0, 0.2]),
        ...     jnp.array([[1 / 12.42], [1 / 12.0]]),
        ...     jnp.full((2, 1), 1e-4),
        ... )
        >>> t = jnp.array([0.0])
        >>> round(float(tides.pairwise(t, t + 12.42)), 3)
        1.195
    """

    variances: Float[Array, " Q"] = eqx.field(converter=jnp.asarray)
    frequencies: Float[Array, "Q D"] = eqx.field(converter=jnp.asarray)
    bandwidths: Float[Array, "Q D"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        shape = jnp.shape(self.frequencies)
        if (
            len(shape) != 2
            or jnp.shape(self.bandwidths) != shape
            or jnp.shape(self.variances) != shape[:1]
        ):
            raise ValueError(
                "SpectralMixture needs variances (Q,), frequencies (Q, D) and "
                f"bandwidths (Q, D); got {jnp.shape(self.variances)}, {shape} and "
                f"{jnp.shape(self.bandwidths)}."
            )

    def _components(
        self,
    ) -> tuple[tuple[Float[Array, ""], AbstractStationaryKernel], ...]:
        """``((1, bump_q), ...)``, for the spectral methods and the feature maps."""
        ells = 1.0 / (2.0 * jnp.pi * self.bandwidths)
        centres = self.frequencies / self.bandwidths
        return tuple(
            (jnp.asarray(1.0), _SpectralBump(ells[q], self.variances[q], centres[q]))
            for q in range(self.variances.shape[0])
        )

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        if x.shape[-1] != self.frequencies.shape[1]:
            raise ValueError(
                f"The frequencies have {self.frequencies.shape[1]} dimensions, the "
                f"inputs {x.shape[-1]}."
            )
        # the lag first: 2π κᵀx and 2π κᵀx' lose the phase in float32
        lag = 2.0 * jnp.pi * (x - y)
        decay = -0.5 * reduce(
            einx.multiply("q d, d -> q d", self.bandwidths, lag) ** 2, "q d -> q", "sum"
        )
        phase = einx.dot("q d, d -> q", self.frequencies, lag)
        return jnp.sum(self.variances * jnp.exp(decay) * jnp.cos(phase))

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return jnp.sum(self.variances) * jnp.ones(X.shape[0], dtype=X.dtype)

    @property
    def is_stationary(self) -> bool:
        return True

"""Stationary kernels: RBF, Matern, rational quadratic, periodic, cosine,
white noise, constant.

Gram matrices agree with the matching `kernellib.functional` functions;
``tests/test_kernels.py`` checks it for every class. Defaults match
``pyrox_gp``'s kernel classes.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.scipy.special import erf
from jax.typing import DTypeLike
from jaxtyping import Array, Float, PRNGKeyArray

from kernellib._einx import einsum, rearrange, reduce
from kernellib._kernels._base import (
    AbstractPointwiseKernel,
    AbstractStationaryKernel,
    GaussianInput,
    GramParts,
)
from kernellib.functional import _stationary as _f
from kernellib.functional._distances import _pairwise_sq_dist
from kernellib.functional._special import log_bessel_kv


__all__ = [
    "RBF",
    "Constant",
    "Cosine",
    "Matern",
    "Periodic",
    "RationalQuadratic",
    "White",
]


def _float_dtype(dtype: DTypeLike | None) -> DTypeLike:
    # jax.random needs a concrete float dtype; None means JAX's default.
    return jnp.result_type(float) if dtype is None else dtype


def _sqrt_safe(r2: Float[Array, ...]) -> Float[Array, ...]:
    # Jitter inside sqrt keeps gradients finite at r = 0, as in functional.
    return jnp.sqrt(jnp.clip(r2, min=1e-30))


# Below this squared distance the kernels that are smooth in r² switch to
# their Taylor expansion in r², so first and second derivatives at (and
# near) coincident points are exact. The sqrt guard alone clips r² there and
# zeroes the gradient of r, which made jax.hessian of pairwise vanish at
# x = y and the derivative Gram matrices indefinite. The expansions are
# accurate to far below float64 precision at this threshold.
_R2_SMALL = 1e-10


def _smooth_in_r2(
    r2: Float[Array, ...],
    exact: Callable[[Float[Array, ...]], Float[Array, ...]],
    taylor: Callable[[Float[Array, ...]], Float[Array, ...]],
) -> Float[Array, ...]:
    """``exact(r)`` away from ``r = 0``, ``taylor(r²)`` near it.

    The inner ``where`` keeps ``sqrt`` away from 0 in the unused branch
    (the "double where" pattern), so neither branch leaks NaN gradients.
    """
    small = r2 < _R2_SMALL
    r = jnp.sqrt(jnp.where(small, 1.0, r2))
    return jnp.where(small, taylor(r2), exact(r))


def _squared_lengthscales(
    lengthscale: Float[Array, ""] | Float[Array, " D"], dim: int
) -> Float[Array, " D"]:
    """The lengthscales ℓ_d², one per input dimension."""
    return jnp.broadcast_to(lengthscale**2, (dim,))


def _check_box(lower: Float[Array, " D"], upper: Float[Array, " D"]) -> None:
    """Check that the corners of a box are two vectors of one length."""
    if lower.ndim != 1 or lower.shape != upper.shape:
        raise ValueError(
            "lower and upper must be vectors of one length, got shapes "
            f"{lower.shape} and {upper.shape}"
        )


def _rbf_gaussian_term(
    lengthscale: Float[Array, ""] | Float[Array, " D"],
    cov: Float[Array, "D D"] | lx.AbstractLinearOperator,
    factor: float,
) -> tuple[lx.AbstractLinearOperator, Float[Array, ""]]:
    """The operator D + c Σ and log det(I + c D⁻¹ Σ), with D = diag(ℓ²)."""
    # times a one of the dtype of Σ: a broadcast alone forgets that a default
    # lengthscale is weakly typed, and float32 data would give float64 averages
    # D + c Σ
    if isinstance(cov, lx.AbstractLinearOperator) and lx.is_diagonal(cov):
        variances = lx.diagonal(cov)
        lengthscale = lengthscale * jnp.ones((), variances.dtype)
        squared = _squared_lengthscales(lengthscale, variances.shape[0])
        operator = lx.DiagonalLinearOperator(squared + factor * variances)
    else:
        dense = cov.as_matrix() if isinstance(cov, lx.AbstractLinearOperator) else cov
        lengthscale = lengthscale * jnp.ones((), dense.dtype)
        squared = _squared_lengthscales(lengthscale, dense.shape[0])
        operator = lx.MatrixLinearOperator(
            jnp.diag(squared) + factor * dense, lx.positive_semidefinite_tag
        )
    # log det(I + c D⁻¹ Σ) = log det(D + c Σ) − ∑_d log ℓ_d²
    log_ratio = gaussx_linalg.logdet(operator) - jnp.sum(jnp.log(squared))
    return operator, log_ratio


# ∫₀ᵗ p(s) e⁻ˢ ds and ∫₀ᵗ s p(s) e⁻ˢ ds for the Matérn polynomials p, ν = 1/2,
# 3/2, 5/2 (checked symbolically in tests/test_kernel_means.py).
def _matern_first_moment(nu: float, t: Float[Array, ...]) -> Float[Array, ...]:
    """∫₀ᵗ p_ν(s) e⁻ˢ ds."""
    decay = jnp.exp(-t)
    if nu == 0.5:
        return 1.0 - decay
    if nu == 1.5:
        return 2.0 - (2.0 + t) * decay
    return (8.0 - (8.0 + 5.0 * t + t * t) * decay) / 3.0


def _matern_second_moment(nu: float, t: Float[Array, ...]) -> Float[Array, ...]:
    """∫₀ᵗ s p_ν(s) e⁻ˢ ds."""
    decay = jnp.exp(-t)
    if nu == 0.5:
        return 1.0 - (1.0 + t) * decay
    if nu == 1.5:
        return 3.0 - (t * t + 3.0 * t + 3.0) * decay
    return 5.0 - (t * t * t / 3.0 + 2.0 * t * t + 5.0 * t + 5.0) * decay


# Below this argument the Matérn ratios use their Taylor series: the exact
# forms subtract nearly equal terms there (a huge lengthscale on a short
# interval), and the series is accurate to far below float64 at x < 1.
_SERIES_BELOW = 1.0
_SERIES_TERMS = 20


def _matern_taylor(nu: float) -> np.ndarray:
    """The Taylor coefficients a_k of p_ν(s) e⁻ˢ = ∑_k a_k sᵏ, k < 20."""
    poly = {0.5: [1.0], 1.5: [1.0, 1.0], 2.5: [1.0, 1.0, 1.0 / 3.0]}[nu]
    decay = [(-1.0) ** j / math.factorial(j) for j in range(_SERIES_TERMS)]
    return np.convolve(poly, decay)[:_SERIES_TERMS]


def _series(coefficients: np.ndarray, x: Float[Array, ...]) -> Float[Array, ...]:
    """∑_k c_k xᵏ by Horner's rule, in the dtype of x."""
    total = jnp.zeros_like(x)
    for coefficient in coefficients[::-1]:
        # A Python float is weakly typed, so a float32 x stays float32.
        total = total * x + float(coefficient)
    return total


def _matern_mean_ratio(nu: float, x: Float[Array, ...]) -> Float[Array, ...]:
    """R(x) = (1/x) ∫₀ˣ p_ν(s) e⁻ˢ ds, with R(0) = 1, for x ≥ 0."""
    small = x < _SERIES_BELOW
    safe = jnp.where(small, 1.0, x)
    # R(x) = ∑_k a_k xᵏ / (k + 1)
    coefficients = _matern_taylor(nu) / np.arange(1, _SERIES_TERMS + 1)
    series = _series(coefficients, jnp.where(small, x, 0.0))
    return jnp.where(small, series, _matern_first_moment(nu, safe) / safe)


def _matern_double_ratio(nu: float, t: Float[Array, ...]) -> Float[Array, ...]:
    """Q(t) = (2/t²) ∫₀ᵗ (t − s) p_ν(s) e⁻ˢ ds, with Q(0) = 1, for t ≥ 0."""
    small = t < _SERIES_BELOW
    safe = jnp.where(small, 1.0, t)
    # Q(t) = 2 ∑_k a_k tᵏ / ((k + 1)(k + 2))
    k = np.arange(_SERIES_TERMS)
    coefficients = 2.0 * _matern_taylor(nu) / ((k + 1) * (k + 2))
    series = _series(coefficients, jnp.where(small, t, 0.0))
    first = _matern_first_moment(nu, safe)
    second = _matern_second_moment(nu, safe)
    exact = 2.0 * (safe * first - second) / (safe * safe)
    return jnp.where(small, series, exact)


class RBF(AbstractStationaryKernel):
    r"""Radial basis function (squared exponential) kernel.

    $$
    k(x, x') = \sigma^2 \exp\!\left(-\tfrac12 \|(x - x')/\ell\|^2\right)
    $$

    The form ``exp(-gamma ||x - x'||^2)`` (Johnson et al., 2020;
    scikit-learn's ``rbf``) is ``RBF(lengthscale=1 / sqrt(2 * gamma))``; the
    paper's ARD form ``nu^2 exp(-sum_d ((x_d - x'_d) / lambda_d)^2 / 2)`` is
    ``RBF(lengthscale=lambda, variance=nu**2)``.

    Attributes:
        lengthscale: Scalar (isotropic) or ``(D,)`` (ARD) lengthscale.
        variance: Scalar signal variance.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.RBF(lengthscale=1.0, variance=2.0)
        >>> X = jnp.array([[0.0], [1.0]])
        >>> bool(jnp.allclose(k.diag(X), 2.0))
        True
    """

    lengthscale: Float[Array, ""] | Float[Array, " D"] = eqx.field(
        default=1.0, converter=jnp.asarray
    )
    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        return jnp.exp(-0.5 * r2)

    def _log_shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        return -0.5 * r2

    def unit_spectral_density(
        self, omega_sq: Float[Array, ...], d: int
    ) -> Float[Array, ...]:
        r"""$s(\omega) = (2\pi)^{d/2} \exp(-\|\omega\|^2 / 2)$."""
        return (2.0 * math.pi) ** (d / 2.0) * jnp.exp(-0.5 * omega_sq)

    def sample_unit_frequencies(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        """Standard normal frequencies."""
        return jax.random.normal(key, shape, dtype=_float_dtype(dtype))

    def gaussian_kernel_mean(
        self,
        mean: Float[Array, " D"],
        cov: Float[Array, "D D"],
        nodes: Float[Array, "N D"],
    ) -> Float[Array, " N"]:
        r"""Kernel means $z_n = \int k(x, x_n) \mathcal{N}(x; \mu, \Sigma) \mathrm{d}x$.

        $$
        z_n = \sigma^2 \det(I + D^{-1} \Sigma)^{-1/2}
        \exp\left(-\frac{1}{2} (x_n - \mu)^\top (D + \Sigma)^{-1} (x_n - \mu)\right)
        $$

        with $D = \mathrm{diag}(\ell^2)$, for isotropic and ARD lengthscales.
        This is integrix's kernel-mean protocol (``integrix.expect.kernel_mean``).

        Args:
            mean: The Gaussian's mean $\mu$.
            cov: Its covariance $\Sigma$.
            nodes: The nodes $x_n$, one row each.

        Returns:
            The kernel means $z$.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> k = kl.RBF(lengthscale=1.0)
            >>> z = k.gaussian_kernel_mean(jnp.zeros(1), jnp.eye(1), jnp.zeros((1, 1)))
            >>> bool(jnp.allclose(z, 1 / jnp.sqrt(2.0)))
            True
        """
        return self._gaussian_mean(mean, cov, nodes)

    def _gaussian_mean(
        self,
        mean: Float[Array, " D"],
        cov: Float[Array, "D D"] | lx.AbstractLinearOperator,
        nodes: Float[Array, "N D"],
    ) -> Float[Array, " N"]:
        operator, log_ratio = _rbf_gaussian_term(self.lengthscale, cov, 1.0)
        diffs = einx.subtract("n d, d -> n d", nodes, mean)
        # (D + Σ)⁻¹ (x_n − μ)
        solved = jax.vmap(lambda diff: gaussx_linalg.solve(operator, diff))(diffs)
        # (x_n − μ)ᵀ (D + Σ)⁻¹ (x_n − μ)
        quadratic = einsum(diffs, solved, "n d, n d -> n")
        return self.variance * jnp.exp(-0.5 * (log_ratio + quadratic))

    def psi0(self, state: GaussianInput) -> Float[Array, ""]:
        r"""$\mathbb{E}[k(x, x)] = \sigma^2$ for an uncertain input $x$.

        `psi0`, `psi1` and `psi2` are what a GP needs at a Gaussian input, and the
        protocol of ``integrix.expect.compute_psi_statistics``.

        Args:
            state: The Gaussian, with a ``mean`` and a ``cov``, such as
                ``gaussx_infer.GaussianState``.
        """
        return self.variance * jnp.ones((), state.mean.dtype)

    def psi1(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, " M"]:
        r"""$\mathbb{E}[k(x, z_m)]$ for $x \sim \mathcal{N}(\mu, \Sigma)$.

        These are the numbers of `gaussian_kernel_mean`. The covariance is an operator
        here, and a diagonal one costs $O(M D)$.

        Args:
            state: The Gaussian, with a ``mean`` and a ``cov``.
            nodes: The inputs $z_m$, one row each.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> import lineax as lx
            >>> from gaussx_infer import GaussianState
            >>> state = GaussianState(
            ...     jnp.zeros(1), lx.DiagonalLinearOperator(jnp.ones(1))
            ... )
            >>> psi1 = kl.RBF().psi1(state, jnp.zeros((1, 1)))
            >>> bool(jnp.allclose(psi1, 1 / jnp.sqrt(2.0)))
            True
        """
        return self._gaussian_mean(state.mean, state.cov, nodes)

    def psi2(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, "M M"]:
        r"""$\mathbb{E}[k(z_m, x) k(x, z_{m'})]$ for $x \sim \mathcal{N}(\mu, \Sigma)$.

        $$
        \Psi_{mm'} = \sigma^4 \det(I + 2 D^{-1} \Sigma)^{-1/2}
        \exp\left(-\frac{1}{4} (z_m - z_{m'})^\top D^{-1} (z_m - z_{m'})
        - (\bar z - \mu)^\top (D + 2 \Sigma)^{-1} (\bar z - \mu)\right)
        $$

        with $\bar z = (z_m + z_{m'}) / 2$ and $D = \mathrm{diag}(\ell^2)$.

        Args:
            state: The Gaussian, with a ``mean`` and a ``cov``.
            nodes: The inputs $z_m$, one row each.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> import lineax as lx
            >>> from gaussx_infer import GaussianState
            >>> state = GaussianState(
            ...     jnp.zeros(1), lx.DiagonalLinearOperator(jnp.ones(1))
            ... )
            >>> psi2 = kl.RBF().psi2(state, jnp.zeros((1, 1)))
            >>> bool(jnp.allclose(psi2, 1 / jnp.sqrt(3.0)))
            True
        """
        operator, log_ratio = _rbf_gaussian_term(self.lengthscale, state.cov, 2.0)
        factor = gaussx_linalg.cholesky(operator)
        diffs = einx.subtract("m d, d -> m d", nodes, state.mean)
        # L Lᵀ = D + 2 Σ and w_m = L⁻¹ (z_m − μ): the mean term is |w_m + w_m'|² / 4
        whitened = jax.vmap(lambda diff: gaussx_linalg.solve(factor, diff))(diffs)
        spread = _pairwise_sq_dist(whitened, -whitened)
        apart = _pairwise_sq_dist(nodes, nodes, self.lengthscale)
        return self.variance**2 * jnp.exp(-0.5 * log_ratio - 0.25 * (apart + spread))

    def gaussian_initial_error(
        self, mean: Float[Array, " D"], cov: Float[Array, "D D"]
    ) -> Float[Array, ""]:
        r"""The initial error against a Gaussian $\Pi = \mathcal{N}(\mu, \Sigma)$.

        $$
        \iint k \mathrm{d}\Pi \mathrm{d}\Pi = \sigma^2 \det(I + 2 D^{-1} \Sigma)^{-1/2}
        $$

        Args:
            mean: The Gaussian's mean $\mu$ (the result does not depend on it).
            cov: Its covariance $\Sigma$.

        Returns:
            The initial error, a scalar.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> c = kl.RBF().gaussian_initial_error(jnp.zeros(1), jnp.eye(1))
            >>> bool(jnp.allclose(c, 1 / jnp.sqrt(3.0)))
            True
        """
        _, log_ratio = _rbf_gaussian_term(self.lengthscale, cov, 2.0)
        return self.variance * jnp.exp(-0.5 * log_ratio)

    def box_kernel_mean(
        self,
        lower: Float[Array, " D"],
        upper: Float[Array, " D"],
        nodes: Float[Array, "N D"],
    ) -> Float[Array, " N"]:
        r"""Kernel means against the uniform probability measure on a box $[l, u]$.

        $$
        z_n = \sigma^2 \prod_d \sqrt{\frac{\pi}{2}} \frac{\ell_d}{u_d - l_d}
        \left(\mathrm{erf}\frac{u_d - x_{n,d}}{\sqrt{2} \ell_d}
        - \mathrm{erf}\frac{l_d - x_{n,d}}{\sqrt{2} \ell_d}\right)
        $$

        The measure has unit mass, so the means are averages, not volumes.

        Args:
            lower: The lower corner $l$.
            upper: The upper corner $u$.
            nodes: The nodes $x_n$, one row each.

        Returns:
            The kernel means $z$.

        Raises:
            ValueError: If the corners are not vectors of one length.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> k = kl.RBF(lengthscale=100.0)
            >>> z = k.box_kernel_mean(jnp.zeros(2), jnp.ones(2), jnp.zeros((3, 2)))
            >>> bool(jnp.allclose(z, 1.0, atol=1e-4))
            True
        """
        _check_box(lower, upper)
        scale = jnp.sqrt(2.0) * jnp.broadcast_to(self.lengthscale, lower.shape)
        upper_arg = einx.divide(
            "n d, d -> n d", einx.subtract("d, n d -> n d", upper, nodes), scale
        )
        lower_arg = einx.divide(
            "n d, d -> n d", einx.subtract("d, n d -> n d", lower, nodes), scale
        )
        # √(π/2) ℓ_d / (u_d − l_d), per dimension
        prefactor = jnp.sqrt(jnp.pi) * scale / (2.0 * (upper - lower))
        factors = einx.multiply(
            "d, n d -> n d", prefactor, erf(upper_arg) - erf(lower_arg)
        )
        return self.variance * reduce(factors, "n d -> n", "prod")

    def box_initial_error(
        self, lower: Float[Array, " D"], upper: Float[Array, " D"]
    ) -> Float[Array, ""]:
        r"""The initial error $\iint k \mathrm{d}\Pi \mathrm{d}\Pi$, uniform on a box.

        $$
        \iint k \mathrm{d}\Pi \mathrm{d}\Pi = \sigma^2 \prod_d \frac{2}{w_d^2}
        \left(w_d \ell_d \sqrt{\frac{\pi}{2}} \mathrm{erf}\frac{w_d}{\sqrt{2} \ell_d}
        - \ell_d^2 \left(1 - e^{-w_d^2 / 2 \ell_d^2}\right)\right)
        $$

        with $w = u - l$.

        Args:
            lower: The lower corner $l$.
            upper: The upper corner $u$.

        Returns:
            The initial error, a scalar.

        Raises:
            ValueError: If the corners are not vectors of one length.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> c = kl.RBF(lengthscale=100.0).box_initial_error(
            ...     jnp.zeros(1), jnp.ones(1)
            ... )
            >>> bool(jnp.allclose(c, 1.0, atol=1e-4))
            True
        """
        _check_box(lower, upper)
        ell = jnp.broadcast_to(self.lengthscale, lower.shape)
        width = upper - lower
        ratio = width / (jnp.sqrt(2.0) * ell)
        # 2 ∫₀ʷ (w − r) exp(−r²/2ℓ²) dr, per dimension
        doubled = 2.0 * (
            width * ell * jnp.sqrt(jnp.pi / 2.0) * erf(ratio)
            + ell * ell * jnp.expm1(-ratio * ratio)
        )
        return self.variance * jnp.prod(doubled / (width * width))


class Matern(AbstractStationaryKernel):
    r"""Matern kernel with closed-form ``nu in {0.5, 1.5, 2.5}``.

    ``nu`` is static: it selects a code path, not an optimisation target.

    Attributes:
        lengthscale: Scalar (isotropic) or ``(D,)`` (ARD) lengthscale.
        variance: Scalar signal variance.
        nu: Smoothness, ``0.5``, ``1.5`` or ``2.5`` (default, as in pyrox-gp).

    Raises:
        ValueError: If ``nu`` is not one of the supported values.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.Matern(nu=0.5)
        >>> x, y = jnp.array([0.0]), jnp.array([1.0])
        >>> bool(jnp.allclose(k.pairwise(x, y), jnp.exp(-1.0)))
        True
    """

    lengthscale: Float[Array, ""] | Float[Array, " D"] = eqx.field(
        default=1.0, converter=jnp.asarray
    )
    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    nu: float = eqx.field(default=2.5, static=True)

    def __check_init__(self) -> None:
        if self.nu not in (0.5, 1.5, 2.5):
            raise ValueError(
                f"Matern supports nu in {{0.5, 1.5, 2.5}}, got {self.nu!r}"
            )

    def shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        if self.nu == 0.5:
            # Not differentiable at r = 0; the guard gives the zero subgradient.
            return jnp.exp(-_sqrt_safe(r2))
        if self.nu == 1.5:
            return _smooth_in_r2(
                r2,
                lambda r: (1.0 + jnp.sqrt(3.0) * r) * jnp.exp(-jnp.sqrt(3.0) * r),
                lambda s: 1.0 - 1.5 * s,
            )

        def exact(r: Float[Array, ...]) -> Float[Array, ...]:
            a = jnp.sqrt(5.0) * r
            return (1.0 + a + (a * a) / 3.0) * jnp.exp(-a)

        return _smooth_in_r2(
            r2, exact, lambda s: 1.0 - 5.0 * s / 6.0 + 25.0 * s * s / 24.0
        )

    def _log_shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        # log(poly(a)) - a with a = sqrt(2 nu) r, via log1p; near r = 0 the
        # Taylor series of log(shape) in r² (as `shape` does), so the
        # derivatives at coincident points stay exact.
        if self.nu == 0.5:
            return -_sqrt_safe(r2)
        if self.nu == 1.5:
            c = jnp.sqrt(3.0)
            return _smooth_in_r2(
                r2, lambda r: jnp.log1p(c * r) - c * r, lambda s: -1.5 * s
            )

        def exact(r: Float[Array, ...]) -> Float[Array, ...]:
            a = jnp.sqrt(5.0) * r
            return jnp.log1p(a + (a * a) / 3.0) - a

        return _smooth_in_r2(r2, exact, lambda s: -5.0 * s / 6.0 + 25.0 * s * s / 36.0)

    def unit_spectral_density(
        self, omega_sq: Float[Array, ...], d: int
    ) -> Float[Array, ...]:
        r"""Matern density in ``d`` dimensions.

        $$
        s(\omega) = \frac{2^d \pi^{d/2}\, \Gamma(\nu + d/2)\, (2\nu)^\nu}
        {\Gamma(\nu)}\, (2\nu + \|\omega\|^2)^{-(\nu + d/2)}
        $$
        """
        nu = self.nu
        log_c = (
            d * math.log(2.0)
            + (d / 2.0) * math.log(math.pi)
            + math.lgamma(nu + d / 2.0)
            - math.lgamma(nu)
            + nu * math.log(2.0 * nu)
        )
        return math.exp(log_c) * (2.0 * nu + omega_sq) ** (-(nu + d / 2.0))

    def sample_unit_frequencies(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        """Multivariate Student-t frequencies with ``2 nu`` degrees of freedom.

        Drawn jointly as ``g * sqrt(nu / u)``, ``g ~ N(0, I)``,
        ``u ~ Gamma(nu)`` shared across the last axis. A coordinate-wise
        Student-t draw would give a product of 1-D densities, which is the
        Matern spectrum only for ``d = 1``.
        """
        dtype = _float_dtype(dtype)
        key_g, key_u = jax.random.split(key)
        g = jax.random.normal(key_g, shape, dtype=dtype)
        u = jax.random.gamma(key_u, self.nu, (*shape[:-1], 1), dtype=dtype)
        return g * jnp.sqrt(self.nu / u)

    def _interval_scale(self, lower: Float[Array, " D"]) -> Float[Array, ""]:
        """c = √(2ν)/ℓ on an interval; one dimension only."""
        if lower.shape != (1,):
            raise NotImplementedError(
                "Matern has closed-form box integrals only in one dimension: "
                "the kernel is not a product over dimensions"
            )
        lengthscale = rearrange(jnp.atleast_1d(self.lengthscale), "1 -> ")
        return jnp.sqrt(2.0 * self.nu) / lengthscale

    def box_kernel_mean(
        self,
        lower: Float[Array, " D"],
        upper: Float[Array, " D"],
        nodes: Float[Array, "N D"],
    ) -> Float[Array, " N"]:
        r"""Kernel means against the uniform probability measure on an interval.

        With $c = \sqrt{2\nu} / \ell$ and $F(a) = \int_0^a k(r) \mathrm{d}r$, an
        exponential times a polynomial,

        $$
        z_n = \frac{G(u - x_n) - G(l - x_n)}{u - l},
        \qquad G(t) = \mathrm{sign}(t) F(|t|)
        $$

        so nodes outside the interval are covered too. Closed forms exist for
        every supported $\nu \in \{1/2, 3/2, 5/2\}$, in one dimension only;
        in more dimensions the kernel is not a product over dimensions, and
        the method raises `NotImplementedError` (integrix then integrates
        numerically).

        Args:
            lower: The lower end $l$, shape ``(1,)``.
            upper: The upper end $u$, shape ``(1,)``.
            nodes: The nodes $x_n$, shape ``(N, 1)``.

        Returns:
            The kernel means $z$.

        Raises:
            ValueError: If the corners are not vectors of one length.
            NotImplementedError: If the box has more than one dimension.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> k = kl.Matern(nu=0.5)
            >>> z = k.box_kernel_mean(jnp.zeros(1), jnp.ones(1), jnp.zeros((1, 1)))
            >>> bool(jnp.allclose(z, 1 - jnp.exp(-1.0)))
            True
        """
        _check_box(lower, upper)
        rate = self._interval_scale(lower)
        points = rearrange(nodes, "n 1 -> n")

        # G(t) = ∫₀ᵗ k(|r|) dr / σ² = t R(c |t|): odd, with G′(0) = 1 under autodiff
        def antiderivative(t: Float[Array, " N"]) -> Float[Array, " N"]:
            return t * _matern_mean_ratio(self.nu, rate * jnp.abs(t))

        width = upper[0] - lower[0]
        integral = antiderivative(upper[0] - points) - antiderivative(lower[0] - points)
        return self.variance * integral / width

    def box_initial_error(
        self, lower: Float[Array, " D"], upper: Float[Array, " D"]
    ) -> Float[Array, ""]:
        r"""The initial error $\iint k \mathrm{d}\Pi \mathrm{d}\Pi$ on an interval.

        $$
        \iint k \mathrm{d}\Pi \mathrm{d}\Pi
        = \frac{2}{w^2} \int_0^w (w - r) k(r) \mathrm{d}r
        = \frac{2}{w^2} \left(w F(w) - H(w)\right)
        $$

        with $w = u - l$, $F(a) = \int_0^a k(r) \mathrm{d}r$ and
        $H(a) = \int_0^a r k(r) \mathrm{d}r$, both exponentials times
        polynomials. One dimension only, as `box_kernel_mean`.

        Args:
            lower: The lower end $l$, shape ``(1,)``.
            upper: The upper end $u$, shape ``(1,)``.

        Returns:
            The initial error, a scalar.

        Raises:
            ValueError: If the corners are not vectors of one length.
            NotImplementedError: If the box has more than one dimension.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> c = kl.Matern(lengthscale=100.0).box_initial_error(
            ...     jnp.zeros(1), jnp.ones(1)
            ... )
            >>> bool(jnp.allclose(c, 1.0, atol=1e-3))
            True
        """
        _check_box(lower, upper)
        rate = self._interval_scale(lower)
        width = upper[0] - lower[0]
        # (2/w²) ∫₀ʷ (w − r) k(r) dr = σ² Q(c w)
        return self.variance * _matern_double_ratio(self.nu, rate * width)


class RationalQuadratic(AbstractStationaryKernel):
    r"""Rational quadratic kernel, a scale mixture of RBFs.

    $$
    k(x, x') = \sigma^2 \left(1 + \frac{r^2}{2\alpha}\right)^{-\alpha}
    $$

    Attributes:
        lengthscale: Scalar (isotropic) or ``(D,)`` (ARD) lengthscale.
        variance: Scalar signal variance.
        alpha: Positive shape parameter.
    """

    lengthscale: Float[Array, ""] | Float[Array, " D"] = eqx.field(
        default=1.0, converter=jnp.asarray
    )
    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    alpha: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        return (1.0 + r2 / (2.0 * self.alpha)) ** (-self.alpha)

    def _log_shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        return -self.alpha * jnp.log1p(r2 / (2.0 * self.alpha))

    def unit_spectral_density(
        self, omega_sq: Float[Array, ...], d: int
    ) -> Float[Array, ...]:
        r"""Density of the Gamma scale mixture of RBFs in ``d`` dimensions.

        With $\tau \sim \mathrm{Gamma}(\alpha, \text{rate } \alpha)$ and
        $\nu = \alpha - d/2$,

        $$
        s(\omega) = \mathbb{E}_\tau\!\left[(2\pi/\tau)^{d/2}
            e^{-\|\omega\|^2 / (2\tau)}\right]
        = (2\pi)^{d/2} \frac{2\alpha^\alpha}{\Gamma(\alpha)}
            \left(\frac{\|\omega\|^2}{2\alpha}\right)^{\nu/2}
            K_\nu\!\left(\sqrt{2\alpha}\,\|\omega\|\right),
        $$

        with $K_\nu$ the modified Bessel function of the second kind. At
        $\omega = 0$ it tends to
        $(2\pi\alpha)^{d/2}\, \Gamma(\nu) / \Gamma(\alpha)$ when
        $\alpha > d/2$; for $\alpha \le d/2$ it diverges there (integrably)
        and the value is ``inf``.
        """
        alpha = jnp.asarray(self.alpha)
        omega_sq = jnp.asarray(omega_sq)
        dtype = jnp.result_type(alpha, omega_sq, jnp.float32)
        alpha = alpha.astype(dtype)
        omega_sq = omega_sq.astype(dtype)
        nu = alpha - d / 2.0
        log_c = (
            (d / 2.0) * jnp.log(2.0 * jnp.pi)
            + alpha * jnp.log(alpha)
            - jax.scipy.special.gammaln(alpha)
        )
        positive = omega_sq > 0.0
        # Keep the unused branch finite so its gradient is not NaN.
        safe_sq = jnp.where(positive, omega_sq, 1.0)
        log_s = (
            log_c
            + jnp.log(2.0)
            + 0.5 * nu * (jnp.log(safe_sq) - jnp.log(2.0 * alpha))
            + log_bessel_kv(nu, jnp.sqrt(2.0 * alpha * safe_sq))
        )
        safe_nu = jnp.where(nu > 0.0, nu, 1.0)
        log_s0 = (
            (d / 2.0) * jnp.log(2.0 * jnp.pi * alpha)
            + jax.scipy.special.gammaln(safe_nu)
            - jax.scipy.special.gammaln(alpha)
        )
        at_zero = jnp.where(nu > 0.0, jnp.exp(log_s0), jnp.inf)
        return jnp.where(positive, jnp.exp(log_s), at_zero)

    def sample_unit_frequencies(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        """Frequencies of the Gamma scale mixture of RBFs.

        ``k`` is ``E[exp(-tau r^2 / 2)]`` with ``tau ~ Gamma(alpha, rate=alpha)``,
        so a frequency is ``g * sqrt(tau)`` with ``g ~ N(0, I)``.
        """
        dtype = _float_dtype(dtype)
        key_g, key_tau = jax.random.split(key)
        g = jax.random.normal(key_g, shape, dtype=dtype)
        alpha = jnp.asarray(self.alpha, dtype=dtype)
        tau = jax.random.gamma(key_tau, alpha, (*shape[:-1], 1), dtype=dtype) / alpha
        return g * jnp.sqrt(tau)


class Periodic(AbstractPointwiseKernel):
    r"""Periodic (MacKay) kernel on the Euclidean distance.

    $$
    k(x, x') = \sigma^2 \exp\!\left(-\frac{2\sin^2(\pi \|x - x'\| / p)}{\ell^2}\right)
    $$

    Stationary, but not of the ``shape(||(x - x') / lengthscale||²)`` form (the
    lengthscale acts after the sine), so it subclasses
    `AbstractPointwiseKernel`. Isotropic only, as in pyrox-gp.

    Warning:
        Applied to the Euclidean distance, this kernel is positive
        semidefinite for 1-D inputs but not in general for ``D > 1``. For
        multi-dimensional periodicity use `Periodised`, which wraps each
        coordinate onto a circle and is PSD in any dimension, with any base
        kernel; ``Periodised(RBF(lengthscale=l), p)`` equals this kernel in
        1-D.

    Attributes:
        lengthscale: Scalar lengthscale.
        variance: Scalar signal variance.
        period: Scalar period ``p``.
    """

    lengthscale: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    period: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        w = jnp.pi / self.period
        sinsq = _smooth_in_r2(
            jnp.sum((x - y) ** 2),
            lambda r: jnp.sin(w * r) ** 2,
            lambda s: w**2 * s * (1.0 - w**2 * s / 3.0),
        )
        return self.variance * jnp.exp(-2.0 * sinsq / (self.lengthscale**2))

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.periodic_kernel(X1, X2, self.variance, self.lengthscale, self.period)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.ones(X.shape[0], dtype=X.dtype)

    @property
    def is_stationary(self) -> bool:
        return True


class Cosine(AbstractPointwiseKernel):
    r"""Cosine kernel, ``sigma^2 cos(2 pi ||x - x'|| / p)``. Can go negative.

    Like `Periodic`, it is positive semidefinite for 1-D inputs only.

    Attributes:
        variance: Scalar signal variance.
        period: Scalar period.
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    period: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        w = 2.0 * jnp.pi / self.period
        cos = _smooth_in_r2(
            jnp.sum((x - y) ** 2),
            lambda r: jnp.cos(w * r),
            lambda s: 1.0 - w**2 * s / 2.0 + w**4 * s * s / 24.0,
        )
        return self.variance * cos

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.cosine_kernel(X1, X2, self.variance, self.period)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.ones(X.shape[0], dtype=X.dtype)

    @property
    def is_stationary(self) -> bool:
        return True


class White(AbstractPointwiseKernel):
    r"""White-noise kernel, ``sigma^2 delta(x, x')``.

    Attributes:
        variance: Scalar noise variance.
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self.variance * jnp.all(x == y).astype(x.dtype)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.white_kernel(X1, X2, self.variance)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.ones(X.shape[0], dtype=X.dtype)

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts:
        # Observation noise, sigma^2 I. Differs from the dense Gram only when
        # X repeats a row, where the delta on locations would also correlate
        # the repeats.
        return GramParts(diagonal=self.diag(X))

    @property
    def is_stationary(self) -> bool:
        return True


class Constant(AbstractPointwiseKernel):
    r"""Constant kernel, ``k(x, x') = sigma^2``.

    Attributes:
        variance: Scalar value.
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def psi0(self, state: GaussianInput) -> Float[Array, ""]:
        r"""$\mathbb{E}[k(x, x)] = \sigma^2$ for an uncertain input; see `RBF.psi0`."""
        return self.variance * jnp.ones((), state.mean.dtype)

    def psi1(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, " M"]:
        r"""$\mathbb{E}[k(x, z_m)] = \sigma^2$; see `RBF.psi1`."""
        return self.variance * jnp.ones(nodes.shape[0], state.mean.dtype)

    def psi2(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, "M M"]:
        r"""$\mathbb{E}[k(z_m, x) k(x, z_{m'})] = \sigma^4$; see `RBF.psi2`."""
        size = nodes.shape[0]
        return self.variance**2 * jnp.ones((size, size), state.mean.dtype)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self.variance * jnp.ones((), dtype=x.dtype)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.constant_kernel(X1, X2, self.variance)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.ones(X.shape[0], dtype=X.dtype)

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts:
        ones = jnp.ones((X.shape[0], 1), dtype=X.dtype)
        return GramParts(factors=ones, weights=jnp.atleast_1d(self.variance))

    @property
    def is_stationary(self) -> bool:
        return True

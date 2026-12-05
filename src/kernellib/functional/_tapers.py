r"""Localisation tapers: correlation functions of a distance.

A taper $\rho$ is a correlation function, $\rho(0) = 1$ with the matrix
$\rho(d(a_n, a_m))$ positive semidefinite, so the Schur (entrywise) product
$\rho \circ P$ of a taper matrix with a sample covariance $P$ is a covariance.
Ensemble filters use it to remove the spurious long-range correlations of a
small ensemble.

The three tapers here take a **distance** $r$ of any shape, not coordinates:
the caller chooses the metric (`kernellib.localization_matrix` pairs one with
`gaspari_cohn`). They are the same kind of object as the compactly supported
covariance models of this package under another parametrisation:
`wendland_kernel` is a taper given as a kernel of coordinates, and
`kernellib.tapered_operator` builds the sparse tapered Gram from it.
`gaussian_taper` is `rbf_kernel` and `soar_taper` is the Matérn-3/2 profile in
$r / L$ without its $\sqrt 3$, each as a function of distance.

References:
    Gaspari, G. & Cohn, S. E. (1999). Construction of correlation functions
    in two and three dimensions. *Quarterly Journal of the Royal
    Meteorological Society* 125(554), 723-757.
    https://doi.org/10.1002/qj.49712555417
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


__all__ = ["gaspari_cohn", "gaussian_taper", "soar_taper"]


def gaspari_cohn(
    r: Float[Array, "*shape"], c: float | Float[Array, ""]
) -> Float[Array, "*shape"]:
    r"""Gaspari-Cohn fifth-order taper, compactly supported on $|r| < c$.

    With $z = 2|r| / c$,

    $$
    \rho(z) = \begin{cases}
    -\tfrac14 z^5 + \tfrac12 z^4 + \tfrac58 z^3 - \tfrac53 z^2 + 1
        & 0 \le z \le 1 \\
    \tfrac1{12} z^5 - \tfrac12 z^4 + \tfrac58 z^3 + \tfrac53 z^2 - 5z + 4
        - \tfrac{2}{3z} & 1 < z < 2 \\
    0 & z \ge 2
    \end{cases}
    $$

    (Gaspari & Cohn 1999, eq. 4.10). It is positive definite in
    $\mathbb{R}^d$, $d \le 3$, and close to a Gaussian of length scale
    $c \sqrt{0.3} / 2$. ``c`` is the **support radius**, where $\rho$ reaches
    zero, not a length scale. The function is $C^2$ in $r$: the knots $z = 1$
    and $z = 2$ are smoother, and the third derivative jumps at $r = 0$
    through the $|r|^3$ term.

    The middle branch is a sum of large terms of alternating sign whose
    rounding error near $z = 2$ is about $10^{-6}$ in float32, so the result
    is clamped at zero: every value lies in $[0, 1]$ at both precisions.

    Compared with `wendland_kernel`, the other compactly supported model
    here: Wendland's $C^2$ function has the same smoothness and a narrower
    peak for the same support, and `kernellib.tapered_operator` builds its
    sparse Gram. That function's tapers are kernel classes with a neighbour
    search, so this taper is not one of its options.

    Args:
        r: Distances of any shape, such as a pairwise distance matrix.
        c: Support radius; $\rho = 0$ for $|r| \ge c$.

    Returns:
        Taper values in $[0, 1]$, with the shape of ``r``.

    Examples:
        One at zero distance, zero from the support radius on:

        >>> import jax.numpy as jnp
        >>> from kernellib.functional import gaspari_cohn
        >>> gaspari_cohn(jnp.array([0.0, 2.0, 3.0]), 2.0).tolist()
        [1.0, 0.0, 0.0]

        The gradient is finite at $r = 0$:

        >>> import jax
        >>> float(jax.grad(lambda r: gaspari_cohn(r, 2.0))(jnp.array(0.0)))
        0.0
    """
    # z = 2 |r| / c
    z = 2.0 * jnp.abs(r) / c
    # The near branch is selected at z = 0, but JAX still traces the middle
    # one, so an unguarded 1 / z would poison the gradient there.
    z_safe = jnp.where(z > 0.0, z, 1.0)
    near = -0.25 * z**5 + 0.5 * z**4 + 0.625 * z**3 - (5.0 / 3.0) * z**2 + 1.0
    mid = (
        (1.0 / 12.0) * z**5
        - 0.5 * z**4
        + 0.625 * z**3
        + (5.0 / 3.0) * z**2
        - 5.0 * z
        + 4.0
        - 2.0 / (3.0 * z_safe)
    )
    # The exact function is non-negative; only its rounding error is clamped.
    outer = jnp.where((z < 2.0) & (mid > 0.0), mid, 0.0)
    return jnp.where(z <= 1.0, near, outer)


def gaussian_taper(
    r: Float[Array, "*shape"], length_scale: float | Float[Array, ""]
) -> Float[Array, "*shape"]:
    r"""Gaussian taper of a distance.

    $$
    \rho(r) = \exp\!\left(-\frac{r^2}{2 L^2}\right)
    $$

    Positive definite in every dimension, so $\rho \circ P$ stays positive
    semidefinite. Unlike `gaspari_cohn` it has no compact support: $\rho$ is
    positive at every finite distance, until it rounds to zero. It is
    `rbf_kernel` with unit variance, as a function of distance.

    Args:
        r: Distances of any shape, such as a pairwise distance matrix.
        length_scale: Length scale $L > 0$.

    Returns:
        Taper values in $[0, 1]$, with the shape of ``r``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from kernellib.functional import gaussian_taper
        >>> values = gaussian_taper(jnp.array([0.0, 2.0]), 2.0)
        >>> [round(value, 4) for value in values.tolist()]
        [1.0, 0.6065]

        The gradient is finite at $r = 0$, and an infinite distance gives
        zero:

        >>> import jax
        >>> float(jax.grad(lambda r: gaussian_taper(r, 2.0))(jnp.array(0.0)))
        -0.0
        >>> float(gaussian_taper(jnp.array(jnp.inf), 2.0))
        0.0
    """
    # Mask a z² out of range before anything divides by L: the slope
    # z exp(−z² / 2), and the pullback of r / L in L, would each be ∞ × 0.
    ratio = r / length_scale
    beyond = jnp.isinf(ratio * ratio)
    # z = r / L
    z = jnp.where(beyond, 0.0, r) / length_scale
    return jnp.where(beyond, 0.0, jnp.exp(-0.5 * z * z))


def soar_taper(
    r: Float[Array, "*shape"], length_scale: float | Float[Array, ""]
) -> Float[Array, "*shape"]:
    r"""Second-order auto-regressive (SOAR) taper of a distance.

    $$
    \rho(r) = \left(1 + \frac{|r|}{L}\right) \exp\!\left(-\frac{|r|}{L}\right)
    $$

    Positive definite in every dimension, with no compact support. It is
    $C^2$ in $r$: $\rho''(0) = -1 / L^2$ from both sides, and the third
    derivative jumps at the origin, as `gaspari_cohn`'s does. It decays more
    slowly than `gaussian_taper`: $\rho(5L) = 0.0404$, and it falls below 0.01
    near $|r| = 6.64 L$. It is the Matérn-3/2 profile with $L$ in place of
    $\ell / \sqrt 3$.

    Args:
        r: Distances of any shape, such as a pairwise distance matrix.
        length_scale: Length scale $L > 0$.

    Returns:
        Taper values in $[0, 1]$, with the shape of ``r``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from kernellib.functional import soar_taper
        >>> values = soar_taper(jnp.array([0.0, 2.0, 10.0]), 2.0)
        >>> [round(value, 4) for value in values.tolist()]
        [1.0, 0.7358, 0.0404]

        The gradient is finite at $r = 0$, and an infinite distance gives
        zero:

        >>> import jax
        >>> float(jax.grad(lambda r: soar_taper(r, 2.0))(jnp.array(0.0)))
        0.0
        >>> float(soar_taper(jnp.array(jnp.inf), 2.0))
        0.0
    """
    # Mask a z out of range before anything divides by L: (1 + z) exp(−z), and
    # the pullback of r / L in L, would each be ∞ × 0.
    beyond = jnp.isinf(r / length_scale)
    # z = |r| / L
    z = jnp.abs(jnp.where(beyond, 0.0, r)) / length_scale
    return jnp.where(beyond, 0.0, (1.0 + z) * jnp.exp(-z))

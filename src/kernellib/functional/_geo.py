r"""Distances on the sphere for ``(lon, lat)`` inputs.

Geographic inputs are ``(N, 2)`` arrays of ``(lon, lat)``, longitude first
(the order of `functax.geometry.lonlat_to_unit`), in degrees by default.
Distances come back in units of ``radius``: ``radius=1.0`` gives the
great-circle angle in radians, ``radius=EARTH_RADIUS_KM`` kilometres.

The great-circle distance is computed by `geophysix.earth.great_circle_distance`
(the spherical case of Vincenty's formula, accurate from coincident points to
antipodes); this module pairs the points and scales the angle to ``radius``.
The chordal distance goes through the unit vectors $u, v$,
$R\,\lVert u - v\rVert = 2R\sin(\theta/2)$. Square roots are guarded in both,
so gradients stay finite at coincident points, the diagonal of a Gram matrix.
"""

from __future__ import annotations

import einx
import functax.geometry as fxg
import jax.numpy as jnp
from jaxtyping import Array, Float

from kernellib._einx import rearrange


EARTH_RADIUS_KM: float = 6371.008771415059
"""IUGG mean Earth radius R₁ = (2a + b) / 3 of WGS84, in kilometres.

Equals ``geophysix.earth.SPHERE.semi_major`` / 1000, checked by
``tests/test_geophysix_constants.py``. The value is repeated here because
importing geophysix loads its array backend, and ``import kernellib`` stays
free of it: `great_circle_distance` imports geophysix when it is called.
"""


def _safe_sqrt(s: Float[Array, ...]) -> Float[Array, ...]:
    """``sqrt`` with a zero (not infinite) gradient at ``s = 0``."""
    positive = s > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, s, 1.0)), 0.0)


def lonlat_to_unit(
    X: Float[Array, "N 2"], *, degrees: bool = True
) -> Float[Array, "N 3"]:
    """Unit vectors in R³ for ``(lon, lat)`` points.

    `functax.geometry.lonlat_to_unit` with kernellib's ``(N, 2)`` check, its
    default of degrees, and integer inputs promoted to the default float.

    Args:
        X: ``(N, 2)`` longitude/latitude.
        degrees: Whether ``X`` is in degrees (else radians).

    Returns:
        ``(N, 3)`` unit vectors $(\\cos\\phi\\cos\\lambda, \\cos\\phi\\sin\\lambda,
        \\sin\\phi)$.

    Examples:
        >>> import jax.numpy as jnp
        >>> from kernellib.functional import lonlat_to_unit
        >>> (lonlat_to_unit(jnp.array([[90.0, 0.0]])).round(6) + 0.0).tolist()
        [[0.0, 1.0, 0.0]]
    """
    return fxg.lonlat_to_unit(_lonlat(X), unit="degrees" if degrees else "radians")


def _lonlat(X: Float[Array, "N 2"]) -> Float[Array, "N 2"]:
    """``X`` as a floating ``(N, 2)`` array of ``(lon, lat)`` rows."""
    X = jnp.asarray(X)
    if X.ndim != 2 or X.shape[-1] != 2:
        raise ValueError(f"X must be (N, 2) (lon, lat); got shape {X.shape}.")
    if not jnp.issubdtype(X.dtype, jnp.floating):
        X = X.astype(jnp.result_type(float))
    return X


def _chord_and_sum(
    U1: Float[Array, "N1 3"], U2: Float[Array, "N2 3"]
) -> tuple[Float[Array, "N1 N2"], Float[Array, "N1 N2"]]:
    """Squared norms of ``u - v`` and ``u + v`` for every pair."""
    diff = einx.subtract("n d, m d -> n m d", U1, U2)
    total = einx.add("n d, m d -> n m d", U1, U2)
    return (
        einx.sum("n m d -> n m", diff**2),
        einx.sum("n m d -> n m", total**2),
    )


def great_circle_distance(
    X1: Float[Array, "N1 2"],
    X2: Float[Array, "N2 2"],
    *,
    radius: float = 1.0,
    degrees: bool = True,
) -> Float[Array, "N1 N2"]:
    r"""Pairwise great-circle distance $R\,\theta$ between ``(lon, lat)`` points.

    $\theta$ is the angle between the two points,
    `geophysix.earth.great_circle_distance` on the unit sphere: the spherical
    case of Vincenty's formula, accurate from coincident points to antipodes,
    with a zero gradient where the two points coincide.

    Args:
        X1: ``(N1, 2)`` longitude/latitude.
        X2: ``(N2, 2)`` longitude/latitude.
        radius: Sphere radius; the result is in its units. ``1.0`` gives the
            angle in radians, `EARTH_RADIUS_KM` kilometres.
        degrees: Whether the inputs are in degrees (else radians).

    Returns:
        ``(N1, N2)`` distances in ``[0, π·radius]``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from kernellib.functional import EARTH_RADIUS_KM, great_circle_distance
        >>> london = jnp.array([[-0.1278, 51.5074]])
        >>> paris = jnp.array([[2.3522, 48.8566]])
        >>> d = great_circle_distance(london, paris, radius=EARTH_RADIUS_KM)
        >>> round(float(d[0, 0]), 1)  # km
        343.6
    """
    # Imported here so that `import kernellib` does not load geophysix's array
    # backend (tests/test_imports.py).
    from geophysix.earth import great_circle_distance as sphere_distance, sphere

    X1, X2 = _lonlat(X1), _lonlat(X2)
    # θ for every pair: columns of X1 against rows of X2
    theta = sphere_distance(
        rearrange(X1[:, 0], "n -> n 1"),
        rearrange(X1[:, 1], "n -> n 1"),
        rearrange(X2[:, 0], "m -> 1 m"),
        rearrange(X2[:, 1], "m -> 1 m"),
        earth=sphere(1.0),
        degrees=degrees,
    )
    return radius * theta


def chordal_distance(
    X1: Float[Array, "N1 2"],
    X2: Float[Array, "N2 2"],
    *,
    radius: float = 1.0,
    degrees: bool = True,
) -> Float[Array, "N1 N2"]:
    r"""Pairwise chordal (straight-line, through the sphere) distance.

    $c = R\,\lVert u - v\rVert = 2R\sin(\theta/2)$, with $\theta$ the
    great-circle angle. It is a monotone function of $\theta$, so it orders
    neighbours exactly as great-circle distance does, and any Euclidean kernel
    of it is positive definite on the sphere (see `kernellib.Chordal`).

    Args:
        X1: ``(N1, 2)`` longitude/latitude.
        X2: ``(N2, 2)`` longitude/latitude.
        radius: Sphere radius; the result is in its units.
        degrees: Whether the inputs are in degrees (else radians).

    Returns:
        ``(N1, N2)`` distances in ``[0, 2·radius]``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from kernellib.functional import chordal_distance
        >>> X = jnp.array([[0.0, 0.0], [180.0, 0.0]])  # antipodes
        >>> chordal_distance(X, X).round(6).tolist()
        [[0.0, 2.0], [2.0, 0.0]]
    """
    chord2, _ = _chord_and_sum(
        lonlat_to_unit(X1, degrees=degrees), lonlat_to_unit(X2, degrees=degrees)
    )
    return radius * _safe_sqrt(chord2)


__all__ = [
    "EARTH_RADIUS_KM",
    "chordal_distance",
    "great_circle_distance",
    "lonlat_to_unit",
]

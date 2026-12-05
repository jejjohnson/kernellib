r"""Localisation matrices: a taper of the pairwise distance of two point sets."""

from __future__ import annotations

from collections.abc import Callable

from jaxtyping import Array, Float

from kernellib.functional._distances import _pairwise_sq_dist
from kernellib.functional._geo import _safe_sqrt
from kernellib.functional._tapers import gaspari_cohn


__all__ = ["localization_matrix"]


def _euclidean_distance(
    coords_a: Float[Array, "Na D"], coords_b: Float[Array, "Nb D"]
) -> Float[Array, "Na Nb"]:
    r"""Pairwise Euclidean distance $\lVert a_n - b_m \rVert$.

    The square root has a zero gradient at coincident points, where the
    distance is not differentiable.
    """
    return _safe_sqrt(_pairwise_sq_dist(coords_a, coords_b))


def localization_matrix(
    coords_a: Float[Array, "Na D"],
    coords_b: Float[Array, "Nb D"],
    c: float | Float[Array, ""],
    metric: Callable[
        [Float[Array, "Na D"], Float[Array, "Nb D"]], Float[Array, "Na Nb"]
    ] = _euclidean_distance,
) -> Float[Array, "Na Nb"]:
    r"""Pairwise Gaspari-Cohn taper $\rho(d(a_n, b_m); c)$ of two point sets.

    $$
    T_{nm} = \rho\bigl(d(a_n, b_m); c\bigr)
    $$

    with $\rho$ the `kernellib.functional.gaspari_cohn` taper of support
    radius $c$. An ensemble filter multiplies its sample covariances by it
    entrywise: with ``coords_a`` the state points and ``coords_b`` the
    observation points it is the state-observation taper, and with the
    observation points twice the observation-observation one.

    The result is dense. For a sparse tapered Gram of one point set, built
    from a neighbour search, use `tapered_operator` (Wendland tapers).

    Args:
        coords_a: First set of points $a_n$, one row per point.
        coords_b: Second set of points $b_m$, one row per point.
        c: Support radius of the taper; $T_{nm} = 0$ where
            $d(a_n, b_m) \ge c$.
        metric: Pairwise distance function $d$, returning one row per point
            of ``coords_a`` and one column per point of ``coords_b``. The
            default is the Euclidean distance; for ``(lon, lat)`` points pass
            `kernellib.functional.great_circle_distance`
            (`functools.partial` sets its ``radius``).

    Returns:
        ``(Na, Nb)`` localisation matrix, with entries in $[0, 1]$.

    Examples:
        The matrix of a point set with itself has a unit diagonal, and points
        further apart than the radius are decoupled:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> coords = jnp.array([[0.0], [1.0], [5.0]])
        >>> T = kl.localization_matrix(coords, coords, 2.0)
        >>> jnp.diag(T).tolist()
        [1.0, 1.0, 1.0]
        >>> float(T[0, 2])
        0.0

        Stations on the sphere, with the radius in kilometres:

        >>> import functools
        >>> from kernellib.functional import EARTH_RADIUS_KM, great_circle_distance
        >>> stations = jnp.array([[-0.1278, 51.5074], [2.3522, 48.8566]])
        >>> metric = functools.partial(
        ...     great_circle_distance, radius=EARTH_RADIUS_KM
        ... )
        >>> T = kl.localization_matrix(stations, stations, 1000.0, metric=metric)
        >>> round(float(T[0, 1]), 3)
        0.489
    """
    # d(aₙ, bₘ)
    distance = metric(coords_a, coords_b)
    # the taper of that distance
    return gaspari_cohn(distance, c)

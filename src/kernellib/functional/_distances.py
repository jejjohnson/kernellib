"""Lengthscale-scaled pairwise squared distances.

Private helper shared by every distance-based kernel in `kernellib.functional`.
The distances themselves come from `gaussx_linalg.stable_squared_distances`;
only the lengthscale is applied here.
"""

from __future__ import annotations

import gaussx_linalg
import jax.numpy as jnp
from jaxtyping import Array, Float


def _pairwise_sq_dist(
    X1: Float[Array, "N1 D"],
    X2: Float[Array, "N2 D"],
    lengthscale: Float[Array, ""] | Float[Array, " D"] | float = 1.0,
) -> Float[Array, "N1 N2"]:
    """Squared Euclidean distance matrix, optionally lengthscale-scaled.

    Two paths, chosen by the (statically known) rank of ``lengthscale``:

    * **Isotropic.** Take the distances of the raw coordinates and scale
      them afterwards.
    * **ARD.** Scale the inputs first, which is what supports a
      per-dimension lengthscale.

    Neither builds an ``(N1, N2, D)`` array. A kernel sees only differences,
    so inputs far from zero (dates in years, projected coordinates in metres)
    must give the same Gram as shifted ones, also in float32:

    * **Up to four dimensions** the coordinates are subtracted before they
      are squared, so every distance is right to round-off of the inputs.
    * **In more dimensions** the squares are multiplied out,
      ``‖x − c‖² + ‖x′ − c‖² − 2 (x − c)ᵀ(x′ − c)``, around a point ``c``
      of the data. A common offset cancels, but a separation far smaller
      than the spread of the points is still lost: about
      ``eps * spread²`` of a squared distance is round-off. Use float64
      there.

    The result does not depend on which argument is ``X1``, and its input
    derivatives at coincident points (the Hessian of a kernel expansion at
    its training points) are those of the exact squared distance.

    Args:
        X1: ``(N1, D)`` inputs.
        X2: ``(N2, D)`` inputs.
        lengthscale: Scalar (isotropic) or ``(D,)`` (ARD) lengthscale.

    Returns:
        ``(N1, N2)`` scaled squared distances.
    """
    if jnp.ndim(lengthscale) == 0:
        return _sq_dist(X1, X2) / lengthscale**2

    d = jnp.size(lengthscale)
    if X1.shape[-1] != d or X2.shape[-1] != d:
        raise ValueError(
            f"ARD lengthscale of size {d} requires both inputs to have that "
            f"many features; got X1 with {X1.shape[-1]} and X2 with "
            f"{X2.shape[-1]}. A singleton feature axis would broadcast "
            "silently and repeat one coordinate across every dimension."
        )
    return _sq_dist(X1 / lengthscale, X2 / lengthscale)


def _sq_dist(
    X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
) -> Float[Array, "N1 N2"]:
    """Unscaled squared distances, computed in the dtype of the inputs.

    gaussx would widen a float32 expansion to float64 where x64 is on; that
    doubles the memory of a Gram, so the inputs' own dtype is asked for.
    """
    dtype = jnp.result_type(X1, X2, float)
    return gaussx_linalg.stable_squared_distances(
        X1, X2, compute_dtype=dtype, accumulate_dtype=dtype
    )

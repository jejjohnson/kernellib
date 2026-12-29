"""Start values of a spectral mixture, from the periodogram of the data."""

from __future__ import annotations

import itertools
import math

import einx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from kernellib._einx import reduce
from kernellib._kernels._spectral_mixture import SpectralMixture


__all__ = ["spectral_mixture_start"]

# frequencies tried per 1 / (extent of the data), and the most frequencies tried
_OVERSAMPLING = 4
_MAX_FREQUENCIES = 200_000
# Bumps start this many 1 / (extent of the data) apart. A rhythm that forgets has a
# peak wider than one cell, and closer than this the search takes its flank for a
# rhythm of its own. On 40 simulated currents (eddies, inertial circles with a memory
# of 50 hours, a tide; 20 days) a fit from the start ended 5 or more nats below the
# best one found in 13 records with 2 cells, in 4 with 3 cells and in 2 with 4.
_SEPARATION = 3.0


def _highest_frequency(X: np.ndarray) -> np.ndarray:
    """Half a cycle per typical spacing, per column."""
    n, d = X.shape
    if d == 1:
        gaps = np.diff(np.unique(X[:, 0]))
        return np.array([0.5 / np.median(gaps)])
    # N scattered places have about N^(1/D) distinct positions along each axis
    return 0.5 * (n ** (1.0 / d) - 1.0) / np.ptp(X, axis=0)


def _frequency_grid(extent: np.ndarray, highest: np.ndarray) -> np.ndarray:
    """Half of the box ``|kappa_d| <= highest_d``; ``-kappa`` is the same wave."""
    steps = 1.0 / (_OVERSAMPLING * extent)
    counts = [math.floor(h / s + 1e-9) for h, s in zip(highest, steps, strict=True)]
    total = (counts[0] + 1) * math.prod(2 * c + 1 for c in counts[1:])
    if total > _MAX_FREQUENCIES:
        raise ValueError(
            f"The data cover {np.ceil(highest * extent).astype(int).tolist()} cycles "
            f"of the highest frequency, which takes {total} trial frequencies. Pass a "
            "lower max_frequency."
        )
    axes = [np.arange(counts[0] + 1) * steps[0]]
    axes += [
        np.arange(-c, c + 1) * s for c, s in zip(counts[1:], steps[1:], strict=True)
    ]
    grid = np.array(list(itertools.product(*axes)))
    # less than one cycle over the data is a trend, not a rhythm
    return grid[np.max(np.abs(grid) * extent, axis=1) >= 1.0 - 1e-9]


@jax.jit
def _wave_fits(
    X: Float[Array, "N D"], y: Float[Array, " N"], grid: Float[Array, "F D"]
) -> tuple[Float[Array, " F"], Float[Array, "F 2"]]:
    """The power of the least-squares wave at each frequency, and its two weights."""

    def fit(kappa):
        phase = 2.0 * jnp.pi * einx.dot("n d, d -> n", X, kappa)
        waves = jnp.stack([jnp.cos(phase), jnp.sin(phase)], axis=1)
        gram = einx.dot("n i, n j -> i j", waves, waves)
        # at the highest frequency of an even grid the sine is zero everywhere
        ridge = 1e-8 * jnp.trace(gram) * jnp.eye(2, dtype=X.dtype)
        moments = einx.dot("n i, n -> i", waves, y)
        weights = jnp.linalg.solve(gram + ridge, moments)
        return jnp.dot(weights, moments) / X.shape[0], weights

    return jax.lax.map(fit, grid, batch_size=256)


def spectral_mixture_start(
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    num_components: int,
    *,
    max_frequency: float | Float[Array, " D"] | None = None,
) -> SpectralMixture:
    r"""Propose the bumps of a `SpectralMixture` from irregular data.

    It fits a sine and a cosine at every frequency of a grid by least squares: the
    Lomb-Scargle periodogram, which takes gaps and uneven sampling, for any number
    of inputs. The highest peak becomes a bump, its wave is subtracted from the
    data, and the search repeats at least three cycles per extent of the data away,
    so that the flank of a wide peak is not taken for another rhythm. In two
    dimensions a peak has a wavelength and a direction.

    The bumps are narrow, one cycle over the extent of the data, and share the
    variance of ``y`` in proportion to their power. Fit from there; restarts are up
    to the caller. The function runs outside ``jit``.

    Args:
        X: Inputs, shape ``(N, D)``.
        y: Readings, shape ``(N,)``. Their mean is removed.
        num_components: Number of bumps ``Q``.
        max_frequency: Highest frequency tried per input, in cycles per unit of
            ``X``. By default half a cycle per median spacing for one input, and per
            $N^{-1/D}$ of the extent for more. Data with gaps have no exact limit, so
            set it if you know the shortest wave you look for.

    Returns:
        A `SpectralMixture` to start a fit from.

    Raises:
        ValueError: If the shapes disagree, an input or ``y`` doesn't vary, the
            grid gets too large, or it has fewer separate peaks than ``num_components``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> hours = jnp.arange(0.0, 720.0, 2.0)[:, None]
        >>> level = jnp.sin(2 * jnp.pi * hours[:, 0] / 12.42)
        >>> start = kl.spectral_mixture_start(hours, level, 1)
        >>> round(float(1 / start.frequencies[0, 0]), 1)
        12.4
    """
    # times 1.0: whole hours would round the frequencies to zero
    X, y = 1.0 * jnp.asarray(X), 1.0 * jnp.asarray(y)
    if X.ndim != 2 or y.shape != X.shape[:1]:
        raise ValueError(f"X must be (N, D) and y (N,); got {X.shape} and {y.shape}.")
    if num_components < 1:
        raise ValueError(f"num_components must be >= 1, got {num_components}.")
    places = np.asarray(X, dtype=np.float64)
    extent = np.ptp(places, axis=0)
    if np.any(extent <= 0):
        raise ValueError("Every input must take more than one value.")
    if max_frequency is None:
        highest = _highest_frequency(places)
    else:
        highest = np.broadcast_to(np.asarray(max_frequency, float), extent.shape)
    grid = _frequency_grid(extent, highest)

    # from the first place, so that dates in years keep their phase in float32
    centred = X - X[0]
    residual = y - jnp.mean(y)
    variance = jnp.mean(residual**2)
    if jnp.ptp(y) == 0:
        raise ValueError("The readings y must take more than one value.")
    trials = jnp.asarray(grid, dtype=X.dtype)
    free = np.ones(len(grid), dtype=bool)
    peaks, powers = [], []
    for _ in range(num_components):
        if not free.any():
            raise ValueError(
                f"Only {len(peaks)} separate peaks fit below max_frequency; ask for "
                "fewer components."
            )
        power, weights = _wave_fits(centred, residual, trials)
        best = int(np.argmax(np.where(free, np.asarray(power), -np.inf)))
        phase = 2.0 * jnp.pi * einx.dot("n d, d -> n", centred, trials[best])
        residual = (
            residual
            - weights[best, 0] * jnp.cos(phase)
            - weights[best, 1] * jnp.sin(phase)
        )
        peaks.append(grid[best])
        powers.append(power[best])
        # -kappa is the same wave
        for peak in (grid[best], -grid[best]):
            free &= np.max(np.abs(grid - peak) * extent, axis=1) >= _SEPARATION

    share = jnp.maximum(jnp.stack(powers), 1e-6 * variance)
    return SpectralMixture(
        variances=variance * share / reduce(share, "q ->", "sum"),
        frequencies=jnp.asarray(np.stack(peaks), dtype=X.dtype),
        bandwidths=jnp.asarray(
            np.broadcast_to(1.0 / extent, (num_components, X.shape[1])), dtype=X.dtype
        ),
    )

"""Fitting a feature-map template for the randomised dependence measures."""

from __future__ import annotations

import jax
from jaxtyping import Array, Float

from kernellib._kernels import AbstractKernel
from kernellib._spectral import AbstractFeatureMap


def _own_draw(approx: AbstractFeatureMap, which: int) -> AbstractFeatureMap:
    """``approx`` with half ``which`` of every ``key`` in it, nested maps included."""

    def split(path, leaf):
        is_key = getattr(path[-1], "name", None) == "key"
        return jax.random.split(leaf)[which] if is_key else leaf

    return jax.tree_util.tree_map_with_path(split, approx)


def _fit_pair(
    approx: AbstractFeatureMap,
    kernel_x: AbstractKernel,
    X: Float[Array, "N Dx"],
    kernel_y: AbstractKernel,
    Y: Float[Array, "N Dy"],
) -> tuple[Float[Array, "N Rx"], Float[Array, "N Ry"]]:
    """Features of ``X`` and ``Y`` from two independent fits of ``approx``.

    Each ``key`` in the map, or in the maps it is built from, is split in two,
    so the two approximations are independent draws.
    """
    return (
        _own_draw(approx, 0).fit(kernel_x, X)(X),
        _own_draw(approx, 1).fit(kernel_y, Y)(Y),
    )

r"""Features of a sum of kernels: the parts' columns side by side.

A field is often a sum, such as a season, a trend and eddies, and each part
has its own natural basis on its own input columns. For
$k(x, x') = \sum_j c_j\,k_j(x_{A_j}, x'_{A_j})$ with
$k_j \approx \phi_j^\top\phi_j$,

$$
\phi(x) = [\sqrt{c_1}\,\phi_1(x_{A_1}), \ldots, \sqrt{c_J}\,\phi_J(x_{A_J})],
\qquad
\phi(x)^\top\phi(x') = \sum_j c_j\,\phi_j(x_{A_j})^\top\phi_j(x'_{A_j}).
$$

`KroneckerFeatures` is the counterpart for a product.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from kernellib._kernels import AbstractKernel, ActiveDims, Scaled, Sum
from kernellib._spectral._base import AbstractFeatureMap


__all__ = ["SumFeatures"]


class _Part(NamedTuple):
    """One term ``scale * kernel(x[dims], x'[dims])``; ``dims=None`` is all columns."""

    scale: Float[Array, ""]
    kernel: AbstractKernel
    dims: tuple[int, ...] | None


def _parts(kernel: AbstractKernel) -> list[_Part]:
    """The terms of ``kernel``, with nested sums and scales written out."""
    if isinstance(kernel, Sum):
        return [part for k in kernel.kernels for part in _parts(k)]
    if isinstance(kernel, Scaled):
        return [p._replace(scale=kernel.scale * p.scale) for p in _parts(kernel.kernel)]
    if isinstance(kernel, ActiveDims):
        inner = _parts(kernel.kernel)
        if len(inner) > 1:
            return [_Part(jnp.asarray(1.0), kernel.kernel, kernel.dims)]
        dims = kernel.dims
        if inner[0].dims is not None:
            dims = tuple(dims[d] for d in inner[0].dims)
        return [inner[0]._replace(dims=dims)]
    return [_Part(jnp.asarray(1.0), kernel, None)]


def _select(
    X: Float[Array, "N D"], dims: tuple[int, ...] | None
) -> Float[Array, "N d"]:
    return X if dims is None else X[:, jnp.asarray(dims)]


class SumFeatures(AbstractFeatureMap):
    r"""Features of a sum of kernels, one feature map for each part.

    $$
    \phi(x) = [\sqrt{c_1}\,\phi_1(x_{A_1}), \ldots, \sqrt{c_J}\,\phi_J(x_{A_J})]
    \in \mathbb{R}^{\sum_j R_j}
    $$

    for $k(x, x') = \sum_j c_j\,k_j(x_{A_j}, x'_{A_j})$. The scales $c_j$ come
    from `Scaled` and the columns $A_j$ from `ActiveDims`; `fit` takes both
    apart and fits map $j$ to $k_j$ on its columns. Nested sums count as one
    long sum, in reading order. A sum inside an `ActiveDims` stays one part.

    A kernel with a single part takes one map, which is how a map that knows
    nothing of columns gets an `ActiveDims` kernel:
    ``SumFeatures(RandomFourierFeatures(256, key))``.

    The error of the Gram is the sum of the parts' errors, so parts with an
    exact map add none. The parts' hyperparameters and scales are read at call
    time and differentiable. Give two random maps two keys: with one key the
    parts draw the same numbers, and their errors no longer average out.

    Attributes:
        maps: One feature map per part, in the order of the sum.
        scales: The scale $c_j$ of each part, ``None`` before `fit`.
        dims: The columns $A_j$ of each part (static), ``None`` for a part on
            all columns.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> # columns: time in years, x and y
        >>> X = jax.random.uniform(jax.random.key(0), (6, 3))
        >>> season = kl.ActiveDims(kl.Periodic(period=1.0), dims=(0,))
        >>> eddies = kl.ActiveDims(kl.RBF(lengthscale=0.5), dims=(1, 2))
        >>> phi = kl.SumFeatures(
        ...     kl.PeriodicFeatures(8),
        ...     kl.LaplaceEigenfunctionFeatures(16, boundary_factor=2.0),
        ... ).fit(season + 0.5 * eddies, X)
        >>> phi(X).shape
        (6, 273)
        >>> K = (season + 0.5 * eddies)(X, X)
        >>> bool(jnp.allclose(phi.operator(X).as_matrix(), K, atol=1e-3))
        True
    """

    maps: tuple[AbstractFeatureMap, ...]
    scales: tuple[Float[Array, ""], ...] | None
    dims: tuple[tuple[int, ...] | None, ...] | None = eqx.field(static=True)

    def __init__(
        self,
        *maps: AbstractFeatureMap,
        scales: tuple[Float[Array, ""], ...] | None = None,
        dims: tuple[tuple[int, ...] | None, ...] | None = None,
    ) -> None:
        """Configure the map.

        Args:
            *maps: One feature map per part of the sum.
            scales: Set by `fit`.
            dims: Set by `fit`.
        """
        if not maps:
            raise ValueError("SumFeatures needs at least one feature map.")
        self.maps = tuple(maps)
        self.scales = scales
        self.dims = dims

    @property
    def is_fitted(self) -> bool:
        """Whether `fit` has been called."""
        return self.scales is not None

    def fit(self, kernel: AbstractKernel, X: Float[Array, "N D"]) -> SumFeatures:
        """Return a copy with each map fitted to its part of ``kernel``.

        Args:
            kernel: A sum with as many parts as there are maps.
            X: ``(N, D)`` inputs; each map sees the columns of its part.

        Raises:
            ValueError: If the numbers of parts and maps differ, or a part asks
                for a column that ``X`` doesn't have.
        """
        parts = _parts(kernel)
        if len(parts) != len(self.maps):
            names = ", ".join(type(p.kernel).__name__ for p in parts)
            raise ValueError(
                f"The kernel has {len(parts)} parts ({names}) and SumFeatures has "
                f"{len(self.maps)} maps; it needs one map per part."
            )
        width = X.shape[-1]
        for part in parts:
            if part.dims is not None and not all(
                -width <= d < width for d in part.dims
            ):
                raise ValueError(
                    f"ActiveDims has dims={part.dims}, but X has {width} columns."
                )
        return SumFeatures(
            *(
                m.fit(p.kernel, _select(X, p.dims))
                for m, p in zip(self.maps, parts, strict=True)
            ),
            scales=tuple(p.scale for p in parts),
            dims=tuple(p.dims for p in parts),
        )

    def features(self, X: Float[Array, "N D"]) -> Float[Array, "N R"]:
        r"""The parts' features $\sqrt{c_j}\,\phi_j(x_{A_j})$ side by side."""
        assert self.scales is not None and self.dims is not None
        blocks = []
        for m, scale, dims in zip(self.maps, self.scales, self.dims, strict=True):
            block = m(_select(X, dims))
            blocks.append(jnp.sqrt(scale).astype(block.dtype) * block)
        return jnp.concatenate(blocks, axis=-1)

r"""Derivative kernels: covariances of a GP's partial derivatives.

For $f \sim \mathcal{GP}(0, k)$,
$\operatorname{cov}(\partial_i f(x), \partial_j f(x')) =
\partial^2 k / \partial x_i \partial x'_j$. These kernels are autodiff of
`pairwise`, so they compose with `+`, `*`, `to_operator` and the solvers like
any other kernel. Derivatives of *functions* (a fitted predictor's
gradient, Hessian or Laplacian, a vector field's divergence or curl) are the
operators in `kernellib._derivatives`; a one-off derivative of `pairwise` is
`jax.grad`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from kernellib._einx import rearrange
from kernellib._kernels._base import AbstractKernel, AbstractPointwiseKernel


__all__ = ["Derivative", "DerivativeIndexed", "derivative_inputs"]


def _check_differentiable(
    kernel: AbstractKernel,
    name: str,
    dims: Collection[int | None] | None = None,
    orders: tuple[int, int] = (1, 1),
) -> None:
    """Reject kernels whose GP is not mean-square differentiable along ``dims``.

    ``None`` is all the columns.
    """
    if not kernel.is_pointwise:
        raise TypeError(
            f"{name} differentiates pairwise(x, y); {type(kernel).__name__} is "
            "Gram-only."
        )
    _reject_rough(kernel, name, orders)
    rough = [d for d in kernel._rough_dims if dims is None or d in dims]
    if rough:
        raise ValueError(
            f"{name}: the sample paths of {type(kernel).__name__} have no "
            f"derivative along column {rough[0]}."
        )


def _reject_rough(
    kernel: AbstractKernel, name: str, orders: tuple[int, int] = (1, 1)
) -> None:
    """Raise if a leaf of ``kernel`` is too rough at ``x = y``.

    ``orders`` counts the derivatives taken of the first and of the second
    argument; the GP needs the larger of them, ``order``.

    ``White``, ``Distance(exponent < 2)`` and ``Matern(nu <= order)`` have too few on
    the diagonal, so neither their GP sample paths nor a kernel expansion
    ``sum_i alpha_i k(x, x_i)`` (at ``x = x_i``) are differentiable that often.
    Autodiff gives no sign of it: a second derivative of ``Matern(nu=1.5)`` comes
    out as a variance of zero.
    """
    from kernellib._kernels._nonstationary import Distance
    from kernellib._kernels._stationary import Matern, White

    order = max(orders)
    stops = Matern | White | Distance | Derivative | DerivativeIndexed
    for leaf in jax.tree.leaves(kernel, is_leaf=lambda node: isinstance(node, stops)):
        if isinstance(leaf, Derivative | DerivativeIndexed):
            # what it holds loses the derivatives that it takes, too
            both = isinstance(leaf, DerivativeIndexed)
            dx = both or leaf.dx is not None
            dy = both or leaf.dy is not None
            _reject_rough(leaf.kernel, name, (orders[0] + dx, orders[1] + dy))
        rough = (
            isinstance(leaf, White)
            or (isinstance(leaf, Matern) and leaf.nu <= order)
            or (isinstance(leaf, Distance) and leaf.exponent < 2.0)
        )
        if not rough:
            continue
        detail = ""
        if isinstance(leaf, Matern):
            detail = f"(nu={leaf.nu})"
        elif isinstance(leaf, Distance):
            detail = f"(exponent={leaf.exponent})"
        which = "no derivative" if order == 1 else f"no derivative of order {order}"
        times = "" if order == 1 else f"{order} times "
        raise ValueError(
            f"{name} needs a GP that is {times}mean-square differentiable, but the "
            f"kernel contains {type(leaf).__name__}{detail}, whose sample paths have "
            f"{which}. Use Matern(nu >= {order + 0.5}), RBF or RationalQuadratic."
        )


class Derivative(AbstractPointwiseKernel):
    r"""$\partial_{x_i} \partial_{x'_j} k(x, x')$ for fixed input dimensions.

    ``dx`` differentiates the first argument, ``dy`` the second; ``None``
    leaves that argument undifferentiated. So
    ``Derivative(k, dx=i)`` is $\operatorname{cov}(\partial_i f(x), f(x'))$
    and ``Derivative(k, dx=i, dy=j)`` is
    $\operatorname{cov}(\partial_i f(x), \partial_j f(x'))$ (mlkernels'
    ``k.diff(i, j)``). Only ``dx = dy`` gives a PSD kernel on its own; the
    mixed blocks are cross-covariances for assembling a joint model (see
    `DerivativeIndexed`).

    The kernel must be pointwise and its GP mean-square differentiable
    (`RBF`, `RationalQuadratic`, `Matern` with ``nu >= 1.5``, `Periodic`,
    ...); `Matern(nu=0.5)` and `White` raise.

    **Second derivatives.** Nest it: ``Derivative(Derivative(k, dx=i), dx=i)`` is
    $\operatorname{cov}(\partial_i^2 f(x), f(x'))$, and the kernel must then be
    twice mean-square differentiable (`Matern` with ``nu >= 2.5``). A sum of such
    kernels is a Laplacian, which is how readings of vorticity enter a model of sea
    level: $\zeta = (g / f_c) \nabla^2 \eta$.

    Attributes:
        kernel: The kernel to differentiate.
        dx: Input dimension of the first argument, or ``None``.
        dy: Input dimension of the second argument, or ``None``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.Derivative(kl.RBF(lengthscale=0.5), dx=0, dy=0)
        >>> x = jnp.zeros(1)
        >>> float(k.pairwise(x, x))  # variance of f': sigma^2 / l^2
        4.0

        Sea level against the Laplacian of sea level, in two dimensions:

        >>> eta = kl.RBF(lengthscale=1.0)
        >>> d2 = [kl.Derivative(kl.Derivative(eta, dy=i), dy=i) for i in (0, 1)]
        >>> cross = d2[0] + d2[1]
        >>> place = jnp.zeros((1, 2))
        >>> float(cross(place, place)[0, 0])  # -D sigma^2 / l^2
        -2.0
    """

    kernel: AbstractKernel
    dx: int | None = eqx.field(default=None, static=True)
    dy: int | None = eqx.field(default=None, static=True)

    def __check_init__(self) -> None:
        if self.dx is None and self.dy is None:
            raise ValueError("Derivative needs dx, dy or both.")
        dims = (self.dx, self.dy)
        orders = (int(self.dx is not None), int(self.dy is not None))
        _check_differentiable(self.kernel, "Derivative", dims, orders)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        for dim in (self.dx, self.dy):
            if dim is not None and not 0 <= dim < x.shape[-1]:
                raise ValueError(
                    f"Derivative dimension {dim} is out of range for "
                    f"{x.shape[-1]}-dimensional inputs."
                )
        f = self.kernel.pairwise
        if self.dx is not None:
            f = _partial(f, argnum=0, dim=self.dx)
        if self.dy is not None:
            f = _partial(f, argnum=1, dim=self.dy)
        return f(x, y)

    @property
    def is_psd(self) -> bool:
        # One-sided and mixed (dx != dy) blocks are cross-covariances, not
        # covariances: their Gram is not even symmetric.
        return self.dx is not None and self.dx == self.dy and self.kernel.is_psd

    @property
    def is_stationary(self) -> bool:
        return self.kernel.is_stationary


def _partial(f, argnum: int, dim: int):
    grad = jax.grad(f, argnums=argnum)
    return lambda x, y: grad(x, y)[dim]


class DerivativeIndexed(AbstractPointwiseKernel):
    r"""Joint covariance of a GP's values and partial derivatives.

    Each input row is ``[x, i]``: a location and what is observed there,
    ``i = -1`` for $f(x)$ and ``i = d`` for $\partial_d f(x)$. The kernel is

    $$
    k([x, i], [x', j]) = \operatorname{cov}(\partial_i f(x), \partial_j f(x')),
    $$

    with $\partial_{-1}$ the identity, so one Gram over mixed rows is the
    covariance of any combination of value and gradient observations (all
    partials, some partials, or none at some points). Build the rows with
    `derivative_inputs`. It keeps the ``(N1, N2)`` Gram contract, so it
    composes with `to_operator`, the solvers and noise like any kernel.

    Each entry evaluates the ``(D + 1) x (D + 1)`` block of value, gradient
    and cross-Hessian and picks one element, ``O(D^2)`` per pair. With all the
    partials at all the points, `gram_blocks` computes each block once.

    Attributes:
        kernel: The kernel of $f$; pointwise, mean-square differentiable.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X = jnp.array([[0.0], [0.5]])
        >>> Xa = kl.derivative_inputs(X)  # values, then d/dx_0
        >>> Xa.shape
        (4, 2)
        >>> K = kl.DerivativeIndexed(kl.RBF(lengthscale=0.5))(Xa, Xa)
        >>> float(K[2, 2])  # var f'(0) = 1 / l^2
        4.0
    """

    kernel: AbstractKernel

    def __check_init__(self) -> None:
        _check_differentiable(self.kernel, "DerivativeIndexed", ())

    def pairwise(
        self, x: Float[Array, " D1"], y: Float[Array, " D1"]
    ) -> Float[Array, ""]:
        block = _value_gradient_block(self.kernel.pairwise, x[:-1], y[:-1])
        i = jnp.round(x[-1]).astype(jnp.int32) + 1
        j = jnp.round(y[-1]).astype(jnp.int32) + 1
        for dim in self.kernel._rough_dims:
            i = eqx.error_if(
                i,
                (i == dim + 1) | (j == dim + 1),
                f"DerivativeIndexed: the sample paths of {type(self.kernel).__name__} "
                f"have no derivative along column {dim}.",
            )
        return block[i, j]

    def gram_blocks(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
        *,
        values: bool = True,
    ) -> Float[Array, "N1*D1 N2*D1"]:
        """The Gram matrix with every partial (and the value) at every point.

        It equals ``self(derivative_inputs(X1), derivative_inputs(X2))`` and
        builds the block of each pair of points once, where ``__call__`` builds it
        once per entry of the block: ``(D + 1) ** 2`` times less kernel work, 9
        times in two dimensions.

        Args:
            X1: Locations, shape ``(N1, D)``, without the column of kinds.
            X2: Locations, shape ``(N2, D)``.
            values: Whether the values are observed next to the partials, as in
                `derivative_inputs`.

        Returns:
            Rows and columns blocked by kind, in the order of
            `derivative_inputs`: all values (if ``values``), then all partials
            along the first input, and so on. ``D1`` is ``D + 1``, or ``D``
            without values.

        Raises:
            ValueError: If the sample paths have no derivative along some input.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> X = jnp.array([[0.0, 0.0], [0.5, 1.0]])
            >>> kernel = kl.DerivativeIndexed(kl.RBF())
            >>> rows = kl.derivative_inputs(X)
            >>> bool(jnp.allclose(kernel.gram_blocks(X, X), kernel(rows, rows)))
            True
        """
        _check_differentiable(self.kernel, "DerivativeIndexed.gram_blocks")
        first = 0 if values else 1

        def block(x, y):
            return _value_gradient_block(self.kernel.pairwise, x, y)[first:, first:]

        blocks = jax.vmap(lambda x: jax.vmap(lambda y: block(x, y))(X2))(X1)
        return rearrange(blocks, "n m i j -> (i n) (j m)")

    @property
    def is_psd(self) -> bool:
        return self.kernel.is_psd


def _value_gradient_block(f, x: Float[Array, " D"], y: Float[Array, " D"]):
    """``[[k, ∂_y k], [∂_x k, ∂_x ∂_y k]]``, shape ``(D + 1, D + 1)``."""
    value = f(x, y)
    gx = jax.grad(f, argnums=0)(x, y)
    gy = jax.grad(f, argnums=1)(x, y)
    hxy = jax.jacfwd(jax.grad(f, argnums=0), argnums=1)(x, y)
    top = jnp.concatenate([rearrange(value, " -> 1"), gy])
    bottom = jnp.concatenate([rearrange(gx, "d -> d 1"), hxy], axis=1)
    return jnp.concatenate([rearrange(top, "d -> 1 d"), bottom], axis=0)


def derivative_inputs(
    X: Float[Array, "N D"],
    dims: Sequence[int] | None = None,
    *,
    values: bool = True,
) -> Float[Array, "M D1"]:
    """Rows ``[x, i]`` for `DerivativeIndexed`: values, then partials.

    Args:
        X: Locations, shape ``(N, D)``.
        dims: Partial derivatives observed at every location; all ``D`` by
            default, ``()`` for none.
        values: Whether the values $f(x)$ are observed too.

    Returns:
        ``(M, D + 1)`` rows, blocked by kind: the ``N`` value rows (if
        ``values``) first, then ``N`` rows per entry of ``dims``, in order.
        Order observations the same way.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> kl.derivative_inputs(jnp.zeros((3, 2)), dims=[1]).shape
        (6, 3)
    """
    n, d = X.shape
    dims = tuple(range(d)) if dims is None else tuple(dims)
    if any(not 0 <= i < d for i in dims):
        raise ValueError(f"dims must lie in [0, {d}), got {dims}.")
    kinds = ((-1,) if values else ()) + dims
    if not kinds:
        raise ValueError("derivative_inputs needs values=True or some dims.")
    return jnp.concatenate(
        [
            jnp.concatenate([X, jnp.full((n, 1), i, dtype=X.dtype)], axis=1)
            for i in kinds
        ]
    )

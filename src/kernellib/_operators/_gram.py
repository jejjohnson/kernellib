"""The Gram matrix ``K(X, X)`` of a kernel object, applied and read by blocks."""

from __future__ import annotations

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int, Num

from kernellib._einx import einsum, rearrange
from kernellib._kernels._base import AbstractKernel
from kernellib._operators._bridge import _tags


class GramOperator(lx.AbstractLinearOperator):
    r"""``K(X, X)`` of any kernel, without noise, with rows that can be missing.

    $$
    A = M K M, \qquad M = \mathrm{diag}(\text{mask})
    $$

    The matrix is never formed. A product evaluates ``block_size`` rows of ``K``
    at a time, ``O(block_size * N)`` memory, and each row is recomputed on the
    backward pass, so a gradient in the hyperparameters needs no more.

    What sets it apart from `ImplicitKernelOperator`:

    - It holds the kernel object, so Gram-only kernels work and its array
      hyperparameters are leaves.
    - It has **no noise term**. Add the diagonal with `gram_plus_diagonal`:
      ``gaussx_linalg.split_diagonal`` then gives a preconditioner ``K`` and the
      diagonal apart, and the diagonal can be traced and differ by row.
    - A ``mask`` switches rows off at a fixed shape. Sea surface temperature under
      clouds has another set of pixels each day; with a mask the code compiles
      once.

    Products have the dtype of ``X``, whatever the dtype of a hyperparameter, or
    the default float dtype if ``X`` holds integers, such as the nodes of a graph.
    For a batch of point sets, ``jax.vmap`` over the operator.

    Args:
        kernel: Any kernel.
        X: Inputs, shape ``(N, D)``.
        mask: ``True`` for the rows that exist, or ``None`` for all of them. The rows
            and columns of the others are zero, also where ``X`` is NaN.
        block_size: Rows of ``K`` evaluated per step.

    Raises:
        ValueError: If ``X`` is not a matrix, ``mask`` does not have shape ``(N,)``
            or ``block_size < 1``.

    Examples:
        A solve with a missing row equals the solve on the rows that exist:

        >>> import einx
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X = einx.id("n -> n 1", jnp.linspace(0.0, 1.0, 5))
        >>> y = jnp.array([0.1, 0.5, 9.0, 0.2, 0.3])  # the third reading is bad
        >>> mask = jnp.array([True, True, False, True, True])
        >>> kernel = kl.RBF(lengthscale=0.3)
        >>> A = kl.gram_plus_diagonal(kernel, X, 0.1, mask=mask)
        >>> x = gaussx_linalg.solve(A, jnp.where(mask, y, 0.0))
        >>> x_seen = gaussx_linalg.solve(
        ...     kl.gram_plus_diagonal(kernel, X[mask], 0.1), y[mask]
        ... )
        >>> bool(jnp.allclose(x[mask], x_seen, atol=1e-4))
        True
    """

    kernel: AbstractKernel
    X: Num[Array, "N D"]
    mask: Bool[Array, " N"] | None
    block_size: int = eqx.field(static=True)
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractKernel,
        X: Num[Array, "N D"],
        *,
        mask: Bool[Array, " N"] | None = None,
        block_size: int = 256,
    ) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must have shape (N, D), got {X.shape}.")
        if mask is not None and mask.shape != X.shape[:1]:
            raise ValueError(f"mask must have shape {X.shape[:1]}, got {mask.shape}.")
        if block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {block_size}.")
        self.kernel = kernel
        if mask is None:
            self.X = X
        else:
            # The product still evaluates a missing row, and 0 * NaN is NaN
            usable = einx.logical_or("n, n d -> n d", mask, jnp.isfinite(X))
            self.X = jnp.where(usable, X, 0)
        self.mask = mask
        self.block_size = block_size
        self.tags = _tags(kernel)

    def _keep(self, values: Float[Array, " N"]) -> Float[Array, " N"]:
        """``M v``: zero where a row is missing."""
        return values if self.mask is None else jnp.where(self.mask, values, 0.0)

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        """Compute ``M K M v``, ``block_size`` rows at a time."""
        if vector.shape[0] == 0:
            return jnp.zeros(0, _float_dtype(self.X))
        # A NaN in a missing row must not reach the product
        vector = self._keep(vector)
        # K v = K(X, X)^T v, K being symmetric
        weights = rearrange(vector, "n -> 1 n")
        product = weighted_cross(
            self.kernel, weights, self.X, self.X, block_size=self.block_size
        )
        return self._keep(product[0])

    def as_matrix(self) -> Float[Array, "N N"]:
        """Materialize ``M K M`` (for debugging and small problems)."""
        rows = jnp.arange(self.X.shape[0])
        return gaussx_linalg.submatrix(self, rows, rows)

    def transpose(self) -> GramOperator:
        return self

    def in_structure(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(self.X.shape[:1], _float_dtype(self.X))

    def out_structure(self) -> jax.ShapeDtypeStruct:
        return self.in_structure()


def gram_plus_diagonal(
    kernel: AbstractKernel,
    X: Num[Array, "N D"],
    diagonal: float | Float[Array, ""] | Float[Array, " N"],
    *,
    mask: Bool[Array, " N"] | None = None,
    block_size: int = 256,
) -> lx.AbstractLinearOperator:
    r"""``K(X, X) + diag(d)`` as the sum of a `GramOperator` and a diagonal.

    ``gaussx_linalg.split_diagonal`` reads the two parts back, which gaussx's
    preconditioners and log-determinants use to treat ``K`` as low rank and ``d``
    exactly.

    With a ``mask``, the diagonal of a missing row is 1. The matrix is then the one
    of the observed rows next to an identity, so a solve with a right-hand side that
    is zero there, and the log-determinant, equal those of the observed rows alone.

    Args:
        kernel: Any kernel.
        X: Inputs, shape ``(N, D)``.
        diagonal: ``d``, one number or one per row, such as a noise variance; may be
            traced.
        mask: ``True`` for the rows that exist, or ``None`` for all of them.
        block_size: Rows of ``K`` evaluated per step.

    Returns:
        The sum, tagged symmetric, and positive semidefinite if the kernel is.

    Examples:
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X = jnp.array([[0.0], [1.0], [2.0]])
        >>> A = kl.gram_plus_diagonal(kl.RBF(), X, jnp.array([0.1, 0.2, 0.3]))
        >>> split = gaussx_linalg.split_diagonal(A)
        >>> [round(float(d), 1) for d in split.diagonal]
        [0.1, 0.2, 0.3]
    """
    gram = GramOperator(kernel, X, mask=mask, block_size=block_size)
    shift = jnp.asarray(diagonal, dtype=_float_dtype(X))
    if mask is not None:
        shift = jnp.where(mask, shift, 1.0)
    if shift.ndim == 0:
        noise = lx.IdentityLinearOperator(gram.in_structure()) * shift
    else:
        noise = lx.DiagonalLinearOperator(shift)
    return lx.TaggedLinearOperator(gram + noise, gram.tags)


def weighted_cross(
    kernel: AbstractKernel,
    weights: Float[Array, "J N"],
    X1: Num[Array, "N D"],
    X2: Num[Array, "M D"],
    *,
    block_size: int = 256,
) -> Float[Array, "J M"]:
    r"""``W K(X1, X2)``: weighted sums over the rows of ``X1``, without the matrix.

    Row ``j`` of ``W`` holds one set of weights, such as the average of a field over
    one satellite footprint. ``block_size`` columns of ``K`` are evaluated at a time,
    ``O(N * block_size)`` memory, and each is recomputed on the backward pass.

    Args:
        kernel: Any kernel, pointwise or Gram-only.
        weights: ``W``, shape ``(J, N)``.
        X1: Row inputs, shape ``(N, D)``.
        X2: Column inputs, shape ``(M, D)``.
        block_size: Columns of ``K`` evaluated per step.

    Returns:
        ``W K(X1, X2)``, shape ``(J, M)``, in the dtype of ``X2`` (the
        default float dtype if it holds integers).

    Examples:
        The covariance of the mean over three points with the field at two others:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X1, X2 = jnp.array([[0.0], [0.5], [1.0]]), jnp.array([[0.5], [2.0]])
        >>> W = jnp.full((1, 3), 1 / 3)
        >>> K = kl.RBF()(X1, X2)
        >>> sums = kl.weighted_cross(kl.RBF(), W, X1, X2)
        >>> bool(jnp.allclose(sums, W @ K))
        True
    """
    dtype = _float_dtype(X2)
    if 0 in weights.shape or X2.shape[0] == 0:
        # einx, inside the kernels, rejects zero-length axes
        return jnp.zeros((weights.shape[0], X2.shape[0]), dtype)
    weights = weights.astype(dtype)

    # A float64 hyperparameter must not change the dtype inside a lineax solve.
    @jax.checkpoint
    def column(x: Num[Array, " D"]) -> Float[Array, " J"]:
        # k(x, X1) = k(X1, x): one row is about twice as fast to differentiate
        cross = kernel(rearrange(x, "d -> 1 d"), X1)[0].astype(dtype)
        return einsum(weights, cross, "j n, n -> j")

    columns = jax.lax.map(column, X2, batch_size=min(block_size, X2.shape[0]))
    return rearrange(columns, "m j -> j m")


def _float_dtype(X: Num[Array, "N D"]) -> jnp.dtype:
    """The dtype of kernel values at ``X``: integers must not round them."""
    inexact = jnp.issubdtype(X.dtype, jnp.inexact)
    return X.dtype if inexact else jnp.result_type(float)


def _outer_and(rows: Bool[Array, " R"], cols: Bool[Array, " C"]) -> Bool[Array, "R C"]:
    """Whether row ``r`` and column ``c`` both exist."""
    return einx.logical_and("r, c -> r c", rows, cols)


@lx.diagonal.register(GramOperator)
def _(operator: GramOperator) -> Float[Array, " N"]:
    dtype = _float_dtype(operator.X)
    return operator._keep(operator.kernel.diag(operator.X).astype(dtype))


@lx.tridiagonal.register(GramOperator)
def _(
    operator: GramOperator,
) -> tuple[Float[Array, " N"], Float[Array, " N-1"], Float[Array, " N-1"]]:
    def neighbours(index: Int[Array, ""]) -> Float[Array, ""]:
        # K_{n, n+1}, a 1 x 1 block
        row, col = jnp.atleast_1d(index), jnp.atleast_1d(index + 1)
        return gaussx_linalg.submatrix(operator, row, col)[0, 0]

    # K is symmetric, so the lower and upper bands agree
    band = jax.vmap(neighbours)(jnp.arange(operator.X.shape[0] - 1))
    return lx.diagonal(operator), band, band


@gaussx_linalg.submatrix.register(GramOperator)
def _(
    operator: GramOperator, row_idx: Int[Array, " R"], col_idx: Int[Array, " C"]
) -> Float[Array, "R C"]:
    X, dtype = operator.X, _float_dtype(operator.X)
    if row_idx.shape[0] == 0 or col_idx.shape[0] == 0:
        # einx, inside the kernels, rejects zero-length axes
        return jnp.zeros((row_idx.shape[0], col_idx.shape[0]), dtype)
    block = operator.kernel(X[row_idx], X[col_idx]).astype(dtype)
    if operator.mask is None:
        return block
    return jnp.where(
        _outer_and(operator.mask[row_idx], operator.mask[col_idx]), block, 0.0
    )

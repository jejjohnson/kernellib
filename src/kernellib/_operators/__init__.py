"""Kernel linear operators, moved from gaussx.

Every operator here is a `lineax.AbstractLinearOperator`, so it plugs into
`gaussx_linalg.solve`, `gaussx_linalg.logdet` and every gaussx solver strategy
unchanged:
those dispatch on lineax's structural predicates, which are registered below.
"""

from __future__ import annotations

import gaussx_linalg
import jax
import lineax as lx
from jaxtyping import Array, Float, Int

from kernellib._operators._batched import (
    batched_kernel_matvec,
    batched_kernel_rmatvec,
)
from kernellib._operators._bridge import (
    to_cross_operator,
    to_functax_kernel,
    to_operator,
)
from kernellib._operators._fastfood import (
    FastFoodParams,
    fastfood_features,
    fastfood_frequencies,
    fastfood_operator,
    fastfood_params,
    hadamard_transform,
)
from kernellib._operators._gram import (
    GramOperator,
    gram_plus_diagonal,
    weighted_cross,
)
from kernellib._operators._implicit import ImplicitKernelOperator
from kernellib._operators._implicit_cross import (
    ImplicitCrossKernelOperator,
    _TransposedCrossKernelOperator,
    implicit_cross_kernel,
)
from kernellib._operators._kernel import KernelOperator
from kernellib._operators._low_rank import nystrom_operator, rff_operator
from kernellib._operators._utils import vmap_over_batch_dims


# ---------------------------------------------------------------------------
# lineax predicate registrations
#
# Carried over unchanged from gaussx's ``_operators/__init__.py``. lineax
# 0.1.1 made every structural predicate a required dispatch, and
# ``lineax.linearise`` is registered only for lineax's own classes, so
# without these the operators fail under ``lineax.CG`` and are misread by
# gaussx's strategies. Symmetry and definiteness come from the operator's
# tags; no kernel operator claims diagonal, tridiagonal, triangular or
# unit-diagonal structure.
# ---------------------------------------------------------------------------

_KERNEL_OPERATORS = (
    GramOperator,
    KernelOperator,
    ImplicitKernelOperator,
    ImplicitCrossKernelOperator,
    _TransposedCrossKernelOperator,
)

for _cls in _KERNEL_OPERATORS:
    lx.is_symmetric.register(_cls)(lambda operator: lx.symmetric_tag in operator.tags)
    lx.is_positive_semidefinite.register(_cls)(
        lambda operator: lx.positive_semidefinite_tag in operator.tags
    )
    lx.is_negative_semidefinite.register(_cls)(
        lambda operator: lx.negative_semidefinite_tag in operator.tags
    )
    lx.is_diagonal.register(_cls)(lambda _operator: False)
    lx.is_tridiagonal.register(_cls)(lambda _operator: False)
    lx.has_unit_diagonal.register(_cls)(lambda _operator: False)
    lx.is_lower_triangular.register(_cls)(lambda _operator: False)
    lx.is_upper_triangular.register(_cls)(lambda _operator: False)
    lx.linearise.register(_cls)(lambda operator: operator)
    # A kernel matrix is real, so its conjugate is the operator itself. The
    # operators are already matrix-free and concrete, so ``materialise`` is
    # the operator too (as lineax does for ``FunctionLinearOperator``);
    # neither forms the dense matrix. ``lineax.LSMR`` needs both.
    lx.conj.register(_cls)(lambda operator: operator)
    lx.materialise.register(_cls)(lambda operator: operator)

del _cls


# ---------------------------------------------------------------------------
# lineax.diagonal
#
# gaussx's partial-Cholesky preconditioner (``PreconditionedCGSolver``) reads
# ``lx.diagonal(operator)``, which lineax only implements for its own classes.
# gaussx never registered it for the kernel operators, so preconditioned CG
# on them raised ``NotImplementedError`` from gaussx 0.1.0 on. The diagonal
# of ``K(A, B)`` is ``k(A[i], B[i])`` for ``i < min(N, M)``: exact, O(N), and
# equal to ``jnp.diagonal(op.as_matrix())`` without materializing anything.
# ---------------------------------------------------------------------------


def _kernel_diag(kernel_fn, params, has_params, A, B, batch_shape):
    n = min(A.shape[-2], B.shape[-2])

    def single(a, b):
        if has_params:
            return jax.vmap(lambda x, y: kernel_fn(params, x, y))(a[:n], b[:n])
        return jax.vmap(kernel_fn)(a[:n], b[:n])

    return vmap_over_batch_dims(single, len(batch_shape))(A, B)


@lx.diagonal.register(ImplicitKernelOperator)
def _(operator: ImplicitKernelOperator):
    diag = _kernel_diag(
        operator.kernel_fn,
        operator.params,
        operator._has_params,
        operator.X,
        operator.X,
        operator._batch_shape,
    )
    return diag + operator.noise_var


@lx.diagonal.register(KernelOperator)
def _(operator: KernelOperator):
    return _kernel_diag(
        operator.kernel_fn,
        operator.params,
        True,
        operator.X1,
        operator.X2,
        operator._batch_shape,
    )


@lx.diagonal.register(ImplicitCrossKernelOperator)
def _(operator: ImplicitCrossKernelOperator):
    return _kernel_diag(
        operator.kernel_fn,
        operator.params,
        operator._has_params,
        operator.X_data,
        operator.X_inducing,
        operator._batch_shape,
    )


@lx.diagonal.register(_TransposedCrossKernelOperator)
def _(operator: _TransposedCrossKernelOperator):
    parent = operator._parent
    return _kernel_diag(
        parent.kernel_fn,
        parent.params,
        parent._has_params,
        parent.X_inducing,
        parent.X_data,
        parent._batch_shape,
    )


# ---------------------------------------------------------------------------
# gaussx_linalg.submatrix
#
# ``K[I, J]`` is ``k(A[I], B[J])``: R x C kernel evaluations. Without a rule of
# its own gaussx materializes the whole matrix first, and
# ``gaussx_linalg.StochasticDualDescentSolver``, which reads a few rows per
# step, refuses the operator.
# ---------------------------------------------------------------------------


def _kernel_block(kernel_fn, params, has_params, A, B, row_idx, col_idx):
    if A.ndim > 2:
        raise ValueError(
            "submatrix reads one kernel matrix, and this operator holds a batch of "
            f"them, with points of shape {A.shape}; vmap over the operator instead."
        )

    def entry(x, y):
        return kernel_fn(params, x, y) if has_params else kernel_fn(x, y)

    return jax.vmap(lambda x: jax.vmap(lambda y: entry(x, y))(B[col_idx]))(A[row_idx])


@gaussx_linalg.submatrix.register(ImplicitKernelOperator)
def _(
    operator: ImplicitKernelOperator,
    row_idx: Int[Array, " R"],
    col_idx: Int[Array, " C"],
) -> Float[Array, "R C"]:
    block = _kernel_block(
        operator.kernel_fn,
        operator.params,
        operator._has_params,
        operator.X,
        operator.X,
        row_idx,
        col_idx,
    )
    if operator.noise_var == 0.0:
        return block
    # the fused noise sits where a row meets its own column
    size = operator.X.shape[-2]
    # broadcast and not einx, which rejects an empty index list
    is_diagonal = (row_idx % size)[:, None] == (col_idx % size)[None, :]
    return block + operator.noise_var * is_diagonal


@gaussx_linalg.submatrix.register(KernelOperator)
def _(
    operator: KernelOperator, row_idx: Int[Array, " R"], col_idx: Int[Array, " C"]
) -> Float[Array, "R C"]:
    return _kernel_block(
        operator.kernel_fn,
        operator.params,
        True,
        operator.X1,
        operator.X2,
        row_idx,
        col_idx,
    )


@gaussx_linalg.submatrix.register(ImplicitCrossKernelOperator)
def _(
    operator: ImplicitCrossKernelOperator,
    row_idx: Int[Array, " R"],
    col_idx: Int[Array, " C"],
) -> Float[Array, "R C"]:
    return _kernel_block(
        operator.kernel_fn,
        operator.params,
        operator._has_params,
        operator.X_data,
        operator.X_inducing,
        row_idx,
        col_idx,
    )


__all__ = [
    "FastFoodParams",
    "GramOperator",
    "ImplicitCrossKernelOperator",
    "ImplicitKernelOperator",
    "KernelOperator",
    "batched_kernel_matvec",
    "batched_kernel_rmatvec",
    "fastfood_features",
    "fastfood_frequencies",
    "fastfood_operator",
    "fastfood_params",
    "gram_plus_diagonal",
    "hadamard_transform",
    "implicit_cross_kernel",
    "nystrom_operator",
    "rff_operator",
    "to_cross_operator",
    "to_functax_kernel",
    "to_operator",
    "weighted_cross",
]

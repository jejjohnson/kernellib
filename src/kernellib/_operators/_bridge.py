"""The bridge from kernel objects to gaussx-compatible linear operators.

This is how kernellib inherits scale: after ``to_operator``, everything is
lineax / gaussx (``gaussx_linalg.solve``, ``gaussx_linalg.logdet``, the solver
strategies).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Literal

import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from kernellib._kernels._base import AbstractKernel, GramParts
from kernellib._operators._implicit import ImplicitKernelOperator
from kernellib._operators._implicit_cross import ImplicitCrossKernelOperator


__all__ = [
    "to_cross_operator",
    "to_functax_kernel",
    "to_operator",
]

_PSD_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
_SYM_TAGS = frozenset({lx.symmetric_tag})


def _tags(kernel: AbstractKernel, stacklevel: int = 3) -> frozenset:
    """The operator tags for ``kernel``'s Gram; warns if it is not PSD.

    A positive-semidefinite tag is a claim gaussx trusts (Cholesky paths), so
    a kernel with ``is_psd == False`` (`Tanh`, or a composite containing it)
    gets the symmetric tag only.
    """
    if kernel.is_psd:
        return _PSD_TAGS
    warnings.warn(
        f"{type(kernel).__name__} is not positive semidefinite in general; "
        "the operator is tagged symmetric only. Add a ridge larger than "
        "-lambda_min(K) before a Cholesky-type solve.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return _SYM_TAGS


def _split(kernel: AbstractKernel):
    """``(kernel_fn, params)`` for the implicit operators.

    The array leaves become ``params``, so the operators' custom JVPs
    differentiate through the hyperparameters; the static rest is closed over.
    """
    if not kernel.is_pointwise:
        raise TypeError(
            f"implicit=True needs a pointwise kernel; {type(kernel).__name__} "
            "is Gram-only. Use implicit=False to materialise the Gram matrix."
        )
    params, static = eqx.partition(kernel, eqx.is_array)

    def kernel_fn(p, x, y):
        return eqx.combine(p, static).pairwise(x, y)

    return kernel_fn, params


def to_operator(
    kernel: AbstractKernel,
    X: Float[Array, "N D"],
    *,
    noise: float | Float[Array, ""] | None = None,
    implicit: bool = False,
    structure: Literal["auto", "dense"] = "auto",
) -> lx.AbstractLinearOperator:
    r"""``K(X, X) (+ noise * I)`` as a symmetric, PSD-tagged linear operator.

    A kernel with ``is_psd == False`` (`Tanh`, or a `Sum` / `Product`
    containing it) emits a `UserWarning` and gets the symmetric tag only: a
    false PSD tag would send gaussx down Cholesky paths that fail or
    silently mis-solve.

    With ``structure="auto"`` (default), a kernel whose Gram is diagonal
    and/or low-rank keeps that structure: `White` becomes a
    `lineax.DiagonalLinearOperator`, and `Constant`, `Linear` and their
    `Sum` / `Scaled` / `ActiveDims` / `Warped` combinations with `White`
    become one `gaussx_linalg.LowRankUpdate` on a diagonal base, which
    `gaussx_linalg.solve` and `gaussx_linalg.logdet` handle by Woodbury in
    ``O(N R^2)``. Any part without
    such structure (``RBF``, ``Product``, ...) makes the whole Gram dense.
    A pure low-rank Gram (no `White`, no ``noise``) is singular for
    ``R < N``; add noise before solving with it.

    `White` is taken as observation noise, ``sigma^2 I``. That differs from
    its dense Gram only when ``X`` repeats a row, where the dense delta on
    locations also correlates the repeats.

    Args:
        kernel: Any kernel. ``implicit=True`` needs a pointwise one.
        X: Inputs, shape ``(N, D)``.
        noise: Optional diagonal noise variance added to the kernel.
        implicit: ``False`` (default) builds the Gram operator eagerly (see
            ``structure``). ``True`` returns a matrix-free
            `ImplicitKernelOperator` with ``O(N)`` memory per matvec and the
            noise fused in; gradients reach the kernel's hyperparameters
            through its custom JVP.
        structure: ``"auto"`` keeps diagonal / low-rank structure where the
            kernel has it; ``"dense"`` always materialises a
            `lineax.MatrixLinearOperator`. Ignored when ``implicit=True``.

    Returns:
        A square ``(N, N)`` operator for use with `gaussx_linalg.solve` and friends.

    Raises:
        TypeError: If ``implicit=True`` and the kernel is Gram-only, or if
            ``implicit=True`` and ``noise`` is a traced value. The implicit
            operator stores its noise as a static Python float, so it cannot
            be jitted over or differentiated; use ``implicit=False`` for that.

    Examples:
        >>> import einx
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X = einx.id("n -> n 1", jnp.linspace(0.0, 1.0, 5))
        >>> K = kl.to_operator(kl.RBF(lengthscale=0.3), X, noise=0.1, implicit=True)
        >>> gaussx_linalg.solve(K, jnp.ones(5)).shape
        (5,)
    """
    tags = _tags(kernel)
    if not implicit:
        if structure not in ("auto", "dense"):
            raise ValueError(f"structure must be 'auto' or 'dense', got {structure!r}.")
        parts = kernel._gram_structure(X) if structure == "auto" else None
        if parts is not None:
            return _structured_operator(parts, X, noise, tags)
        K = kernel(X, X)
        if noise is not None:
            K = K + noise * jnp.eye(X.shape[0], dtype=K.dtype)
        return lx.MatrixLinearOperator(K, tags)
    kernel_fn, params = _split(kernel)
    try:
        noise_var = 0.0 if noise is None else float(noise)
    except jax.errors.ConcretizationTypeError as err:
        raise TypeError(
            "implicit=True needs a concrete noise value: ImplicitKernelOperator "
            "stores noise_var as a static float. Use implicit=False to trace "
            "or differentiate the noise."
        ) from err
    return ImplicitKernelOperator(kernel_fn, X, noise_var, params=params, tags=tags)


def _structured_operator(
    parts: GramParts,
    X: Float[Array, "N D"],
    noise: float | Float[Array, ""] | None,
    tags: frozenset = _PSD_TAGS,
) -> lx.AbstractLinearOperator:
    """``diag(δ) + U diag(w) Uᵀ (+ noise I)`` as a diagonal or low-rank operator."""
    n = X.shape[0]
    arrays = [
        a for a in (parts.diagonal, parts.factors, parts.weights) if a is not None
    ]
    dtype = jnp.result_type(X, *arrays, *([] if noise is None else [noise]))
    diagonal = jnp.zeros(n, dtype=dtype)
    if parts.diagonal is not None:
        diagonal = diagonal + parts.diagonal
    if noise is not None:
        diagonal = diagonal + noise
    base = lx.DiagonalLinearOperator(diagonal)
    if parts.factors is None:
        return lx.TaggedLinearOperator(base, tags)
    assert parts.weights is not None
    U = parts.factors.astype(dtype)
    # The weights go on V with d = 1: gaussx's Woodbury capacitance inverts
    # d, and a zero weight (Linear's default bias) would make it infinite,
    # while folding sqrt(w) into both factors has an infinite gradient at 0.
    V = U * parts.weights.astype(dtype)
    return gaussx_linalg.LowRankUpdate(
        base=base, U=U, d=jnp.ones(U.shape[1], dtype=dtype), V=V, tags=tags
    )


def to_cross_operator(
    kernel: AbstractKernel,
    X1: Float[Array, "N D"],
    X2: Float[Array, "M D"],
    *,
    implicit: bool = False,
    batch_size: int = 1024,
) -> lx.AbstractLinearOperator:
    """``K(X1, X2)`` as a rectangular linear operator.

    Args:
        kernel: Any kernel. ``implicit=True`` needs a pointwise one.
        X1: Row inputs, shape ``(N, D)``.
        X2: Column inputs, shape ``(M, D)``.
        implicit: ``False`` (default) materialises the matrix. ``True``
            returns a matrix-free `ImplicitCrossKernelOperator` processing
            ``batch_size`` rows per step.
        batch_size: Rows per step for the implicit operator.

    Returns:
        An ``(N, M)`` operator.

    Raises:
        TypeError: If ``implicit=True`` and the kernel is Gram-only.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> X, Z = jnp.zeros((6, 2)), jnp.ones((3, 2))
        >>> kl.to_cross_operator(kl.RBF(), X, Z, implicit=True).mv(
        ...     jnp.ones(3)
        ... ).shape
        (6,)
    """
    if not implicit:
        return lx.MatrixLinearOperator(kernel(X1, X2))
    kernel_fn, params = _split(kernel)
    return ImplicitCrossKernelOperator(kernel_fn, X1, X2, batch_size, params=params)


class _FunctaxKernel(eqx.Module):
    """A kernellib kernel as functax's ``k(targets, sources) -> (M, N)``.

    The kernel is a field, so its array hyperparameters stay pytree leaves of
    the functax scheme (differentiable, as in `_split`) and the rest is static.
    """

    kernel: AbstractKernel

    def __call__(
        self, targets: Float[Array, "M D"], sources: Float[Array, "N D"]
    ) -> Float[Array, "M N"]:
        return self.kernel(targets, sources)


def to_functax_kernel(
    kernel: AbstractKernel,
) -> Callable[[Float[Array, "M D"], Float[Array, "N D"]], Float[Array, "M N"]]:
    r"""``kernel`` as the callable functax's kernel schemes take.

    functax's `functax.interp.RBF` and `functax.interp.Kriging` accept any
    ``k(targets, sources)`` returning the ``(M, N)`` cross-kernel
    $K_{ij} = k(x^*_i, x_j)$ (functax's ``Kernel`` protocol); functax cannot
    import kernellib, so the adapter lives here. The result is an
    `equinox.Module` holding ``kernel``: its array hyperparameters are leaves,
    so gradients reach them through a functax plan, and any kernel works,
    pointwise or Gram-only.

    Args:
        kernel: Any kernel.

    Returns:
        A callable ``(X1, X2) -> kernel(X1, X2)``, shapes ``(M, D), (N, D)
        -> (M, N)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> from functax.geometry import Points
        >>> from functax.interp import RBF
        >>> X = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        >>> k = kl.to_functax_kernel(kl.RBF(lengthscale=0.5))
        >>> k(X, X[:2]).shape
        (4, 2)
        >>> plan = RBF(k).plan(Points(X), Points(X))
        >>> y = jnp.array([1.0, 2.0, 3.0, 5.0])
        >>> bool(jnp.allclose(plan(y), y, atol=1e-5))  # interpolates the data
        True
    """
    return _FunctaxKernel(kernel)

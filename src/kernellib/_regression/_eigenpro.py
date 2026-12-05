"""EigenPro spectral preconditioning for kernel SGD."""

from __future__ import annotations

from collections.abc import Callable

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float, Int

from kernellib._einx import einsum, reduce
from kernellib._operators._implicit import ImplicitKernelOperator
from kernellib._operators._kernel import KernelOperator


# Number of rows held in memory at once when streaming the residual
# kernel diagonal estimate; chosen empirically so that ``CHUNK * m``
# stays well under typical GPU memory.
_RESIDUAL_CHUNK: int = 256


class EigenProPreconditioner(eqx.Module):
    r"""Spectral correction state for EigenPro kernel SGD.

    Stores the top eigenspace of ``K_mm / m`` on a subsample and the
    corresponding EigenPro correction weights.

    Attributes:
        V: Top eigenvectors of ``K_mm / m``, shape ``(m, k)``.
        D: Correction weights, shape ``(k,)``.
        subsample_indices: Indices used for the subsample, shape ``(m,)``.
        max_eigenvalue: Largest eigenvalue of ``K_mm / m``.
        beta: Maximum residual kernel diagonal used for the step size.
    """

    V: Float[Array, "m k"]
    D: Float[Array, " k"]
    subsample_indices: Int[Array, " m"]
    max_eigenvalue: Float[Array, ""]
    beta: Float[Array, ""]


def eigenpro_preconditioner(
    kernel_op: lx.AbstractLinearOperator,
    *,
    subsample_size: int = 4000,
    n_components: int = 100,
    alpha: float = 0.95,
    key: jax.Array | None = None,
    subsample_indices: Int[Array, " m"] | None = None,
) -> EigenProPreconditioner:
    r"""Build an EigenPro spectral preconditioner from a kernel operator.

    The helper samples ``m`` rows/columns, eigendecomposes ``K_mm / m``, and
    stores the top-``k`` eigenspace correction
    ``D_i = (1 - (λ_{k+1} / λ_i)^α) / λ_i``.

    Args:
        kernel_op: Square kernel linear operator.
        subsample_size: Number of points in the eigendecomposition subsample.
        n_components: Number of leading eigenvectors to keep.
        alpha: Spectral decay exponent in ``(0, 1]``.
        key: Optional PRNG key. If omitted, the first ``subsample_size`` points
            are used deterministically.
        subsample_indices: The subsample itself, shape ``(subsample_size,)``,
            e.g. from `select_landmarks`; overrides ``key``.

    Returns:
        EigenPro preconditioner state for kernel SGD.
    """

    if subsample_size <= 1:
        raise ValueError("subsample_size must be greater than 1.")
    if n_components <= 0:
        raise ValueError("n_components must be positive.")
    if n_components >= subsample_size:
        raise ValueError("n_components must be smaller than subsample_size.")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1].")
    if not lx.is_symmetric(kernel_op):
        raise ValueError(
            "kernel_op must be symmetric (tag with ``lx.symmetric_tag`` or "
            "``lx.positive_semidefinite_tag``). EigenPro relies on K_mm and "
            "the data-side diagonal coming from the same symmetric kernel."
        )

    in_shape = kernel_op.in_structure().shape
    out_shape = kernel_op.out_structure().shape
    if len(in_shape) != 1 or len(out_shape) != 1 or in_shape != out_shape:
        raise ValueError("kernel_op must be an unbatched square operator.")

    n = in_shape[0]
    if subsample_size > n:
        raise ValueError("subsample_size cannot exceed the operator size.")

    if subsample_indices is None:
        subsample_indices = _subsample_indices(n, subsample_size, key)
    elif subsample_indices.shape != (subsample_size,):
        raise ValueError(
            f"subsample_indices must have shape ({subsample_size},), got "
            f"{subsample_indices.shape}."
        )
    K_mm = _subsample_matrix(kernel_op, subsample_indices)
    m = K_mm.shape[0]
    K_mm_scaled = gaussx_linalg.symmetrize(K_mm) / m

    # Dense eigendecomposition of the (already materialised) m x m matrix.
    # A Lanczos run of only n_components + 1 steps converges the leading
    # eigenpairs but not the trailing ones, and the tail eigenvalue sets
    # every correction weight, so an inaccurate one over-damps the spectrum.
    eigvals_all, eigvecs = jnp.linalg.eigh(K_mm_scaled)
    eigvals_all = eigvals_all[::-1]
    eigvecs = eigvecs[:, ::-1]

    top_eigvals = eigvals_all[:n_components]
    tail_eigenvalue = eigvals_all[n_components]
    eps = jnp.finfo(K_mm.dtype).eps
    safe_top_eigvals = jnp.maximum(top_eigvals, eps)
    safe_tail_eigenvalue = jnp.maximum(tail_eigenvalue, eps)
    ratio = jnp.minimum(safe_tail_eigenvalue / safe_top_eigvals, 1.0)
    weights = (1.0 - ratio**alpha) / safe_top_eigvals

    V = eigvecs[:, :n_components]
    beta = _residual_kernel_diagonal(kernel_op, subsample_indices, V, weights)

    return EigenProPreconditioner(
        V=V,
        D=weights,
        subsample_indices=subsample_indices,
        max_eigenvalue=safe_top_eigvals[0],
        beta=beta,
    )


def eigenpro_step_size(
    precond: EigenProPreconditioner,
    batch_size: int | Float[Array, ""],
) -> Float[Array, ""]:
    r"""Return the EigenPro preconditioned step size for a batch size.

    ``batch_size`` may be a Python int or a scalar JAX array; the
    function is JIT-friendly with either. Non-positive batch sizes raise
    (eagerly when ``batch_size`` is a Python int; traced via
    ``eqx.error_if`` when it is a JAX array).

    Args:
        precond: The EigenPro preconditioner. The step size is Ma & Belkin's
            ``b / beta`` below the critical batch size ``beta / lambda_P`` and
            ``2 b / (beta + (b - 1) lambda_P)`` above it, with ``beta`` the
            preconditioned kernel diagonal and ``lambda_P`` the top
            eigenvalue of the preconditioned operator.
        batch_size: Mini-batch size, as a Python int or scalar JAX array.

    Returns:
        Scalar preconditioned step size.

    Raises:
        ValueError: If ``batch_size`` is a Python int below 1.
    """
    if isinstance(batch_size, int) and batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    batch = jnp.asarray(batch_size, dtype=precond.beta.dtype)
    batch = eqx.error_if(batch, batch < 1.0, "batch_size must be >= 1.")
    beta = precond.beta
    # The top eigenvalue of the *preconditioned* operator, lambda_1 r_1 with
    # r_1 = 1 - D_1 lambda_1 (lambda_i r_i decreases in i, so it is the
    # largest); the unpreconditioned lambda_1 would give plain SGD's step.
    top = precond.max_eigenvalue
    eps = jnp.finfo(beta.dtype).eps
    lambda_1 = top * jnp.clip(1.0 - precond.D[0] * top, eps, 1.0)
    return jnp.where(
        batch < beta / lambda_1,
        batch / beta,
        (2.0 * batch) / (beta + (batch - 1.0) * lambda_1),
    )


def eigenpro_correction(
    precond: EigenProPreconditioner,
    K_batch_sub: Float[Array, "B m"],
    gradient: Float[Array, "B C"],
    step_size: float | Float[Array, ""],
) -> Float[Array, "m C"]:
    r"""Compute the EigenPro eigenspace correction for one SGD mini-batch.

    ``step_size`` may be a Python float or a scalar JAX array. Passing a
    JAX scalar avoids recompilation under ``jax.jit`` when the value
    changes between training steps.

    Args:
        precond: The EigenPro preconditioner carrying the top eigenvectors
            ``V`` and spectral weights ``D``.
        K_batch_sub: Kernel block between the mini-batch and the subsampled
            points, shape ``(B, m)``.
        gradient: Per-example gradients for the mini-batch, shape ``(B, C)``.
        step_size: Scalar step size, as a Python float or scalar JAX array.

    Returns:
        Eigenspace correction over the subsampled points, shape ``(m, C)``.
    """
    step_size_arr = jnp.asarray(step_size, dtype=gradient.dtype)
    projected_gradient = einsum(
        precond.V,
        einsum(K_batch_sub, gradient, "b m, b ... -> m ..."),
        "m k, m ... -> k ...",
    )
    weighted_gradient = einx.multiply(
        "k, k ... -> k ...", precond.D, projected_gradient
    )
    return step_size_arr * (precond.V @ weighted_gradient)


def _subsample_indices(
    n: int,
    subsample_size: int,
    key: jax.Array | None,
) -> Int[Array, " m"]:
    if key is None:
        return jnp.arange(subsample_size)
    return jr.choice(key, n, shape=(subsample_size,), replace=False)


def _subsample_matrix(
    kernel_op: lx.AbstractLinearOperator,
    subsample_indices: Int[Array, " m"],
) -> Float[Array, "m m"]:
    if isinstance(kernel_op, ImplicitKernelOperator):
        X_sub = kernel_op.X[subsample_indices]
        K_mm = _implicit_kernel_matrix(kernel_op, X_sub, X_sub)
        if kernel_op.noise_var != 0.0:
            K_mm = K_mm + kernel_op.noise_var * jnp.eye(
                subsample_indices.shape[0], dtype=K_mm.dtype
            )
        return K_mm

    if isinstance(kernel_op, KernelOperator):
        X1_sub = kernel_op.X1[subsample_indices]
        X2_sub = kernel_op.X2[subsample_indices]
        return _kernel_operator_matrix(kernel_op, X1_sub, X2_sub)

    K = kernel_op.as_matrix()
    return K[jnp.ix_(subsample_indices, subsample_indices)]


def _cross_kernel_matrix(
    kernel_op: lx.AbstractLinearOperator,
    subsample_indices: Int[Array, " m"],
) -> Float[Array, "N m"]:
    if isinstance(kernel_op, ImplicitKernelOperator):
        X_sub = kernel_op.X[subsample_indices]
        K_nm = _implicit_kernel_matrix(kernel_op, kernel_op.X, X_sub)
        if kernel_op.noise_var != 0.0:
            noise = jnp.zeros_like(K_nm)
            noise = noise.at[
                subsample_indices, jnp.arange(subsample_indices.shape[0])
            ].set(kernel_op.noise_var)
            K_nm = K_nm + noise
        return K_nm

    if isinstance(kernel_op, KernelOperator):
        X2_sub = kernel_op.X2[subsample_indices]
        return _kernel_operator_matrix(kernel_op, kernel_op.X1, X2_sub)

    K = kernel_op.as_matrix()
    return K[:, subsample_indices]


def _kernel_diagonal(kernel_op: lx.AbstractLinearOperator) -> Float[Array, " N"]:
    if isinstance(kernel_op, ImplicitKernelOperator):
        diag = jax.vmap(
            lambda x: (
                kernel_op.kernel_fn(kernel_op.params, x, x)
                if kernel_op.params is not None
                else kernel_op.kernel_fn(x, x)
            )
        )(kernel_op.X)
        if kernel_op.noise_var != 0.0:
            diag = diag + kernel_op.noise_var
        return diag

    if isinstance(kernel_op, KernelOperator):
        return jax.vmap(lambda x1, x2: kernel_op.kernel_fn(kernel_op.params, x1, x2))(
            kernel_op.X1, kernel_op.X2
        )

    return jnp.diag(kernel_op.as_matrix())


def _residual_kernel_diagonal(
    kernel_op: lx.AbstractLinearOperator,
    subsample_indices: Int[Array, " m"],
    V: Float[Array, "m k"],
    weights: Float[Array, " k"],
) -> Float[Array, ""]:
    """Estimate ``β = max_x k_P(x, x)``, the preconditioned kernel's diagonal.

    With ``e_i(x) = K_xm V_i / sqrt(m λ_i)`` the RKHS-normalised Nyström
    eigenfunctions, preconditioning removes a fraction ``1 - r_i`` of each,
    so ``k_P(x, x) = k(x, x) - Σ_i (1 - r_i) e_i(x)^2
    = k(x, x) - Σ_i D_i (K_xm V_i)^2 / m`` with ``D_i = (1 - r_i) / λ_i``
    the correction weights.

    Streams the cross-kernel matrix in row-chunks (``_RESIDUAL_CHUNK``
    rows at a time) so we never hold the full ``(N, m)`` ``K_nm`` in
    memory at once — important for typical EigenPro settings where
    ``N`` can be 10^6+ and ``m ≈ 4000``. The chunks run in a
    ``jax.lax.scan``, so the traced program does not grow with ``N``.
    """
    m = subsample_indices.shape[0]
    diag = _kernel_diagonal(kernel_op)
    n = diag.shape[0]
    dtype = V.dtype

    chunk = min(_RESIDUAL_CHUNK, n)
    n_chunks = -(-n // chunk)
    n_pad = n_chunks * chunk - n
    # Padded rows get a -inf diagonal, so they never win the max.
    diag = jnp.pad(diag, (0, n_pad), constant_values=-jnp.inf)
    # Dispatch on the operator type once, outside the loop.
    rows = _cross_kernel_row_fn(kernel_op, subsample_indices, chunk, n_pad)

    def chunk_max(
        max_so_far: Float[Array, ""], start: Int[Array, ""]
    ) -> tuple[Float[Array, ""], None]:
        # Build only K_{x_chunk, m} — never the full K_nm.
        K_chunk = rows(start)
        projections = K_chunk @ V  # (chunk, k)
        removed = reduce(weights * projections**2, "c k -> c", "sum") / m
        chunk_residual = jax.lax.dynamic_slice_in_dim(diag, start, chunk) - removed
        return jnp.maximum(max_so_far, jnp.max(chunk_residual)), None

    init = jnp.asarray(-jnp.inf, dtype=dtype)
    starts = jnp.arange(n_chunks) * chunk
    max_residual, _ = jax.lax.scan(chunk_max, init, starts)
    eps = jnp.finfo(dtype).eps
    return jnp.maximum(max_residual, eps)


def _cross_kernel_row_fn(
    kernel_op: lx.AbstractLinearOperator,
    subsample_indices: Int[Array, " m"],
    chunk: int,
    n_pad: int,
) -> Callable[[Int[Array, ""]], Float[Array, "chunk m"]]:
    """Return ``start -> K[start:start+chunk, subsample]`` over zero-padded rows.

    The inputs are padded by ``n_pad`` rows so that every chunk has the
    static size ``chunk``; the padded rows' values are discarded by the
    caller.
    """
    if isinstance(kernel_op, ImplicitKernelOperator):
        X = jnp.pad(kernel_op.X, ((0, n_pad), (0, 0)))
        X_sub = kernel_op.X[subsample_indices]

        def implicit_rows(start: Int[Array, ""]) -> Float[Array, "chunk m"]:
            X_rows = jax.lax.dynamic_slice_in_dim(X, start, chunk)
            K_block = _implicit_kernel_matrix(kernel_op, X_rows, X_sub)
            if kernel_op.noise_var != 0.0:
                row_idx = start + jnp.arange(chunk)
                mask = einx.equal("c, m -> c m", row_idx, subsample_indices)
                K_block = K_block + kernel_op.noise_var * mask.astype(K_block.dtype)
            return K_block

        return implicit_rows

    if isinstance(kernel_op, KernelOperator):
        X1 = jnp.pad(kernel_op.X1, ((0, n_pad), (0, 0)))
        X2_sub = kernel_op.X2[subsample_indices]

        def operator_rows(start: Int[Array, ""]) -> Float[Array, "chunk m"]:
            X1_rows = jax.lax.dynamic_slice_in_dim(X1, start, chunk)
            return _kernel_operator_matrix(kernel_op, X1_rows, X2_sub)

        return operator_rows

    # Dense fallback: materialise once, slice. Acceptable because the
    # streaming branch is the one that matters for matrix-free kernels.
    K_nm = jnp.pad(kernel_op.as_matrix()[:, subsample_indices], ((0, n_pad), (0, 0)))

    def dense_rows(start: Int[Array, ""]) -> Float[Array, "chunk m"]:
        return jax.lax.dynamic_slice_in_dim(K_nm, start, chunk)

    return dense_rows


def _implicit_kernel_matrix(
    kernel_op: ImplicitKernelOperator,
    X1: Float[Array, "N D"],
    X2: Float[Array, "M D"],
) -> Float[Array, "N M"]:
    if kernel_op.params is not None:
        return jax.vmap(
            lambda x_i: jax.vmap(
                lambda x_j: kernel_op.kernel_fn(kernel_op.params, x_i, x_j)
            )(X2)
        )(X1)
    return jax.vmap(
        lambda x_i: jax.vmap(lambda x_j: kernel_op.kernel_fn(x_i, x_j))(X2)
    )(X1)


def _kernel_operator_matrix(
    kernel_op: KernelOperator,
    X1: Float[Array, "N D"],
    X2: Float[Array, "M D"],
) -> Float[Array, "N M"]:
    return jax.vmap(
        lambda x_i: jax.vmap(
            lambda x_j: kernel_op.kernel_fn(kernel_op.params, x_i, x_j)
        )(X2)
    )(X1)

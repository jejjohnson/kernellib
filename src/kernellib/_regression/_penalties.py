r"""Quadratic penalties for `KRR`: dependence (HSIC) and graph smoothness.

`KRR` with a penalty operator $M$ minimises
$\frac1l\|J(y - K\alpha)\|^2 + \lambda\,\alpha^\top K\alpha
+ \mu\,\alpha^\top K M K\alpha$. These build $M$ for the two common cases.

- `hsic_penalty`: $M = H K_s H / n^2$, so the penalty is the biased HSIC
  between the predictions $f = K\alpha$ (under a linear kernel) and protected
  attributes $S$. That is fair kernel learning (Pérez-Suay et al., 2017).
- `laplacian_penalty`: $M = L / n^2$, so the penalty is the smoothness
  $f^\top L f$ along a graph, given as a dense adjacency or as a sparse
  `AbstractGraph`. That is Laplacian-regularised least squares (Belkin,
  Niyogi & Sindhwani, 2006).
"""

from __future__ import annotations

from typing import Literal

import gaussx_linalg
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from kernellib._einx import rearrange
from kernellib._graph._laplacian import graph_laplacian
from kernellib._graph._types import AbstractGraph
from kernellib._kernels import AbstractKernel, Linear
from kernellib._spectral import AbstractFeatureMap
from kernellib.functional._statistics import _centre_columns, _double_centre


__all__ = ["hsic_penalty", "laplacian_penalty"]


def hsic_penalty(
    kernel: AbstractKernel,
    S: Float[Array, "N P"],
    *,
    approx: AbstractFeatureMap | None = None,
) -> lx.AbstractLinearOperator:
    r"""The HSIC penalty operator $M = H K_s H / n^2$ on protected attributes.

    With it, $\alpha^\top K M K \alpha$ is the biased HSIC between the
    predictions $f = K\alpha$ (under a linear kernel) and ``S`` under
    ``kernel``, so `KRR` pushes its predictions towards independence from
    ``S`` as ``penalty_weight`` grows.

    When $K_s$ has an exact low-rank form, the result is a pure low-rank
    `gaussx_linalg.LowRankUpdate` (zero diagonal base), which `KRR` solves by
    Woodbury at the cost of ``r + 1`` ordinary KRR solves:

    - a `Linear` kernel: $H K_s H = v\,H S S^\top H$ (the bias cancels under
      centring), so ``r = P``, the number of attributes;
    - ``approx``: a feature map fitted on ``S``, $K_s \approx \Phi\Phi^\top$.

    Any other kernel gives a dense ``N x N`` operator.

    Args:
        kernel: Kernel on the protected attributes.
        S: Protected attributes, shape ``(N, P)``, aligned with the training
            inputs.
        approx: Optional unfitted feature map for a low-rank $K_s$.

    Returns:
        The penalty operator $M$, shape ``(N, N)``.

    Examples:
        >>> import jax
        >>> import kernellib as kl
        >>> S = jax.random.normal(jax.random.key(0), (50, 2))
        >>> M = kl.hsic_penalty(kl.Linear(), S)
        >>> M.U.shape  # rank 2: Woodbury in KRR
        (50, 2)
    """
    S = jnp.asarray(S)
    if S.ndim == 1:
        S = rearrange(S, "n -> n 1")
    n = S.shape[0]
    if approx is not None or isinstance(kernel, Linear):
        if approx is not None:
            Phi = approx.fit(kernel, S)(S)
            variance = 1.0
        else:
            assert isinstance(kernel, Linear)
            Phi = S
            variance = kernel.variance
        # Integer or boolean attributes: work in floats, so a fractional
        # variance is not truncated.
        Q = _centre_columns(jnp.asarray(Phi, dtype=jnp.result_type(Phi, float))) / n
        weights = jnp.full(Q.shape[1], variance, dtype=Q.dtype)
        zero = lx.DiagonalLinearOperator(jnp.zeros(n, dtype=Q.dtype))
        return gaussx_linalg.LowRankUpdate(
            base=zero,
            U=Q,
            d=weights,
            V=Q,
            tags=frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
        )
    return lx.MatrixLinearOperator(
        _double_centre(kernel(S, S)) / n**2,
        frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}),
    )


def laplacian_penalty(
    W: Float[Array, "N N"] | AbstractGraph,
    *,
    normalization: Literal["unnormalized", "symmetric"] = "unnormalized",
) -> lx.AbstractLinearOperator:
    r"""The graph-smoothness penalty operator $M = L / n^2$.

    With it, $\alpha^\top K M K \alpha = f^\top L f / n^2$ for
    $f = K\alpha$: the Dirichlet energy
    $\tfrac12\sum_{ij} W_{ij}(f_i - f_j)^2$ of the predictions on the graph,
    which is Laplacian-regularised least squares when combined with `KRR`'s
    ``mask`` for unlabelled points.

    A dense adjacency gives a dense ``N x N`` operator. A graph (e.g. from
    `knn_graph`) gives its sparse Laplacian operator, scaled, so no
    ``N x N`` matrix is materialised and each matvec costs O(nnz): a
    `gaussx_linalg.SparseOperator` in general, or the scaled Kronecker sum of a
    face-connected `GridGraph`'s unnormalised Laplacian.

    Args:
        W: The graph over the training points: a symmetric, non-negative
            adjacency matrix (e.g. from `adjacency_matrix`) or an
            `AbstractGraph`.
        normalization: ``"unnormalized"`` ($L = D - W$, the default) or
            ``"symmetric"``.

    Returns:
        The penalty operator $M$, shape ``(N, N)``, tagged symmetric and
        positive semidefinite.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> W = jnp.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        >>> f = jnp.array([1.0, 2.0, 4.0])
        >>> float(f @ kl.laplacian_penalty(W).mv(f) * 3**2)  # (1-2)^2 + (2-4)^2
        5.0
        >>> graph = kl.graph_from_adjacency(W)  # the same graph, sparse
        >>> float(f @ kl.laplacian_penalty(graph).mv(f) * 3**2)
        5.0
    """
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    if isinstance(W, AbstractGraph):
        n = W.n_nodes
        L_op = W.laplacian_operator(normalization)
        if isinstance(L_op, gaussx_linalg.SparseOperator):
            return gaussx_linalg.SparseOperator(
                L_op.values / n**2, L_op.pattern, tags=tags
            )
        return lx.TaggedLinearOperator(L_op / n**2, tags)
    n = W.shape[0]
    L = graph_laplacian(W, normalization)
    return lx.MatrixLinearOperator(L / n**2, tags)

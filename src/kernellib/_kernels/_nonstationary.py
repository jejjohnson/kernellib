"""Non-stationary kernels: linear, polynomial, tanh, distance-induced, labels.

Linear and polynomial defaults match pyrox-gp; pyrox-gp has no tanh kernel.
"""

from __future__ import annotations

import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from kernellib._einx import einsum, reduce
from kernellib._kernels._base import AbstractPointwiseKernel, GaussianInput, GramParts
from kernellib.functional import _nonstationary as _f


__all__ = [
    "Distance",
    "Index",
    "Linear",
    "Polynomial",
    "SphericalLinear",
    "Tanh",
]


class Linear(AbstractPointwiseKernel):
    r"""Linear kernel, ``k(x, x') = sigma^2 x^T x' + b``.

    Attributes:
        variance: Scalar multiplier on the dot product.
        bias: Scalar additive bias.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> x = jnp.array([1.0, 2.0])
        >>> float(kl.Linear(bias=0.5).pairwise(x, x))
        5.5
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    bias: Float[Array, ""] = eqx.field(default=0.0, converter=jnp.asarray)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self.variance * jnp.dot(x, y) + self.bias

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.linear_kernel(X1, X2, self.variance, self.bias)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * reduce(X * X, "n d -> n", "sum") + self.bias

    def psi0(self, state: GaussianInput) -> Float[Array, ""]:
        r"""$\mathbb{E}[k(x, x)] = \sigma^2 (\mu^\top \mu + \mathrm{tr}\, \Sigma) + b$.

        For an uncertain input; see `kernellib.RBF.psi0`.
        """
        second = jnp.dot(state.mean, state.mean) + gaussx_linalg.trace(state.cov)
        return self.variance * second + self.bias

    def psi1(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, " M"]:
        r"""$\mathbb{E}[k(x, z_m)] = k(\mu, z_m)$; see `kernellib.RBF.psi1`."""
        return self.variance * (nodes @ state.mean) + self.bias

    def psi2(
        self, state: GaussianInput, nodes: Float[Array, "M D"]
    ) -> Float[Array, "M M"]:
        r"""$\mathbb{E}[k(z_m, x) k(x, z_{m'})]
        = k(z_m, \mu) k(\mu, z_{m'}) + \sigma^4 z_m^\top \Sigma z_{m'}$.

        See `kernellib.RBF.psi2`.
        """
        first = self.psi1(state, nodes)
        # Z Σ Zᵀ
        moved = einsum(jax.vmap(state.cov.mv)(nodes), nodes, "m d, n d -> m n")
        return jnp.outer(first, first) + self.variance**2 * moved

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts:
        # sigma^2 X Xᵀ + b 11ᵀ: rank D + 1 (a zero bias is a zero-weight column).
        n, d = X.shape
        factors = jnp.concatenate([X, jnp.ones((n, 1), dtype=X.dtype)], axis=1)
        dtype = jnp.result_type(self.variance, self.bias, X)
        weights = jnp.concatenate(
            [
                jnp.full((d,), self.variance, dtype=dtype),
                jnp.atleast_1d(self.bias).astype(dtype),
            ]
        )
        return GramParts(factors=factors, weights=weights)


class SphericalLinear(AbstractPointwiseKernel):
    r"""Linear kernel on the sphere, for emulators with very many inputs.

    $$
    k(x, x') = \sigma^2 \bigl(b + (1 - b)\, P(z)^\top P(z')\bigr), \qquad
    P(z) = \frac{[2 z;\ \Vert z \Vert^2 - 1]}{1 + \Vert z \Vert^2}, \qquad
    z_d = \frac{x_d - c_d}{\ell_d \sqrt{D}}
    $$

    (Doumont et al., 2025). $P$ lays the inputs on the unit sphere of
    $\mathbb{R}^{D + 1}$, and a function of this prior is linear in $P$. So the
    variance is the same everywhere, unlike with `Linear`, and the corners of a
    box are not the most uncertain places. The Gram matrix has rank $D + 2$, and
    `to_operator` keeps it.

    Use it to tune the 50 to 200 parameters of an ocean or land-surface model
    from a few hundred runs. Don't use it for maps: over longitude, latitude and
    time it has only 5 weights, about a tilted plane.

    The defaults are for inputs scaled to the box $[0, 1]^D$.

    Attributes:
        lengthscale: $\ell > 0$, scalar or ``(D,)``. One for each input tells
            which inputs matter.
        variance: $\sigma^2 \ge 0$.
        bias: $b \in [0, 1]$, the share of the constant. Outside of this
            interval the kernel is not positive semidefinite.
        center: $c$, scalar or ``(D,)``, the middle of the box.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.SphericalLinear(lengthscale=0.5)
        >>> low, high = jnp.zeros(60), jnp.ones(60)
        >>> [round(float(k.pairwise(low, x)), 3) for x in (low, high)]
        [1.0, 0.0]
    """

    lengthscale: Float[Array, ""] | Float[Array, " D"] = eqx.field(
        default=0.3, converter=jnp.asarray
    )
    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    bias: Float[Array, ""] = eqx.field(default=0.5, converter=jnp.asarray)
    center: Float[Array, ""] | Float[Array, " D"] = eqx.field(
        default=0.5, converter=jnp.asarray
    )

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self(x[None], y[None])[0, 0]

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.spherical_linear_kernel(
            X1, X2, self.variance, self.lengthscale, self.bias, self.center
        )

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        dtype = jnp.result_type(self.variance, self.lengthscale, X)
        return jnp.full(X.shape[0], self.variance, dtype=dtype)

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts:
        # sigma^2 ((1 - b) P Pᵀ + b 11ᵀ): rank D + 2
        points = _f._to_sphere(X, self.lengthscale, self.center)
        sphere = Linear(self.variance * (1 - self.bias), self.variance * self.bias)
        return sphere._gram_structure(points)


class Polynomial(AbstractPointwiseKernel):
    r"""Polynomial kernel, ``k(x, x') = sigma^2 (x^T x' + b)^d``.

    ``degree`` is static. The form ``(gamma x^T x' + c0)^p`` (Johnson et
    al., 2020; scikit-learn's ``polynomial``) is
    ``Polynomial(variance=gamma**p, bias=c0 / gamma, degree=p)`` for
    ``gamma > 0``.

    Attributes:
        variance: Scalar multiplier.
        bias: Scalar additive bias inside the power.
        degree: Positive integer degree (default 2, as in pyrox-gp).

    Raises:
        ValueError: If ``degree < 1``.
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    bias: Float[Array, ""] = eqx.field(default=0.0, converter=jnp.asarray)
    degree: int = eqx.field(default=2, static=True)

    def __check_init__(self) -> None:
        if self.degree < 1:
            raise ValueError(f"Polynomial requires degree >= 1, got {self.degree!r}")

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self.variance * (jnp.dot(x, y) + self.bias) ** self.degree

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.polynomial_kernel(X1, X2, self.variance, self.bias, self.degree)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return (
            self.variance
            * (reduce(X * X, "n d -> n", "sum") + self.bias) ** self.degree
        )


class Tanh(AbstractPointwiseKernel):
    r"""Hyperbolic-tangent kernel, ``k(x, x') = sigma^2 tanh(gamma x^T x' + c0)``.

    **Not positive semidefinite in general**: for most ``(scale, bias)``
    there are inputs whose Gram has a negative eigenvalue (``scale=1``,
    ``bias=0``, ``X = [[1], [2]]`` has eigenvalues ``-0.091`` and ``1.852``,
    since ``tanh(1) tanh(4) < tanh(2)^2``). Smola, Ovari & Williamson (2001)
    characterise positive-definite dot-product kernels by non-negative Taylor
    coefficients, and ``tanh`` has coefficients of both signs; Lin & Lin
    (2003) study which ``(gamma, c0)`` regions are still usable in SVMs.
    Hence ``is_psd`` is ``False``: `to_operator` warns and tags the operator
    symmetric only, never positive semidefinite. A kernel ridge system
    ``K + lambda n I`` is positive definite once ``lambda n > -lambda_min(K)``,
    so a large enough ridge makes the Gram usable in `KRR` with
    ``preconditioner="none"`` (the Nystrom / partial-Cholesky preconditioners
    factor the unshifted Gram and reject a non-PSD kernel).

    scikit-learn's ``kernel="sigmoid"`` is
    ``Tanh(scale=gamma, bias=coef0)``; the defaults follow its ``coef0=0``
    with ``scale=1`` instead of ``1 / n_features``. pyrox-gp has no tanh
    kernel. The kernel is smooth, so `Derivative` and `DerivativeIndexed`
    accept it (the result inherits ``is_psd = False``).

    Attributes:
        variance: Scalar multiplier ``sigma^2``.
        scale: Slope ``gamma`` on the dot product.
        bias: Offset ``c0`` inside the ``tanh``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> k = kl.Tanh()
        >>> X = jnp.array([[1.0], [2.0]])
        >>> round(float(jnp.linalg.eigvalsh(k.gram(X))[0]), 3)  # indefinite
        -0.091
        >>> k.is_psd
        False
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    scale: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    bias: Float[Array, ""] = eqx.field(default=0.0, converter=jnp.asarray)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        return self.variance * jnp.tanh(
            self.scale * einsum(x, y, "d, d ->") + self.bias
        )

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.tanh_kernel(X1, X2, self.variance, self.scale, self.bias)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.tanh(
            self.scale * reduce(X * X, "n d -> n", "sum") + self.bias
        )

    @property
    def is_psd(self) -> bool:
        return False


class Distance(AbstractPointwiseKernel):
    r"""Distance-induced kernel, ``k(x, x') = σ² (|x|^a + |x'|^a - |x - x'|^a) / 2``.

    Sejdinovic et al. (2013): with this kernel HSIC is a quarter of the
    distance covariance and MMD² half the energy distance (Székely et al.,
    2007), so `distance_covariance_squared`, `distance_correlation_squared`
    and `energy_distance` are `hsic`, `cka` and `mmd_squared` under it. The
    anchor is the origin; HSIC and MMD do not depend on it.

    PSD for ``0 < exponent <= 2``. ``exponent=2`` is the linear kernel;
    smaller exponents weight large distances less and suit heavy tails.
    ``exponent`` is static. Gradients are finite at coincident points. The
    GP it defines is mean-square differentiable only at ``exponent=2``, so
    `Derivative` and `DerivativeIndexed` reject smaller exponents. `hsic`,
    `cka` and `mmd_squared` centre its inputs, since the kernel is anchored
    at the origin and the centred statistics are translation invariant.

    Attributes:
        variance: Scalar multiplier.
        exponent: The exponent ``a`` in ``(0, 2]`` (default 1, the standard
            distance covariance).

    Raises:
        ValueError: If ``exponent`` is outside ``(0, 2]``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> x, y = jnp.array([3.0, 0.0]), jnp.array([0.0, 4.0])
        >>> float(kl.Distance().pairwise(x, y))  # (3 + 4 - 5) / 2
        1.0
        >>> float(kl.Distance(exponent=2.0).pairwise(x, x))  # x . x
        9.0
    """

    variance: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)
    exponent: float = eqx.field(default=1.0, static=True)

    def __check_init__(self) -> None:
        _f._check_exponent(self.exponent)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        a = self.exponent
        if a == 2.0:
            return self.variance * jnp.dot(x, y)
        diff = x - y
        return (
            0.5
            * self.variance
            * (
                _f._norm_pow(jnp.dot(x, x), a)
                + _f._norm_pow(jnp.dot(y, y), a)
                - _f._norm_pow(jnp.dot(diff, diff), a)
            )
        )

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return _f.distance_kernel(X1, X2, self.variance, self.exponent)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * _f._norm_pow(
            reduce(X * X, "n d -> n", "sum"), self.exponent
        )


class Index(AbstractPointwiseKernel):
    r"""Covariance between labels, ``k(i, j) = B[i, j]`` on a column of integers.

    $$
    B = W W^\top + \operatorname{diag}(\kappa), \qquad \kappa_p \ge 0
    $$

    Times a kernel on the other columns, it is one Gaussian process over ``P``
    fields, $k((i, x), (j, x')) = B_{ij}\, k_\text{data}(x, x')$, in which every row
    is one reading of one field at its own place: sea level along an altimeter
    track, velocity where the drifters are, temperature where a glider is
    (Bonilla, Chai & Williams, 2007). When all the fields share their inputs and
    the rows are sorted by field, the Gram matrix is $B \otimes K_{XX}$. A sum of
    such products with different data kernels is the linear model of
    coregionalisation (Alvarez, Rosasco & Lawrence, 2012).

    The labels ``0, ..., P - 1`` are a floating-point column like any other. A
    label that is not a whole number or out of range raises, also under ``jit``:
    JAX clamps an index, which would silently read another field. The kernel has
    no derivative along the labels, and `Derivative` refuses that column.

    Attributes:
        weights: $W$, shape ``(P, R)``: how strongly each field takes part in
            each of the ``R`` shared patterns.
        diagonal: $\kappa$, shape ``(P,)``: the variance of a field that it shares
            with no other. It is the same at every place of the field, unlike
            the noise of a `White` kernel.

    Raises:
        ValueError: If the shapes disagree, or the input has more than one column;
            pick the labels with `ActiveDims`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> label = kl.Index(jnp.array([[1.0], [0.5]]), jnp.array([0.0, 0.2]))
        >>> label.covariance().tolist()
        [[1.0, 0.5], [0.5, 0.45]]
        >>> kernel = label.select((0,)) * kl.RBF().select((1,))
        >>> rows = jnp.array([[0.0, 3.0], [1.0, 3.0], [1.0, 9.0]])  # (field, place)
        >>> float(kernel(rows, rows)[0, 1])
        0.5
    """

    weights: Float[Array, "P R"] = eqx.field(converter=jnp.asarray)
    diagonal: Float[Array, " P"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        shape = jnp.shape(self.weights)
        if len(shape) != 2 or jnp.shape(self.diagonal) != shape[:1]:
            raise ValueError(
                "Index needs weights (P, R) and diagonal (P,); got "
                f"{shape} and {jnp.shape(self.diagonal)}."
            )

    def covariance(self) -> Float[Array, "P P"]:
        """The matrix ``B`` between the fields."""
        shared = einsum(self.weights, self.weights, "p r, q r -> p q")
        return shared + jnp.diag(self.diagonal)

    def _labels(self, X: Float[Array, "*N 1"]) -> Int[Array, "*N"]:
        if X.shape[-1] != 1:
            raise ValueError(
                f"Index takes the column of labels alone, got {X.shape[-1]} columns. "
                "Pick it with ActiveDims(Index(...), (column,))."
            )
        labels = jnp.round(X[..., 0])
        count = self.weights.shape[0]
        wrong = (labels != X[..., 0]) | (labels < 0) | (labels >= count)
        return eqx.error_if(
            labels.astype(jnp.int32),
            wrong,
            f"Index: the labels must be whole numbers from 0 to {count - 1}.",
        )

    def pairwise(
        self, x: Float[Array, " 1"], y: Float[Array, " 1"]
    ) -> Float[Array, ""]:
        i, j = self._labels(x), self._labels(y)
        shared = einsum(self.weights[i], self.weights[j], "r, r ->")
        return shared + jnp.where(i == j, self.diagonal[i], 0.0)

    def __call__(
        self, X1: Float[Array, "N1 1"], X2: Float[Array, "N2 1"]
    ) -> Float[Array, "N1 N2"]:
        return self.covariance()[self._labels(X1)][:, self._labels(X2)]

    def diag(self, X: Float[Array, "N 1"]) -> Float[Array, " N"]:
        labels = self._labels(X)
        weights = self.weights[labels]
        return einsum(weights, weights, "n r, n r -> n") + self.diagonal[labels]

    def _gram_structure(self, X: Float[Array, "N 1"]) -> GramParts:
        # [W | I][labels] diag(1, κ) [W | I][labels]ᵀ: rank R + P
        labels = self._labels(X)
        count, rank = self.weights.shape
        own = jax.nn.one_hot(labels, count, dtype=self.weights.dtype)
        return GramParts(
            factors=jnp.concatenate([self.weights[labels], own], axis=1),
            weights=jnp.concatenate(
                [jnp.ones(rank, dtype=self.diagonal.dtype), self.diagonal]
            ),
        )

    @property
    def _rough_dims(self) -> tuple[int, ...]:
        return (0,)

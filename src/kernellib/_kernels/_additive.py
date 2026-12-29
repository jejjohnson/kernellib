"""Additive kernels whose terms have mean zero, and the Sobol shares of the terms."""

from __future__ import annotations

import itertools
from abc import abstractmethod
from collections.abc import Sequence

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from kernellib._einx import einsum, rearrange
from kernellib._kernels._base import AbstractKernel, AbstractPointwiseKernel
from kernellib._kernels._compose import ActiveDims, Product, Scaled
from kernellib._kernels._stationary import RBF, Constant


__all__ = [
    "Additive",
    "EmpiricalDensity",
    "GaussianDensity",
    "Orthogonal",
    "sobol_shares",
]


def _bumps_mean(
    a: Float[Array, ...],
    va: Float[Array, ""],
    b: Float[Array, ...],
    vb: Float[Array, ""],
    mean: Float[Array, ""],
    var: Float[Array, ""],
) -> Float[Array, ...]:
    """``E[exp(-(s - a)²/2va) exp(-(s - b)²/2vb)]`` for ``s ~ N(mean, var)``."""
    precision = 1.0 / va + 1.0 / vb
    centre = (a / va + b / vb) / precision
    return (
        jnp.exp(-0.5 * (a - b) ** 2 / (va + vb))
        * jnp.exp(-0.5 * (centre - mean) ** 2 / (1.0 / precision + var))
        / jnp.sqrt(1.0 + var * precision)
    )


class _AbstractDensity(eqx.Module):
    """A density of one input, and the averages of a kernel over it."""

    @abstractmethod
    def _check(self, kernel: AbstractPointwiseKernel) -> None:
        """Raise if the averages of ``kernel`` are not available."""

    @abstractmethod
    def _means(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> tuple[Float[Array, " N"], Float[Array, ""]]:
        r"""``(E_s[k(x_n, s)], E_{s,s'}[k(s, s')])``.

        The second is infinite if it is zero to rounding: the functions of the kernel
        have mean zero already, as lines over centred points do, and what
        `Orthogonal` subtracts vanishes.
        """

    @abstractmethod
    def _second_moment(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> Float[Array, "N N"]:
        r"""``E_s[c(s, x_n) c(s, x_m)]`` for the constrained kernel ``c``."""


# for ℓ > δ, 40 nodes integrate the products of two bumps to rounding in float64
_HERMITE_NODES = 40


def _weighted_square(
    C: Float[Array, "N J"], weights: Float[Array, " J"]
) -> Float[Array, "N N"]:
    """``C diag(weights) Cᵀ``, positive semidefinite by construction."""
    return einsum(einx.multiply("n j, j -> n j", C, weights), C, "n j, m j -> n m")


class GaussianDensity(_AbstractDensity):
    r"""The density $\mathcal N(\mu, \delta^2)$ of an input of `Orthogonal`.

    The averages have a closed form with an `RBF` kernel, the only one it takes;
    use `EmpiricalDensity` with the others. Transform an input that is far from
    Gaussian first, or use its data as the density.

    Attributes:
        mean: $\mu$.
        scale: The standard deviation $\delta > 0$.
    """

    mean: Float[Array, ""] = eqx.field(default=0.0, converter=jnp.asarray)
    scale: Float[Array, ""] = eqx.field(default=1.0, converter=jnp.asarray)

    def _check(self, kernel: AbstractPointwiseKernel) -> None:
        if type(kernel) is not RBF:
            raise TypeError(
                "GaussianDensity has closed forms for RBF only, got "
                f"{type(kernel).__name__}. Use EmpiricalDensity."
            )

    def _means(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> tuple[Float[Array, " N"], Float[Array, ""]]:
        assert isinstance(kernel, RBF)
        # `RBF.gaussian_kernel_mean` and `gaussian_initial_error` in one dimension,
        # without their matrix solve: `pairwise` calls this for every pair
        v, var = kernel._lengthscale_vector(1)[0] ** 2, self.scale**2
        x = X[:, 0]
        # ∫ k(x, s) p(s) ds = σ² √(v / (v + δ²)) exp(-(x - μ)² / 2(v + δ²))
        one = (
            kernel.variance
            * jnp.sqrt(v / (v + var))
            * jnp.exp(-0.5 * (x - self.mean) ** 2 / (v + var))
        )
        both = kernel.variance * jnp.sqrt(v / (v + 2.0 * var))
        # a kernel of variance zero has nothing to subtract
        return one, jnp.where(kernel.variance > 0, both, jnp.inf)

    def _second_moment(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> Float[Array, "N N"]:
        assert isinstance(kernel, RBF)
        v, var = kernel._lengthscale_vector(1)[0] ** 2, self.scale**2
        # The closed form subtracts terms of order one to leave about (δ/ℓ)², which
        # float32 can't. The rule is exact to rounding there, and a square.
        nodes, weights = np.polynomial.hermite_e.hermegauss(_HERMITE_NODES)
        S = rearrange(self.mean + self.scale * jnp.asarray(nodes, X.dtype), "j -> j 1")
        shares = jnp.asarray(weights / weights.sum(), X.dtype)
        by_rule = _weighted_square(Orthogonal(kernel, self)(X, S), shares)
        return jnp.where(v > var, by_rule, self._closed_second_moment(kernel, X))

    def _closed_second_moment(
        self, kernel: RBF, X: Float[Array, "N 1"]
    ) -> Float[Array, "N N"]:
        v, var = kernel._lengthscale_vector(1)[0] ** 2, self.scale**2
        x = X[:, 0]
        one, both = self._means(kernel, X)
        # c(s, x) = k(s, x) - m(s) m(x) / M, with m(s) = h exp(-(s - μ)² / 2w)
        w, h = v + var, kernel.variance * jnp.sqrt(v / (v + var))
        rows, cols = rearrange(x, "n -> n 1"), rearrange(x, "m -> 1 m")
        kk = kernel.variance**2 * _bumps_mean(rows, v, cols, v, self.mean, var)
        km = kernel.variance * h * _bumps_mean(x, v, self.mean, w, self.mean, var)
        mm = h**2 * _bumps_mean(self.mean, w, self.mean, w, self.mean, var)
        cross = einsum(km, one, "n, m -> n m") / both
        return (
            kk
            - cross
            - rearrange(cross, "n m -> m n")
            + einsum(one, one, "n, m -> n m") * mm / both**2
        )


class EmpiricalDensity(_AbstractDensity):
    """Weighted points as the density of an input of `Orthogonal`.

    The averages are sums over the points, so it takes any one-input kernel. Use
    the data of the column, or fewer, evenly chosen points of them: a Gram matrix
    costs ``N`` times the number of points per input.

    Attributes:
        points: Shape ``(J,)``.
        weights: Shape ``(J,)``, summing to one; equal by default.

    Raises:
        ValueError: If the shapes disagree.
    """

    # times 1.0: whole-number points would round the weights to zero
    points: Float[Array, " J"] = eqx.field(converter=lambda p: 1.0 * jnp.asarray(p))
    weights: Float[Array, " J"] | None = None

    def __check_init__(self) -> None:
        if jnp.ndim(self.points) != 1 or (
            self.weights is not None
            and jnp.shape(self.weights) != jnp.shape(self.points)
        ):
            raise ValueError("EmpiricalDensity needs points (J,) and weights (J,).")

    def _check(self, kernel: AbstractPointwiseKernel) -> None:
        del kernel

    def _weights(self) -> Float[Array, " J"]:
        if self.weights is None:
            return jnp.full_like(self.points, 1.0 / self.points.shape[0])
        return self.weights

    def _means(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> tuple[Float[Array, " N"], Float[Array, ""]]:
        weights = self._weights()
        S = rearrange(self.points, "j -> j 1")
        one = einsum(kernel(X, S), weights, "n j, j -> n")
        both = einsum(weights, kernel(S, S), weights, "i, i j, j ->")
        size = jnp.dot(weights, kernel.diag(S))
        eps = jnp.finfo(both.dtype).eps
        return one, jnp.where(both > 10 * eps * size, both, jnp.inf)

    def _second_moment(
        self, kernel: AbstractPointwiseKernel, X: Float[Array, "N 1"]
    ) -> Float[Array, "N N"]:
        S = rearrange(self.points, "j -> j 1")
        return _weighted_square(Orthogonal(kernel, self)(X, S), self._weights())


class Orthogonal(AbstractPointwiseKernel):
    r"""A one-input kernel with its mean over a density removed.

    $$
    \tilde k(x, x') = k(x, x')
        - \frac{\int k(x, s)\,p(s)\,ds \int k(x', s)\,p(s)\,ds}
               {\iint k(s, s')\,p(s)\,p(s')\,ds\,ds'}
    $$

    It is the kernel of a function drawn from ``k`` and conditioned on
    $\int f(s)\,p(s)\,ds = 0$, so it is positive semidefinite. `Additive` uses one
    per input: without the constraint a constant could move between the terms.

    Attributes:
        kernel: The kernel of one input; pointwise.
        density: `GaussianDensity` (with `RBF`) or `EmpiricalDensity`.

    Raises:
        TypeError: If the kernel is Gram-only, or the density can't average it.
        ValueError: If the input has more than one column.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> points = jnp.linspace(-1.0, 1.0, 5)
        >>> k = kl.Orthogonal(kl.Matern(nu=1.5), kl.EmpiricalDensity(points))
        >>> column = k(points[:, None], jnp.array([[0.3]]))
        >>> bool(jnp.abs(column.mean()) < 1e-6)
        True
    """

    kernel: AbstractPointwiseKernel
    density: GaussianDensity | EmpiricalDensity

    def __check_init__(self) -> None:
        if not self.kernel.is_pointwise:
            raise TypeError("Orthogonal needs a pointwise kernel.")
        self.density._check(self.kernel)

    def pairwise(
        self, x: Float[Array, " 1"], y: Float[Array, " 1"]
    ) -> Float[Array, ""]:
        X = jnp.stack([x, y])
        _one_column(X)
        means, both = self.density._means(self.kernel, X)
        return self.kernel.pairwise(x, y) - means[0] * means[1] / both

    def __call__(
        self, X1: Float[Array, "N1 1"], X2: Float[Array, "N2 1"]
    ) -> Float[Array, "N1 N2"]:
        _one_column(X1)
        _one_column(X2)
        rows, both = self.density._means(self.kernel, X1)
        cols, _ = self.density._means(self.kernel, X2)
        return self.kernel(X1, X2) - einsum(rows, cols, "n, m -> n m") / both

    def diag(self, X: Float[Array, "N 1"]) -> Float[Array, " N"]:
        _one_column(X)
        means, both = self.density._means(self.kernel, X)
        return self.kernel.diag(X) - means**2 / both

    @property
    def is_psd(self) -> bool:
        return self.kernel.is_psd


def _one_column(X: Float[Array, "N D"]) -> None:
    if X.shape[-1] != 1:
        raise ValueError(f"Orthogonal is for one input, got {X.shape[-1]} columns.")


def _elementary_sums(
    terms: Sequence[Float[Array, ...]], weights: Float[Array, " R1"]
) -> Float[Array, ...]:
    """``sum_r weights[r] e_r(terms)``, in ``O(D R)`` products.

    ``e_r`` is the sum over all products of ``r`` different terms. Each term
    updates ``e_r <- e_r + z e_{r-1}``: no alternating signs, unlike the
    Newton-Girard identities, so float32 keeps its digits.
    """
    order = weights.shape[0] - 1
    sums = [jnp.ones_like(terms[0])]
    for z in terms:
        above = [z * e for e in sums[:order]]
        sums = [
            (sums[r] if r < len(sums) else 0.0) + (above[r - 1] if r > 0 else 0.0)
            for r in range(min(len(sums), order) + 1)
        ]
    return sum(w * e for w, e in zip(weights, sums, strict=True))


class Additive(AbstractPointwiseKernel):
    r"""A constant, one curve per input, and their interactions up to an order.

    $$
    k(x, x') = \sum_{r=0}^{R} \sigma_r^2\, e_r(z_1, \dots, z_D), \qquad
    z_d = \tilde k_d(x_d, x'_d)
    $$

    where $e_r$ sums the products of all $\binom{D}{r}$ sets of $r$ different
    inputs (Duvenaud, Nickisch & Rasmussen, 2011). With `Orthogonal` kernels each
    term has mean zero over every input it reads (Lu, Boukouvalas & Hensman,
    2022), so the terms are unique and `sobol_shares` says how much of the
    variance each explains. For the $p\mathrm{CO}_2$ of the sea surface that is a
    curve for temperature, one for salinity, one for wind, and the pairs that act
    together.

    It is a tool for reading a model. Its predictions are about as good as those
    of an `RBF` with one length scale per input.

    Attributes:
        kernels: One one-input kernel per column of the input, usually
            `Orthogonal`. Give each a unit variance: ``order_variances`` sets the
            scale.
        order_variances: $\sigma_0^2, \dots, \sigma_R^2$, shape ``(R + 1,)``; the
            first is the variance of the constant.

    Raises:
        ValueError: If ``order_variances`` is empty or longer than ``D + 1``, or
            the number of columns is not the number of kernels.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> term = kl.Orthogonal(kl.RBF(), kl.GaussianDensity(0.0, 1.0))
        >>> kernel = kl.Additive((term,) * 3, jnp.array([1.0, 0.5, 0.1]))
        >>> kernel(jnp.zeros((4, 3)), jnp.ones((2, 3))).shape
        (4, 2)
    """

    kernels: tuple[AbstractPointwiseKernel, ...] = eqx.field(converter=tuple)
    order_variances: Float[Array, " R1"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        shape = jnp.shape(self.order_variances)
        if len(shape) != 1 or not 1 <= shape[0] <= len(self.kernels) + 1:
            raise ValueError(
                "order_variances holds the variance of the constant and of each "
                f"order up to at most {len(self.kernels)}; got shape {shape}."
            )

    def _check_columns(self, X: Float[Array, "... D"]) -> None:
        if X.shape[-1] != len(self.kernels):
            raise ValueError(
                f"Additive has {len(self.kernels)} kernels, one per column, and got "
                f"{X.shape[-1]} columns."
            )

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        self._check_columns(x)
        terms = [
            k.pairwise(x[d : d + 1], y[d : d + 1]) for d, k in enumerate(self.kernels)
        ]
        return _elementary_sums(terms, self.order_variances)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        self._check_columns(X1)
        self._check_columns(X2)
        terms = [
            k(X1[:, d : d + 1], X2[:, d : d + 1]) for d, k in enumerate(self.kernels)
        ]
        return _elementary_sums(terms, self.order_variances)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        self._check_columns(X)
        terms = [k.diag(X[:, d : d + 1]) for d, k in enumerate(self.kernels)]
        return _elementary_sums(terms, self.order_variances)

    def component(self, dims: Sequence[int]) -> AbstractKernel:
        r"""The kernel of the term that reads the inputs ``dims``.

        With the dual weights $\alpha$ of a fit, ``component(dims)(X_new, X) @
        alpha`` is the posterior mean of that term, and the sum over all the
        components is the posterior mean of the function.

        Args:
            dims: Different columns, at most ``R`` of them; ``()`` for the constant.

        Returns:
            $\sigma_r^2 \prod_{d \in u} \tilde k_d$ on the full input.

        Raises:
            ValueError: If a column repeats or is out of range, or there are more
                than the orders of the kernel.
        """
        dims = self._check_dims(dims)
        variance = self.order_variances[len(dims)]
        if not dims:
            return Constant(variance)
        return Scaled(
            Product(*(ActiveDims(self.kernels[d], (d,)) for d in dims)), variance
        )

    def _check_dims(self, dims: Sequence[int]) -> tuple[int, ...]:
        dims = tuple(dims)
        order = self.order_variances.shape[0] - 1
        if len(set(dims)) != len(dims) or any(
            not 0 <= d < len(self.kernels) for d in dims
        ):
            raise ValueError(f"dims must be different columns, got {dims}.")
        if len(dims) > order:
            raise ValueError(f"The kernel has terms up to order {order}, got {dims}.")
        return dims

    @property
    def is_psd(self) -> bool:
        return all(k.is_psd for k in self.kernels)

    @property
    def is_stationary(self) -> bool:
        return all(k.is_stationary for k in self.kernels)

    @property
    def _rough_dims(self) -> tuple[int, ...]:
        # kernel d reads column d
        return tuple(d for d, k in enumerate(self.kernels) if k._rough_dims)


def sobol_shares(
    kernel: Additive,
    X: Float[Array, "N D"],
    alpha: Float[Array, " N"],
    subsets: Sequence[Sequence[int]] | None = None,
) -> dict[tuple[int, ...], Float[Array, ""]]:
    r"""The share of the posterior mean's variance that each term explains.

    $$
    S_u = \frac{V_u}{\sum_{v \neq \emptyset} V_v}, \qquad
    V_u = \sigma_r^4\, \alpha^\top \Bigl(\bigodot_{d \in u} Q_d\Bigr) \alpha, \qquad
    Q_{d,nm} = \int \tilde k_d(x, x_{n,d})\, \tilde k_d(x, x_{m,d})\, p_d(x)\,dx
    $$

    for a set $u$ of $r$ inputs. The sum below the line runs over all the terms of
    the kernel, so the shares of all of them add up to one.

    The variance is over inputs that are independent, each with the density of its
    `Orthogonal` kernel. Temperature and mixed-layer depth are not independent: the
    shares then describe the model, not nature. If the posterior mean is constant
    there is no variance to share, and every share is NaN.

    Args:
        kernel: An `Additive` of `Orthogonal` kernels.
        X: Training inputs, shape ``(N, D)``.
        alpha: Dual weights $\alpha = (K_{XX} + \Sigma_\varepsilon)^{-1}
            (y - \mu_X)$, shape ``(N,)``.
        subsets: The terms to report; all of order 1 and 2 (as far as the kernel
            goes) by default.

    Returns:
        A dictionary from the sorted columns of a term to its share.

    Raises:
        TypeError: If a kernel is not `Orthogonal`.
        ValueError: If a subset is empty or not a term of the kernel.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> term = kl.Orthogonal(kl.RBF(), kl.GaussianDensity(0.0, 1.0))
        >>> kernel = kl.Additive((term, term), jnp.array([1.0, 1.0]))
        >>> X = jnp.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        >>> shares = kl.sobol_shares(kernel, X, jnp.array([-1.0, 0.0, 1.0]))
        >>> round(float(shares[(0,)]), 3)  # the readings follow the first input
        1.0
    """
    terms = [k for k in kernel.kernels if isinstance(k, Orthogonal)]
    if len(terms) != len(kernel.kernels):
        raise TypeError("sobol_shares needs an Additive of Orthogonal kernels.")
    kernel._check_columns(X)
    order = kernel.order_variances.shape[0] - 1
    if subsets is None:
        subsets = [
            u
            for r in range(1, min(order, 2) + 1)
            for u in itertools.combinations(range(len(terms)), r)
        ]
    chosen = [tuple(sorted(kernel._check_dims(u))) for u in subsets]
    if () in chosen:
        raise ValueError("The constant has no variance, so it has no share.")
    moments = [
        k.density._second_moment(k.kernel, X[:, d : d + 1]) for d, k in enumerate(terms)
    ]
    squared = kernel.order_variances**2

    def variance(moment):
        return einsum(alpha, moment, alpha, "n, n m, m ->")

    total = variance(_elementary_sums(moments, squared.at[0].set(0.0)))
    shares = {}
    for u in chosen:
        moment = jax.tree.reduce(jnp.multiply, [moments[d] for d in u])
        shares[u] = squared[len(u)] * variance(moment) / total
    return shares

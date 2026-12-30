"""The kernel contract: three abstract levels, each adding one capability.

- `AbstractKernel` produces a Gram matrix. Only ``__call__`` is abstract, so
  Gram-only kernels (multi-output, structured) subclass it directly. This is
  the class ``pyrox_gp.Kernel`` becomes an alias of.
- `AbstractPointwiseKernel` is defined by ``k(x, x')``. The pointwise form is
  what autodiff and the matrix-free operators use.
- `AbstractStationaryKernel` is ``variance * shape(r²)`` with
  ``r² = ||(x - x') / lengthscale||²``. It overrides the Gram path with the
  closed-form, rank-2 distance expansion.

Hyperparameters are plain array fields: no transforms, no priors. The
modelling layer above adds those.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import ClassVar, NamedTuple, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.typing import DTypeLike
from jaxtyping import Array, Float, PRNGKeyArray

from kernellib._einx import rearrange, reduce
from kernellib.functional._distances import _pairwise_sq_dist


__all__ = [
    "AbstractKernel",
    "AbstractPointwiseKernel",
    "AbstractStationaryKernel",
]


class GramParts(NamedTuple):
    r"""Structure of a Gram matrix ``K(X, X) = diag(δ) + U diag(w) Uᵀ``.

    Reported by `AbstractKernel._gram_structure` for kernels whose Gram is
    diagonal and/or low-rank; `to_operator` assembles it into a
    `gaussx_linalg.LowRankUpdate` (or a `lineax.DiagonalLinearOperator`) instead of
    a dense matrix. Either part may be ``None``.

    Attributes:
        diagonal: ``δ``, shape ``(N,)``.
        factors: ``U``, shape ``(N, R)``.
        weights: ``w``, shape ``(R,)``; non-negative for a valid kernel.
    """

    diagonal: Float[Array, " N"] | None = None
    factors: Float[Array, "N R"] | None = None
    weights: Float[Array, " R"] | None = None

    def scaled(self, c: Float[Array, ""]) -> GramParts:
        """The parts of ``c * K``."""
        return GramParts(
            None if self.diagonal is None else c * self.diagonal,
            self.factors,
            None if self.weights is None else c * self.weights,
        )

    @staticmethod
    def merge(parts: Sequence[GramParts]) -> GramParts:
        """The parts of a sum of Gram matrices."""
        diagonals = [p.diagonal for p in parts if p.diagonal is not None]
        low_rank = [
            (p.factors, p.weights)
            for p in parts
            if p.factors is not None and p.weights is not None
        ]
        diagonal = None
        for d in diagonals:
            diagonal = d if diagonal is None else diagonal + d
        if not low_rank:
            return GramParts(diagonal)
        factors = jnp.concatenate([f for f, _ in low_rank], axis=1)
        weights = jnp.concatenate([w for _, w in low_rank])
        return GramParts(diagonal, factors, weights)


class GaussianInput(Protocol):
    """An uncertain input, x ~ N(mean, cov), such as `gaussx_infer.GaussianState`.

    Structural, so kernellib does not import the package that defines the state.
    """

    @property
    def mean(self) -> Float[Array, " D"]:
        """The mean."""
        ...

    @property
    def cov(self) -> lx.AbstractLinearOperator:
        """The covariance; a diagonal one may be a `lineax.DiagonalLinearOperator`."""
        ...


class AbstractKernel(eqx.Module):
    """Anything that produces a Gram matrix.

    Subclasses implement ``__call__``. ``gram`` and ``diag`` derive from it;
    override ``diag`` when a cheaper form exists. ``+`` and ``*`` build
    `Sum`, `Product` and `Scaled` kernels.
    """

    @abstractmethod
    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        """Gram matrix ``K(X1, X2)``."""
        raise NotImplementedError

    def gram(self, X: Float[Array, "N D"]) -> Float[Array, "N N"]:
        """Symmetric Gram matrix ``K(X, X)``."""
        return self(X, X)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Diagonal of ``K(X, X)``. Default: extract from the full Gram."""
        return jnp.diag(self(X, X))

    def _gram_structure(self, X: Float[Array, "N D"]) -> GramParts | None:
        """Diagonal / low-rank structure of ``K(X, X)``, or ``None`` if dense.

        Private protocol consumed by `to_operator`; see `GramParts`.
        """
        return None

    @property
    def is_pointwise(self) -> bool:
        """Whether ``pairwise`` is available (and so the implicit operators)."""
        return False

    @property
    def is_psd(self) -> bool:
        """Whether the kernel is positive semidefinite on its documented domain.

        ``True`` by default. `Tanh` returns ``False`` (its Gram can be
        indefinite for any hyperparameters), and composites answer from their
        parts: a `Sum` or `Product` is PSD iff all parts are, a `Scaled` kernel
        iff its kernel is and the scale is not negative, and wrappers
        (`ActiveDims`, `Warped`, `Derivative`, ...) follow their kernel.
        `Periodic` and `Cosine` stay ``True``: their caveat (PSD for 1-D inputs
        only) depends on the input dimension and is documented on the class.

        `to_operator` tags the operator positive semidefinite only when this
        is ``True``, and warns otherwise.
        """
        return True

    @property
    def is_stationary(self) -> bool:
        """Whether ``k(x, x')`` depends on ``x - x'`` only.

        Composites answer from their parts: a `Sum` or `Product` of
        stationary kernels is stationary, `Warped` only for a `Shift` or
        `Stretch` warp.
        """
        return False

    @property
    def _rough_dims(self) -> tuple[int, ...]:
        """Input columns along which the GP has no derivative.

        A composite has those of the kernels it holds, which are right as long as its
        columns are theirs; `ActiveDims` renames them. `Derivative` reads it.
        """
        parts = jax.tree.leaves(
            self,
            is_leaf=lambda node: node is not self and isinstance(node, AbstractKernel),
        )
        rough = [p._rough_dims for p in parts if isinstance(p, AbstractKernel)]
        return tuple(sorted({dim for dims in rough for dim in dims}))

    def elwise(
        self, X1: Float[Array, "N D"], X2: Float[Array, "N D"]
    ) -> Float[Array, " N"]:
        """The kernel on paired rows, ``[k(X1[i], X2[i])]_i``, in ``O(N)``.

        Also works for Gram-only kernels (one ``1 x 1`` Gram per pair).
        """
        return jax.vmap(
            lambda x, y: self(rearrange(x, "d -> 1 d"), rearrange(y, "d -> 1 d"))[0, 0]
        )(X1, X2)

    def stretch(self, scale: float | Float[Array, ...]) -> AbstractKernel:
        """``k(x / scale, x' / scale)``, a `Warped` with a `Stretch` warp.

        For a stationary kernel this multiplies the lengthscale by
        ``scale`` (scalar or per dimension); ``scale`` is differentiable.
        """
        from kernellib._kernels._compose import Stretch, Warped

        return Warped(self, Stretch(scale))

    def shift(self, offset: float | Float[Array, ...]) -> AbstractKernel:
        """``k(x - offset, x' - offset)``; a stationary kernel is returned as is."""
        from kernellib._kernels._compose import Shift, Warped

        if self.is_stationary:
            return self
        return Warped(self, Shift(offset))

    def transform(self, warp: Callable) -> AbstractKernel:
        """``k(w(x), w(x'))``: a `Warped` kernel."""
        from kernellib._kernels._compose import Warped

        return Warped(self, warp)

    def select(self, dims: Sequence[int]) -> AbstractKernel:
        """The kernel on input columns ``dims``: an `ActiveDims` kernel."""
        from kernellib._kernels._compose import ActiveDims

        return ActiveDims(self, tuple(dims))

    def periodic(self, period: float | Float[Array, ...]) -> AbstractKernel:
        """The kernel on inputs wrapped onto circles: a `Periodised` kernel."""
        from kernellib._kernels._compose import Periodised

        return Periodised(self, period)

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        """Scalar ``k(x, y)``. Gram-only kernels do not provide it."""
        raise TypeError(
            f"{type(self).__name__} is a Gram-only kernel and has no pointwise "
            "form; subclass AbstractPointwiseKernel to provide pairwise(x, y)."
        )

    def __add__(self, other: object) -> AbstractKernel:
        if not isinstance(other, AbstractKernel):
            return NotImplemented
        from kernellib._kernels._compose import Sum

        return Sum(*_flatten(self, Sum), *_flatten(other, Sum))

    def __mul__(self, other: object) -> AbstractKernel:
        from kernellib._kernels._compose import Product, Scaled

        if isinstance(other, AbstractKernel):
            return Product(*_flatten(self, Product), *_flatten(other, Product))
        if isinstance(other, (int, float, jax.Array)):
            return Scaled(self, other)
        return NotImplemented

    def __rmul__(self, other: object) -> AbstractKernel:
        from kernellib._kernels._compose import Scaled

        if isinstance(other, (int, float, jax.Array)):
            return Scaled(self, other)
        return NotImplemented


def _flatten(kernel: AbstractKernel, cls: type) -> tuple[AbstractKernel, ...]:
    """Children of ``kernel`` if it is a ``cls`` composite, else ``(kernel,)``."""
    if isinstance(kernel, cls):
        return kernel.kernels  # ty: ignore[unresolved-attribute]
    return (kernel,)


def _smooth_or_refused(kernel: AbstractKernel) -> tuple[()]:
    """No rough column, or an error if ``kernel`` has one behind a change of inputs."""
    if kernel._rough_dims:
        raise ValueError(
            f"{type(kernel).__name__} has no derivative along its columns "
            f"{kernel._rough_dims}, and new inputs may mix those into any column, so a "
            "derivative is only possible before the inputs change."
        )
    return ()


class AbstractPointwiseKernel(AbstractKernel):
    """A kernel defined by ``k(x, x')``.

    Subclasses implement ``pairwise``. The Gram and diagonal default to
    ``vmap`` over it; subclasses override them with closed forms where one
    exists.
    """

    @abstractmethod
    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        """Scalar ``k(x, y)``."""
        raise NotImplementedError

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return jax.vmap(lambda x: jax.vmap(lambda y: self.pairwise(x, y))(X2))(X1)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return jax.vmap(lambda x: self.pairwise(x, x))(X)

    def elwise(
        self, X1: Float[Array, "N D"], X2: Float[Array, "N D"]
    ) -> Float[Array, " N"]:
        return jax.vmap(self.pairwise)(X1, X2)

    @property
    def is_pointwise(self) -> bool:
        return True


class AbstractStationaryKernel(AbstractPointwiseKernel):
    """``k(x, x') = variance * shape(||(x - x') / lengthscale||²)``.

    ``lengthscale`` is a scalar (isotropic) or ``(D,)`` array (ARD).
    Subclasses implement ``shape`` of the scaled squared distance. The
    spectral side (`spectral_density`, `sample_frequencies`) is optional:
    a subclass enables it by overriding `unit_spectral_density` and
    `sample_unit_frequencies` for the unit-variance, unit-lengthscale
    kernel, and the base class adds the hyperparameters.
    """

    lengthscale: eqx.AbstractVar[Float[Array, ""] | Float[Array, " D"]]
    variance: eqx.AbstractVar[Float[Array, ""]]

    @property
    def is_stationary(self) -> bool:
        return True

    @abstractmethod
    def shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        """Unit-variance profile as a function of scaled squared distance."""
        raise NotImplementedError

    def _log_shape(self, r2: Float[Array, ...]) -> Float[Array, ...]:
        r"""``log(shape(r2))``; subclasses override it with an exact log form.

        `KernelDensity` evaluates $\log k$ through this hook, so a kernel that
        underflows to 0 far from its centre still has a finite log.
        """
        return jnp.log(self.shape(r2))

    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        if jnp.ndim(self.lengthscale) == 1 and x.shape[-1] != jnp.size(
            self.lengthscale
        ):
            raise ValueError(
                f"ARD lengthscale of size {jnp.size(self.lengthscale)} requires "
                f"inputs with that many features; got {x.shape[-1]}."
            )
        r2 = jnp.sum(((x - y) / self.lengthscale) ** 2)
        return self.variance * self.shape(r2)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        return self.variance * self.shape(_pairwise_sq_dist(X1, X2, self.lengthscale))

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self.variance * jnp.ones(X.shape[0], dtype=X.dtype)

    # -- spectral side ------------------------------------------------------

    # Whether the unit density is a function of |ω| alone. Orthogonal and
    # FastFood features draw only frequency lengths and need it.
    _radial_unit_spectrum: ClassVar[bool] = True
    # Whether S(±ω₁, …, ±ω_D) is one value. Products of sines, one per dimension,
    # can represent nothing else.
    _axis_even_spectrum: ClassVar[bool] = True

    def unit_spectral_density(
        self, omega_sq: Float[Array, ...], d: int
    ) -> Float[Array, ...]:
        """Spectral density of the unit-variance, unit-lengthscale kernel.

        A function of the squared frequency magnitude ``omega_sq`` in ``d``
        dimensions. Subclasses with a closed form override it;
        `spectral_density` adds the variance and lengthscale.

        Raises:
            NotImplementedError: If the kernel has no registered density.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no closed-form spectral density; "
            "override unit_spectral_density(omega_sq, d) to provide one."
        )

    def sample_unit_frequencies(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        """Draw frequencies of the unit-variance, unit-lengthscale kernel.

        The last axis of ``shape`` is the input dimension; every leading
        index is an independent frequency vector. `sample_frequencies`
        divides by the lengthscale.

        Raises:
            NotImplementedError: If the kernel has no registered sampler.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no spectral sampler; override "
            "sample_unit_frequencies(key, shape, dtype) to provide one."
        )

    def spectral_density(
        self, omega: Float[Array, "*batch D"]
    ) -> Float[Array, "*batch"]:
        r"""Spectral density $S(\omega)$ at frequency vectors ``omega``.

        The convention is the one Bochner's theorem gives with the
        $(2\pi)^{-D}$ on the inverse transform,

        $$
        k(\tau) = \frac{1}{(2\pi)^D} \int S(\omega)\, e^{i \omega^\top \tau}
        \, d\omega,
        $$

        so $S$ integrates to $(2\pi)^D \sigma^2$. With a diagonal lengthscale
        $\Lambda$, $S(\omega) = \sigma^2 \det\Lambda\; s(\|\Lambda\omega\|^2)$,
        where $s$ is `unit_spectral_density`.

        Args:
            omega: Frequencies, shape ``(..., D)``.

        Returns:
            Density values, shape ``(...)``.

        Raises:
            ValueError: If an ARD lengthscale does not match ``D``.
            NotImplementedError: If the kernel has no registered density.

        Examples:
            >>> import jax.numpy as jnp
            >>> import kernellib as kl
            >>> k = kl.RBF(lengthscale=1.0, variance=1.0)
            >>> s0 = k.spectral_density(jnp.zeros((1, 1)))  # sqrt(2 pi)
            >>> bool(jnp.allclose(s0, jnp.sqrt(2 * jnp.pi)))
            True
        """
        omega = jnp.asarray(omega)
        d = omega.shape[-1]
        ell = self._lengthscale_vector(d)
        omega_sq = reduce((omega * ell) ** 2, "... d -> ...", "sum")
        return self.variance * jnp.prod(ell) * self.unit_spectral_density(omega_sq, d)

    def sample_frequencies(
        self,
        key: PRNGKeyArray,
        n: int,
        d: int,
        dtype: DTypeLike | None = None,
    ) -> Float[Array, "n d"]:
        r"""Draw ``n`` frequencies from the normalised spectral density.

        The draws have density $S(\omega) / ((2\pi)^D \sigma^2)$, so
        $\mathbb{E}[\cos(\omega^\top \tau)] = k(\tau) / \sigma^2$: the random
        Fourier feature identity.

        Args:
            key: PRNG key.
            n: Number of frequency vectors.
            d: Input dimension.
            dtype: Floating dtype; JAX's default float if ``None``.

        Returns:
            Frequencies, shape ``(n, d)``.

        Raises:
            ValueError: If an ARD lengthscale does not match ``d``.
            NotImplementedError: If the kernel has no registered sampler.

        Examples:
            >>> import jax
            >>> import kernellib as kl
            >>> k = kl.Matern(nu=1.5, lengthscale=0.5)
            >>> k.sample_frequencies(jax.random.key(0), 8, 3).shape
            (8, 3)
        """
        ell = self._lengthscale_vector(d)
        return self.sample_unit_frequencies(key, (n, d), dtype) / ell

    def _feature_draws(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        dtype: DTypeLike | None = None,
    ) -> Float[Array, ...]:
        """What a random feature map stores at ``fit``: free of hyperparameters."""
        return self.sample_unit_frequencies(key, shape, dtype)

    def _feature_frequencies(self, draws: Float[Array, "F D"]) -> Float[Array, "F D"]:
        """The frequencies of the kernel as it is now, from the stored draws."""
        return draws / self._lengthscale_vector(draws.shape[-1])

    @property
    def spectral_variance(self) -> Float[Array, ""]:
        r"""$k(0) = \sigma^2$: the total mass of the density over $(2\pi)^D$."""
        return self.variance

    def _lengthscale_vector(self, d: int) -> Float[Array, " D"]:
        """The lengthscale broadcast to ``(d,)``, checking an ARD size."""
        if jnp.ndim(self.lengthscale) == 1 and jnp.size(self.lengthscale) != d:
            raise ValueError(
                f"ARD lengthscale of size {jnp.size(self.lengthscale)} requires "
                f"{d}-dimensional frequencies."
            )
        return jnp.broadcast_to(self.lengthscale, (d,))

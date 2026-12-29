"""One case per public kernel: how to build it, its inputs and where it is valid.

`tests/test_kernel_validity.py` runs every case. A new kernel class needs an entry
in ``CASES``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import jax.random as jr
from functax.geometry import icosphere
from jaxtyping import Array, Float, PRNGKeyArray

import kernellib as kl


def random_box(
    key: PRNGKeyArray, num_points: int, num_dims: int, spread: float
) -> Float[Array, "N D"]:
    """Uniform points in a cube of side ``spread``, about one length scale each."""
    return spread * jr.uniform(key, (num_points, num_dims))


def on_the_globe(key, num_points, num_dims, spread):
    """Longitude and latitude in degrees, uniform over a band of the sphere."""
    del num_dims
    lon, z = jr.uniform(key, (2, num_points), minval=-1.0, maxval=1.0)
    share = spread / 3.0
    return jnp.stack(
        [180.0 * share * lon, jnp.rad2deg(jnp.arcsin(share * 0.99 * z))], axis=1
    )


def vectors(key, num_points, num_dims, spread):
    """Rows ``[x, i]``: every component of a vector at every place."""
    return kl.vector_inputs(random_box(key, num_points // num_dims, num_dims, spread))


def values_and_slopes(key, num_points, num_dims, spread):
    places = random_box(key, num_points // (num_dims + 1), num_dims, spread)
    return kl.derivative_inputs(places)


def labels_first(key, num_points, num_dims, spread):
    """An integer label in column 0; one label of the three never occurs."""
    label = 2.0 * jr.bernoulli(key, 0.5, (num_points, 1))
    if num_dims == 1:
        return label
    return jnp.concatenate(
        [label, random_box(key, num_points, num_dims - 1, spread)], axis=1
    )


def indices(count: int) -> Callable:
    """The nodes or sites themselves, as a column."""

    def inputs(key, num_points, num_dims, spread):
        del key, num_points, num_dims, spread
        return jnp.arange(float(count))[:, None]

    return inputs


@dataclass(frozen=True)
class KernelCase:
    """A kernel with the inputs and the dimensions to test it on.

    Attributes:
        make: From the number of input dimensions to the kernel.
        dims: Dimensions to test.
        max_dim: The last dimension in which the kernel is valid. The test checks
            that the next one is refused, or has a negative eigenvalue.
        inputs: From ``(key, num_points, num_dims, spread)`` to the inputs.
        is_psd: Whether the kernel is valid at all.
        gradients: ``"all"``, ``"parameters"`` (rough or discrete inputs) or
            ``"none"`` with the reason in a comment.
    """

    make: Callable[[int], kl.AbstractKernel]
    dims: tuple[int, ...] = (1, 2, 3, 5)
    max_dim: int | None = None
    inputs: Callable = random_box
    is_psd: bool = True
    gradients: str = "all"


def _wild_lengthscale(x):
    # a factor of 20 over a box of side 3
    return 0.1 + 0.95 * (1.0 + jnp.sin(4.0 * jnp.sum(x)))


def _wild_covariance(x):
    return _wild_lengthscale(x) ** 2 * jnp.eye(x.shape[0])


def _rotation(d):
    return jnp.eye(d) + 0.4 * jnp.triu(jnp.ones((d, d)), 1)


def _tree():
    tree = kl.RootedTree.from_parents([-1, 0, 1, 1, 2, 2], [0.0, 2.0, 3.0, 4.0, 1, 2])
    return tree.sites([1, 2, 3, 4, 5, 3], [1.0, 1.0, 1.0, 0.5, 1.0, 2.0])


_GRAPH = kl.grid_graph((5, 4))
_MESH = icosphere(1)
_MESH_NODES = _MESH[0].shape[0]
_GLOBE = {"dims": (2,), "inputs": on_the_globe}

CASES: dict[str, KernelCase] = {
    # stationary
    "RBF": KernelCase(lambda d: kl.RBF(jnp.linspace(0.5, 1.5, d), 1.3)),
    "Matern": KernelCase(lambda d: kl.Matern(0.9, 1.7, nu=1.5)),
    "Matern-1/2": KernelCase(lambda d: kl.Matern(0.9, 1.7, nu=0.5)),
    "Matern-5/2": KernelCase(lambda d: kl.Matern(0.9, 1.7, nu=2.5)),
    "RationalQuadratic": KernelCase(lambda d: kl.RationalQuadratic(0.8, 1.1, 1.7)),
    "Periodic": KernelCase(lambda d: kl.Periodic(0.6, 1.3, 1.7), max_dim=1),
    "Cosine": KernelCase(lambda d: kl.Cosine(1.3, 1.7), max_dim=1),
    "SpectralMixture": KernelCase(
        lambda d: kl.SpectralMixture(
            jnp.array([1.0, 0.4]),
            jnp.stack([jnp.linspace(0.3, 0.9, d), jnp.linspace(-1.2, 0.4, d)]),
            jnp.array([[0.1] * d, [0.3] * d]),
        )
    ),
    "White": KernelCase(lambda d: kl.White(0.5), gradients="parameters"),
    "Constant": KernelCase(lambda d: kl.Constant(1.8)),
    "Stable": KernelCase(lambda d: kl.Stable(0.8, 1.2, alpha=1.3)),
    "GeneralizedCauchy": KernelCase(
        lambda d: kl.GeneralizedCauchy(0.8, 1.2, alpha=1.3, beta=0.7)
    ),
    "Spherical": KernelCase(lambda d: kl.Spherical(1.3), max_dim=3),
    "Cubic": KernelCase(lambda d: kl.Cubic(1.3), max_dim=3),
    "Pentaspherical": KernelCase(lambda d: kl.Pentaspherical(1.3), max_dim=3),
    "HoleEffect": KernelCase(lambda d: kl.HoleEffect(0.3), max_dim=3),
    "Wendland": KernelCase(lambda d: kl.Wendland(1.5), max_dim=3),
    # non-stationary
    "Linear": KernelCase(lambda d: kl.Linear(0.8, 0.3)),
    "SphericalLinear": KernelCase(
        lambda d: kl.SphericalLinear(0.6, 1.4, bias=0.3, center=0.2)
    ),
    "Polynomial": KernelCase(lambda d: kl.Polynomial(0.8, 0.3, degree=3)),
    "Tanh": KernelCase(lambda d: kl.Tanh(0.8, 0.5, -0.3), is_psd=False),
    "Distance": KernelCase(lambda d: kl.Distance(0.8, exponent=1.3)),
    "Index": KernelCase(
        lambda d: kl.Index(
            jnp.array([[1.0, 0.2], [0.5, -1.0], [-0.3, 0.7]]), jnp.array([0.1, 0.0, 2])
        ),
        dims=(1,),
        inputs=labels_first,
        gradients="parameters",
    ),
    "Gibbs": KernelCase(lambda d: kl.Gibbs(_wild_lengthscale)),
    "PaciorekSchervish": KernelCase(
        lambda d: kl.PaciorekSchervish(_wild_covariance, base="matern32")
    ),
    "FeatureKernel": KernelCase(
        lambda d: kl.FeatureKernel(lambda x: jnp.concatenate([x, jnp.sin(x)]))
    ),
    "Orthogonal": KernelCase(
        lambda d: kl.Orthogonal(kl.RBF(0.7, 1.2), kl.GaussianDensity(0.5, 0.8)),
        dims=(1,),
    ),
    "Orthogonal-points": KernelCase(
        lambda d: kl.Orthogonal(
            kl.Matern(0.7, nu=2.5), kl.EmpiricalDensity(jnp.linspace(0.0, 2.0, 9))
        ),
        dims=(1,),
    ),
    "Additive": KernelCase(
        lambda d: kl.Additive(
            [
                kl.Orthogonal(kl.RBF(0.5 + 0.2 * i), kl.GaussianDensity(0.2 * i, 1.0))
                for i in range(d)
            ],
            jnp.linspace(1.0, 0.3, min(d, 3) + 1),
        )
    ),
    # composition
    "Sum": KernelCase(lambda d: kl.RBF(0.7) + kl.Linear(0.5)),
    "Product": KernelCase(lambda d: kl.RBF(0.7) * kl.Linear(0.5, 0.2)),
    "Scaled": KernelCase(lambda d: 2.5 * kl.Matern(nu=1.5)),
    "ActiveDims": KernelCase(lambda d: kl.RBF(0.9).select((d - 1,))),
    "Warped": KernelCase(lambda d: kl.Warped(kl.RBF(0.9), jnp.tanh)),
    "Periodised": KernelCase(
        lambda d: kl.Periodised(kl.Matern(0.8, nu=2.5), jnp.linspace(1.0, 2.0, d))
    ),
    "Modulated": KernelCase(
        lambda d: kl.Modulated(kl.RBF(0.7), lambda x: 1.0 + 0.9 * jnp.sin(x[0]))
    ),
    "ChangePoints": KernelCase(
        lambda d: kl.ChangePoints((kl.RBF(0.3), kl.Matern(0.9)), [0.2], width=0.1)
    ),
    "Residual": KernelCase(
        lambda d: kl.Residual(
            kl.RBF(0.7), kl.nystrom_kernel(kl.RBF(0.7), random_box(jr.key(9), 5, d, 3))
        )
    ),
    "Derivative": KernelCase(lambda d: kl.Derivative(kl.RBF(0.7), dx=0, dy=0)),
    "DerivativeIndexed": KernelCase(
        lambda d: kl.DerivativeIndexed(kl.Matern(0.9, nu=2.5)),
        inputs=values_and_slopes,
        gradients="parameters",
    ),
    "Tapered": KernelCase(
        lambda d: kl.Tapered(kl.Matern(nu=1.5), kl.Wendland(2.0)), dims=(1, 2, 3)
    ),
    "LinearTransform": KernelCase(
        lambda d: kl.LinearTransform(kl.RBF(0.8), _rotation(d))
    ),
    "GeometricAnisotropy": KernelCase(
        lambda d: kl.GeometricAnisotropy(
            kl.Matern(nu=1.5),
            angles=0.7 if d == 2 else jnp.array([0.7, 0.2, -0.4]),
            ratios=0.5 if d == 2 else jnp.array([0.5, 0.8]),
        ),
        dims=(2, 3),
    ),
    # space and time
    "Gneiting": KernelCase(
        lambda d: kl.Gneiting(space_dims=d - 1, beta=0.7), dims=(2, 3, 5)
    ),
    "Advected": KernelCase(
        lambda d: kl.Advected(kl.RBF(0.7), jnp.linspace(1.0, -0.5, d - 1)),
        dims=(2, 3, 5),
    ),
    "RandomAdvectionRBF": KernelCase(
        lambda d: kl.RandomAdvectionRBF(
            jnp.linspace(1.0, -0.5, d - 1), 0.5 * jnp.eye(d - 1), lengthscale=0.7
        ),
        dims=(2, 3),
    ),
    "LinearModelKernel": KernelCase(
        lambda d: kl.LinearModelKernel.from_rates(
            jnp.array([[0.4] * (d - 1), [-0.7] * (d - 1)]),
            -0.2 - 1j * jnp.array([0.5, -0.2]),
            jnp.array([1.1, 0.6]),
        ),
        dims=(2, 3),
    ),
    # vector fields
    "CurlFree": KernelCase(
        lambda d: kl.CurlFree(kl.RBF(0.8)),
        dims=(2, 3),
        inputs=vectors,
        gradients="parameters",
    ),
    "DivergenceFree": KernelCase(
        lambda d: kl.DivergenceFree(kl.RBF(0.8)),
        dims=(2, 3),
        inputs=vectors,
        gradients="parameters",
    ),
    "Helmholtz": KernelCase(
        lambda d: kl.Helmholtz(kl.RBF(0.8), kl.RBF(0.5, 2.0)),
        dims=(2, 3),
        inputs=vectors,
        gradients="parameters",
    ),
    # the sphere
    "Chordal": KernelCase(lambda d: kl.Chordal(kl.Matern(0.6, nu=1.5)), **_GLOBE),
    "GreatCircleExponential": KernelCase(
        lambda d: kl.GreatCircleExponential(0.6), **_GLOBE
    ),
    "GreatCirclePoweredExponential": KernelCase(
        lambda d: kl.GreatCirclePoweredExponential(0.6, alpha=0.8), **_GLOBE
    ),
    "GreatCircleSpherical": KernelCase(
        lambda d: kl.GreatCircleSpherical(0.6), **_GLOBE
    ),
    "GreatCircleAskey": KernelCase(lambda d: kl.GreatCircleAskey(0.6), **_GLOBE),
    "GreatCircleWendland": KernelCase(lambda d: kl.GreatCircleWendland(0.9), **_GLOBE),
    "GreatCircleCauchy": KernelCase(lambda d: kl.GreatCircleCauchy(0.6), **_GLOBE),
    "SphereHeat": KernelCase(
        lambda d: kl.SphereHeat(max_degree=24, lengthscale=0.4), **_GLOBE
    ),
    "SphereMatern": KernelCase(
        lambda d: kl.SphereMatern(max_degree=24, lengthscale=0.4), **_GLOBE
    ),
    "SphereSeries": KernelCase(
        lambda d: kl.SphereSeries(lambda lam: jnp.exp(-0.1 * lam), max_degree=24),
        **_GLOBE,
    ),
    "JunStein": KernelCase(
        lambda d: kl.JunStein(
            kl.Chordal(kl.Matern(0.6, nu=2.5)),
            lambda phi: 0.3 * jnp.cos(phi),
            lambda phi: 0.2 * jnp.cos(phi),
            lambda phi: 1.0 + 0.5 * jnp.sin(phi),
        ),
        **_GLOBE,
    ),
    "LatitudeScaled": KernelCase(
        lambda d: kl.LatitudeScaled(
            kl.Chordal(kl.RBF(0.6)), lambda phi: 1.0 + 0.5 * jnp.cos(phi)
        ),
        **_GLOBE,
    ),
    # graphs, meshes, trees: the inputs are nodes
    "GraphHeat": KernelCase(
        lambda d: kl.GraphHeat(_GRAPH, 1.5),
        dims=(1,),
        inputs=indices(20),
        gradients="parameters",
    ),
    "GraphMatern": KernelCase(
        lambda d: kl.GraphMatern(_GRAPH, nu=1.5, lengthscale=1.5),
        dims=(1,),
        inputs=indices(20),
        gradients="parameters",
    ),
    "MeshHeat": KernelCase(
        lambda d: kl.MeshHeat(*_MESH, lengthscale=0.5, n_components=20),
        dims=(1,),
        inputs=indices(_MESH_NODES),
        gradients="none",
    ),
    "MeshMatern": KernelCase(
        lambda d: kl.MeshMatern(*_MESH, lengthscale=0.5, nu=1.5, n_components=20),
        dims=(1,),
        inputs=indices(_MESH_NODES),
        gradients="none",
    ),
    "TailDown": KernelCase(
        lambda d: kl.TailDown(_tree(), "spherical", range=6.0),
        dims=(1,),
        inputs=indices(6),
        gradients="none",
    ),
    "TailUp": KernelCase(
        lambda d: kl.TailUp(_tree(), "spherical", range=6.0),
        dims=(1,),
        inputs=indices(6),
        gradients="none",
    ),
}


def smallest_eigenvalue(gram: Float[Array, "N N"]) -> tuple[float, float]:
    """``(lambda_min, the tolerance 10 N eps lambda_max)``."""
    values = jnp.linalg.eigvalsh(0.5 * (gram + gram.T))
    eps = jnp.finfo(gram.dtype).eps
    return float(values[0]), float(10 * gram.shape[0] * eps * values[-1])


__all__ = ["CASES", "KernelCase", "random_box", "smallest_eigenvalue"]

"""Mesh kernels: Matérn and heat from FEM Laplace-Beltrami eigenpairs (GEO21)."""

from __future__ import annotations

import math

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from functax.geometry import icosphere

import kernellib as kl
from kernellib._einx import einsum, rearrange


def _grid_mesh(
    n: int, h: float, keep=None
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    """Right-triangle mesh of the ``n h x n h`` square, minus dropped triangles.

    ``keep(cx, cy)`` decides from a triangle's centroid whether to keep it;
    unused vertices are dropped. Returns the vertices, triangles and a map
    from grid index ``(i, j)`` to vertex index.
    """
    triangles = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            for tri in ((a, b, c), (a, c, d)):
                cx = h * sum(p[0] for p in tri) / 3.0
                cy = h * sum(p[1] for p in tri) / 3.0
                if keep is None or keep(cx, cy):
                    triangles.append(tri)
    used = sorted({p for tri in triangles for p in tri})
    index = {p: k for k, p in enumerate(used)}
    vertices = h * np.array(used, dtype=float)
    tris = np.array([[index[p] for p in tri] for tri in triangles])
    return vertices, tris, index


def _indices(*idx: int) -> jax.Array:
    return einx.id("n -> n 1", jnp.asarray(idx, dtype=float))


def _all_vertices(k: kl.AbstractMeshKernel) -> jax.Array:
    return einx.id("n -> n 1", jnp.arange(k.vertices.shape[0], dtype=float))


@pytest.fixture(scope="module")
def ico2() -> tuple[jax.Array, jax.Array]:
    return icosphere(2)


@pytest.fixture(scope="module")
def ico4_matern() -> kl.MeshMatern:
    V, T = icosphere(4)  # 2562 vertices, h ~ 0.075
    # 196 = (13 + 1)^2: the degree-0..13 clusters exactly.
    return kl.MeshMatern(V, T, lengthscale=0.5, nu=1.5, n_components=196)


# --- eigenvalues -------------------------------------------------------------


@pytest.mark.slow
def test_square_eigenvalues_approach_neumann() -> None:
    # Neumann Laplacian on [0, 1]^2: pi^2 (m^2 + n^2). The lumped-mass P1
    # error is O(h^2) (~ (pi m h)^2 / 12, 0.7 % at m = 3, h = 1/32).
    V, T, _ = _grid_mesh(32, 1.0 / 32)
    k = kl.MeshMatern(V, T, n_components=10)
    exact = sorted(math.pi**2 * (m * m + n * n) for m in range(5) for n in range(5))
    exact = np.array(exact[:10])
    lam = np.asarray(k.eigenvalues)
    assert abs(lam[0]) < 1e-8
    np.testing.assert_allclose(lam[1:], exact[1:], rtol=0.01)


@pytest.mark.slow
def test_icosphere_eigenvalues_cluster_at_l_l_plus_1(ico4_matern) -> None:
    # S^2: l (l + 1) with multiplicity 2l + 1. FEM error at level 4 is O(h^2),
    # measured <= 0.7 % for l <= 4; the issue's bound is 2 %.
    lam = np.asarray(ico4_matern.eigenvalues)
    assert abs(lam[0]) < 1e-8
    for ell in range(1, 5):
        cluster = lam[ell**2 : (ell + 1) ** 2]
        np.testing.assert_allclose(cluster, ell * (ell + 1), rtol=0.02)
    # The next cluster starts above l = 4's.
    assert lam[25] > 1.2 * lam[24]


@pytest.mark.slow
def test_icosphere_matern_matches_sphere_matern(ico4_matern) -> None:
    # Same truncation (degrees 0..13 = 196 eigenpairs) on both sides, so the
    # gap is the FEM error of eigenpairs and of the mesh's area (an inscribed
    # polyhedron): measured 0.86 % relative Frobenius; the issue asks 2 %.
    k = ico4_matern
    sphere = kl.SphereMatern(lengthscale=0.5, nu=1.5, max_degree=13)
    K_mesh = k(_all_vertices(k), _all_vertices(k))
    K_sphere = sphere(k.vertices, k.vertices)
    rel = jnp.linalg.norm(K_mesh - K_sphere) / jnp.linalg.norm(K_sphere)
    assert float(rel) < 0.02


@pytest.mark.slow
def test_lanczos_matches_dense(ico2) -> None:
    V, T = ico2
    # 64 = (7 + 1)^2 closes the degree-7 cluster, so the Gram is unique even
    # though the eigenvectors inside a cluster are not.
    dense = kl.MeshMatern(V, T, lengthscale=0.4, n_components=64)
    lanczos = kl.MeshMatern(
        V, T, lengthscale=0.4, n_components=64, method="lanczos", key=jax.random.key(1)
    )
    np.testing.assert_allclose(lanczos.eigenvalues, dense.eigenvalues, atol=1e-8)
    X = _all_vertices(dense)
    np.testing.assert_allclose(lanczos(X, X), dense(X, X), atol=1e-8)


# --- kernel properties -------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("cls", [kl.MeshMatern, kl.MeshHeat])
def test_psd_and_area_weighted_variance(ico2, cls) -> None:
    V, T = ico2
    k = cls(V, T, lengthscale=0.4, variance=1.7, n_components=100)
    X = _all_vertices(k)
    K = k(X, X)
    np.testing.assert_allclose(K, rearrange(K, "i j -> j i"), atol=1e-12)
    assert float(jnp.min(jnp.linalg.eigvalsh(K))) > -1e-10
    # sum_v C_vv k(v, v) / A = sigma^2 by the C-orthonormality of phi.
    mean = jnp.sum(k.mass * jnp.diag(K)) / jnp.sum(k.mass)
    np.testing.assert_allclose(mean, 1.7, rtol=1e-10)
    np.testing.assert_allclose(k.diag(X), jnp.diag(K), rtol=1e-10)
    # C-orthonormal eigenvectors.
    weighted = einx.multiply("v i, v -> v i", k.eigenvectors, k.mass)
    gram = einsum(weighted, k.eigenvectors, "v i, v j -> i j")
    np.testing.assert_allclose(gram, jnp.eye(100), atol=1e-10)


@pytest.mark.slow
def test_gradient_wrt_lengthscale_is_finite(ico2) -> None:
    V, T = ico2
    k = kl.MeshMatern(V, T, lengthscale=0.4, n_components=50)
    X = _indices(0, 5, 40, 100)

    def f(ell):
        return jnp.sum(eqx.tree_at(lambda m: m.lengthscale, k, ell)(X, X))

    g = jax.grad(f)(jnp.asarray(0.4))
    assert bool(jnp.isfinite(g)) and float(g) != 0.0
    gk = eqx.filter_grad(lambda m: jnp.sum(m(X, X)))(k)
    assert bool(jnp.isfinite(gk.lengthscale) & jnp.isfinite(gk.variance))


@pytest.mark.slow
def test_points_interpolate_the_vertex_basis(ico2) -> None:
    V, T = ico2
    k = kl.MeshHeat(V, T, lengthscale=0.5, n_components=64)
    idx = _indices(3, 17, 90)
    np.testing.assert_allclose(k(V[3:4], V[17:18]), k(idx[:1], idx[1:2]), atol=1e-10)
    # Face centroids: barycentric (1/3, 1/3, 1/3) averages of their corners.
    P = einx.mean("t [3] d -> t d", V[T[:5]])
    corners = einx.mean("t [3] m -> t m", k.eigenvectors[T[:5]])
    np.testing.assert_allclose(k.eigenfunctions(P), corners, atol=1e-10)
    K = k(P, P)
    assert float(jnp.min(jnp.linalg.eigvalsh(K))) > -1e-10


def test_vertex_indices_jit(ico2) -> None:
    V, T = ico2
    k = kl.MeshMatern(V, T, lengthscale=0.4, n_components=30)
    X = _indices(0, 1, 2, 3)
    jitted = eqx.filter_jit(lambda m, x: m(x, x))(k, X)
    np.testing.assert_allclose(jitted, k(X, X), atol=1e-12)
    # Integer indices work too.
    np.testing.assert_allclose(k(X.astype(jnp.int32), X), k(X, X))


def test_to_operator_keeps_low_rank(ico2) -> None:
    V, T = ico2
    k = kl.MeshMatern(V, T, lengthscale=0.4, n_components=30)
    X = _all_vertices(k)
    op = kl.to_operator(k, X)
    assert isinstance(op, gaussx_linalg.LowRankUpdate)
    np.testing.assert_allclose(op.as_matrix(), k(X, X), atol=1e-10)


@pytest.mark.slow
def test_barrier_reduces_correlation_across_a_gap() -> None:
    # A U-shaped domain on [0, 3]^2: the slot x in (1, 2), y > 0.8 is land.
    # a = (0.9, 2.5) and b = (2.1, 2.5) face each other across the slot;
    # c = (0.9, 1.3) is as far from a, along the same arm.
    h = 0.1
    V, T, index = _grid_mesh(30, h, keep=lambda x, y: not (1.0 < x < 2.0 and y > 0.8))
    k = kl.MeshMatern(V, T, lengthscale=1.0, nu=1.5, n_components=150)
    a, b, c = index[(9, 25)], index[(21, 25)], index[(9, 13)]
    np.testing.assert_allclose(
        np.linalg.norm(V[a] - V[b]), np.linalg.norm(V[a] - V[c]), rtol=1e-12
    )
    K = k(_indices(a), _indices(b, c))
    across, along = float(K[0, 0]), float(K[0, 1])
    assert across < 0.5 * along
    # A Euclidean Matérn cannot tell them apart.
    euclid = kl.Matern(lengthscale=1.0, nu=1.5)(V[a : a + 1], V[[b, c]])
    np.testing.assert_allclose(euclid[0, 0], euclid[0, 1], rtol=1e-12)


# --- validation --------------------------------------------------------------


def test_validation(ico2) -> None:
    V, T = ico2
    with pytest.raises(ValueError, match="triangles"):
        kl.MeshMatern(V, T[:, :2])
    with pytest.raises(ValueError, match="vertices"):
        kl.MeshMatern(V[:, :1], T)
    with pytest.raises(ValueError, match="belong to a triangle"):
        kl.MeshMatern(jnp.concatenate([V, V[:1]]), T)
    with pytest.raises(ValueError, match="method"):
        kl.MeshHeat(V, T, method="arpack")
    with pytest.raises(ValueError, match="nu"):
        kl.MeshMatern(V, T, nu=0.0)
    with pytest.raises(ValueError, match="n_components"):
        kl.MeshHeat(V, T, n_components=0)
    k = kl.MeshHeat(V, T, n_components=500)
    assert k.n_components == V.shape[0]  # capped at V
    with pytest.raises(ValueError, match="vertex indices"):
        k(jnp.zeros((3, 2)), jnp.zeros((3, 2)))


# --- the finite-element operators (gh-327) ---------------------------------


def _planar_mesh() -> tuple[jax.Array, np.ndarray]:
    V, T, _ = _grid_mesh(5, 0.2)
    return jnp.asarray(V), T


def _surface_mesh() -> tuple[jax.Array, np.ndarray]:
    V, T = icosphere(3)
    return jnp.asarray(V, dtype=jnp.float64), np.asarray(T)


MESHES = [
    pytest.param(_planar_mesh, id="planar"),
    pytest.param(_surface_mesh, id="ico"),
]


@pytest.mark.slow
@pytest.mark.parametrize("mesh", MESHES)
def test_fem_matrices_are_a_mass_and_a_laplacian(mesh) -> None:
    V, T = mesh()
    C, G = kl.mesh_fem_matrices(V, T)
    assert isinstance(C, lx.DiagonalLinearOperator)
    assert isinstance(G, gaussx_linalg.SparseOperator)
    assert lx.is_symmetric(G) and lx.is_positive_semidefinite(G)
    dense = G.as_matrix()
    assert jnp.allclose(dense, rearrange(dense, "v w -> w v"), atol=1e-12)
    # G annihilates the constants, and its spectrum is non-negative.
    assert jnp.allclose(G.mv(jnp.ones(V.shape[0])), 0.0, atol=1e-10)
    assert float(jnp.linalg.eigvalsh(dense).min()) > -1e-10
    # The lumped mass sums to the area of the triangles.
    # Heron-free form: 16 |t|² = 4 |e₁|² |e₂|² − (2 e₁ᵀ e₂)² for two edges.
    corners = V[T]
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    dot = einsum(e1, e2, "t d, t d -> t")
    squared = einsum(e1, e1, "t d, t d -> t") * einsum(e2, e2, "t d, t d -> t")
    area = 0.5 * jnp.sqrt(squared - dot**2)
    assert jnp.allclose(jnp.sum(C.diagonal), jnp.sum(area), rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("mesh", MESHES)
def test_fem_projector_reproduces_vertices_and_linear_functions(mesh) -> None:
    V, T = mesh()
    A = kl.mesh_fem_projector(V, T, V)
    assert isinstance(A, gaussx_linalg.SparseOperator)
    assert jnp.allclose(A.as_matrix(), jnp.eye(V.shape[0]), atol=1e-10)
    centroids = einx.mean("t [c] d", V[T])
    P = kl.mesh_fem_projector(V, T, centroids)
    assert P.in_size() == V.shape[0] and P.out_size() == T.shape[0]
    assert jnp.allclose(P.mv(jnp.ones(V.shape[0])), 1.0, atol=1e-12)
    # The centroid of a triangle has weight 1/3 on each of its corners.
    assert jnp.allclose(P.as_matrix()[0, T[0]], 1.0 / 3.0, atol=1e-10)


def test_fem_projector_takes_a_triangle_index_and_traced_points() -> None:
    V, T = _planar_mesh()
    index = np.arange(T.shape[0])
    centroids = einx.mean("t [c] d", V[T])
    located = kl.mesh_fem_projector(V, T, centroids).as_matrix()

    def dense(points):
        return kl.mesh_fem_projector(V, T, points, triangle_index=index).as_matrix()

    assert jnp.allclose(jax.jit(dense)(centroids), located, atol=1e-12)


def test_fem_matrices_differentiate_in_the_vertices() -> None:
    V, T = _planar_mesh()

    def energy(vertices):
        C, G = kl.mesh_fem_matrices(vertices, T)
        f = vertices[:, 0] ** 2
        return f @ G.mv(f) + jnp.sum(C.diagonal)

    assert jnp.all(jnp.isfinite(jax.grad(energy)(V)))


def test_fem_operators_reject_a_bad_mesh() -> None:
    V, T = _planar_mesh()
    with pytest.raises(ValueError, match="must lie in"):
        kl.mesh_fem_matrices(V, T + V.shape[0])
    with pytest.raises(ValueError, match="does not lie on the mesh"):
        kl.mesh_fem_projector(V, T, jnp.array([[50.0, 50.0]]))


@pytest.mark.parametrize("mesh", MESHES)
def test_fem_operators_equal_the_gaussx_ones(mesh) -> None:
    # gaussx removes fem_matrices and fem_projector in gaussx#931.
    if not hasattr(gaussx_linalg, "fem_matrices"):
        pytest.skip("this gaussx has no fem_matrices")
    V, T = mesh()
    C, G = kl.mesh_fem_matrices(V, T)
    C_ref, G_ref = gaussx_linalg.fem_matrices(V, T)
    assert jnp.allclose(C.diagonal, C_ref.diagonal, rtol=0.0, atol=1e-12)
    assert jnp.allclose(G.as_matrix(), G_ref.as_matrix(), rtol=0.0, atol=1e-12)
    points = einx.mean("t [c] d", V[T])
    A = kl.mesh_fem_projector(V, T, points)
    A_ref = gaussx_linalg.fem_projector(V, T, points)
    assert jnp.allclose(A.as_matrix(), A_ref.as_matrix(), rtol=0.0, atol=1e-12)

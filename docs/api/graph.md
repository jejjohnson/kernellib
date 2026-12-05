# Graphs

Weighted, undirected graphs on `N` points, from neighbour search to
Laplacians, eigenpairs, graph kernels and the structure matrices of
intrinsic GMRFs. Everything here is importable from the top level
(`kl.knn_graph`, `kl.GridGraph`, ...); the pure-array graph spectra are in
`kernellib.functional`.

A graph is its symmetric adjacency $W$ (non-negative, zero diagonal), with
degrees $D = \operatorname{diag}(W\mathbf 1)$ and Laplacian $L = D - W$, or a
normalised form $L_{\text{sym}} = D^{-1/2} L D^{-1/2}$,
$L_{\text{rw}} = D^{-1} L$. Two representations:

| Representation | Names | Scales to |
|---|---|---|
| dense `N x N` arrays | `nearest_neighbors` → `adjacency_matrix` → `graph_laplacian`; the graph kernels | a few thousand nodes |
| sparse `Graph` / `GridGraph` | the builders, `laplacian_eigpairs`, `structure_matrix` | millions of nodes (a `GridGraph` stores no edges) |

The graph embeddings that are built on these graphs (`LaplacianEigenmaps`,
`SchrodingerEigenmaps`, the projections and the Schrödinger potentials) are
on the [Decomposition](decomposition.md) page.

The [graphs and spatial models example](../../graphs-and-spatial/) walks
through grid graphs with Kronecker eigenpairs, graph Matérn priors,
proximity graphs and ICAR structure matrices.

## Graph types

`Graph` stores a weighted, undirected graph as a static edge list
(`GraphTopology`, each edge once) and one traced weight per edge. Its
Laplacian, adjacency and incidence matrices are `gaussx_linalg.SparseOperator`s whose
pattern is built once from the topology, so a sparse Cholesky's symbolic
analysis is reused across reweightings, `jit` and `vmap`. `GridGraph` is a
lattice in row-major node order that never stores its edges; with
`connectivity="face"` its Laplacian is a nested `gaussx_linalg.KroneckerSum` of 1-D
path (or, per periodic axis, cycle) Laplacians.

```python
g = kl.GridGraph((1024, 1024))  # 10^6 nodes, no edge list stored
L = g.laplacian_operator()  # gaussx_linalg.KroneckerSum(L_1024, L_1024)
roughness = g.dirichlet_energy(einx.id("h w -> (h w)", image))
B = graph.incidence_operator()  # (E, N), B^T B = L
```

::: kernellib.AbstractGraph

::: kernellib.Graph

::: kernellib.GraphTopology

::: kernellib.GridGraph

## Builders

Builders run eagerly (outside `jit`) and return a `Graph` or `GridGraph`
whose weights are differentiable. `weighting` is `"heat"`
($\exp(-d^2/2\sigma^2)$, the default), `"connectivity"`, `"cosine"` or any
kernellib kernel; `bandwidth="local"` gives self-tuning heat weights.
`graph_from_edges` is the seam for edge lists from city2graph, libpysal,
NetworkX or OpenStreetMap: pass lengths as `distances`, not as `weights`.

```python
spectral = kl.knn_graph(X, 10, weighting=kl.RBF(lengthscale=0.5))
spatial = kl.grid_graph(cube.shape[:2])  # pixels that are adjacent
cahill = kl.edge_weights(spatial, X, kl.RBF(lengthscale=0.5))  # adjacent AND alike
roads = kl.graph_from_edges(src, dst, n_nodes, distances=length_m, weighting="heat")
connected = kl.knn_graph(X, 5, ensure_connected=True)  # Borůvka bridges
```

::: kernellib.knn_graph

::: kernellib.graph_from_neighbors

::: kernellib.radius_graph

::: kernellib.radius_neighbors

::: kernellib.grid_graph

::: kernellib.graph_from_adjacency

::: kernellib.graph_from_edges

::: kernellib.edge_weights

## Proximity graphs

For spatial points in 2-D or 3-D, the Delaunay, Gabriel and relative
neighbourhood graphs need no `k`: they are nested,
EMST ⊆ RNG ⊆ GG ⊆ DT, so each is connected, with $O(N)$ edges. The
triangulation is `scipy.spatial.Delaunay` (imported lazily), and `weighting`
applies to the edge lengths as in `graph_from_edges`. For higher dimensions
use `knn_graph`.

```python
stations = kl.gabriel_graph(station_xy, weighting="connectivity")  # no k to tune
prior = kl.structure_matrix(stations)  # an ICAR on irregular monitoring sites
```

::: kernellib.delaunay_graph

::: kernellib.gabriel_graph

::: kernellib.relative_neighborhood_graph

## Neighbour search and dense adjacency

`nearest_neighbors` finds each point's k nearest other points. The default is
an exact, batched brute-force search in JAX. For large ``N`` choose
``backend="pynndescent"`` (approximate NN-descent, extra `kernellib[neighbors]`)
or ``backend="sklearn"`` (extra `kernellib[sklearn]`); both are imported only
when chosen. `adjacency_matrix` turns the graph into symmetric heat-kernel or
0/1 weights, and `graph_laplacian` gives $L = D - W$ or a normalised form.

```python
graph = kl.nearest_neighbors(X, 10, backend="pynndescent", random_state=0)
W = kl.adjacency_matrix(graph, weighting="heat")  # sigma: median distance
L = kl.graph_laplacian(W, "symmetric")
```

::: kernellib.nearest_neighbors

::: kernellib.KNNGraph

::: kernellib.adjacency_matrix

::: kernellib.graph_laplacian

## Laplacian eigenpairs

`laplacian_eigpairs(graph, n)` returns the `n` smallest eigenpairs, ascending
and sign-fixed (each eigenvector's largest-magnitude entry is positive). The
method follows the graph's type: closed-form Kronecker eigenpairs for a
face-connected `GridGraph` (a `2000 x 2000` grid in seconds), dense `eigh`
otherwise. Pass `method="lanczos"` (JAX, differentiable; needs a `key`) or
`method="arpack"` (SciPy, CPU) for large sparse graphs. `"lanczos"` checks
the residual $\|L u - \lambda u\|$ of every pair it returns: an unconverged
run is repeated with a larger Krylov space (`oversample` doubled up to
`max_oversample`), and then raises a `RuntimeError` rather than return wrong
eigenpairs (under `jit`: one run, checked by `equinox.error_if`). A
disconnected graph has one zero eigenvalue per component:
`n_components_graph` counts them.

```python
lam, U = kl.laplacian_eigpairs(kl.grid_graph((2000, 2000)), 256)  # Kronecker
lam, U = kl.laplacian_eigpairs(river_network, 128, method="lanczos", key=key)
```

::: kernellib.laplacian_eigpairs

::: kernellib.n_components_graph

## Graph kernels

Spectral functions of the Laplacian, $K = U f(\Lambda) U^\top$: positive
semidefinite similarities between the nodes of a graph (Smola & Kondor, 2003).

| Kernel | $f(\lambda)$ |
|---|---|
| `diffusion_kernel` | $e^{-\beta\lambda}$ |
| `regularized_laplacian_kernel` | $(1 + \sigma^2\lambda)^{-1}$ |
| `random_walk_kernel` | $(a - \lambda)^p$ |
| `cosine_graph_kernel` | $\cos(\pi\lambda/4)$ |
| `commute_time_kernel` | $\lambda^{+}$ (pseudo-inverse) |
| `matern_graph_kernel` | $(2\nu/\ell^2 + \lambda)^{-\nu}$, normalised to average variance $\sigma^2$ |

Every graph kernel takes an adjacency matrix or any graph (`Graph`,
`GridGraph`). They are dense: an `N x N` eigendecomposition. For a large graph,
take the smallest eigenpairs from `laplacian_eigpairs` and weight them with
[`functional.graph_matern_spectrum`][kernellib.functional.graph_matern_spectrum]
or [`graph_heat_spectrum`][kernellib.functional.graph_heat_spectrum] (on the
[Functional](functional.md) page), which is a truncated, rank-`M` prior:

```python
lam, U = kl.laplacian_eigpairs(sensors, 200, normalization="symmetric")
phi = kl.functional.graph_matern_spectrum(
    lam, nu=1.5, lengthscale=2.0, n_nodes=sensors.n_nodes
)
f = einx.dot("n m, m -> n", U, jnp.sqrt(phi) * jax.random.normal(key, (200,)))
```

The graph Matérn kernel's $\nu$ is the SPDE exponent ($\kappa^2 = 2\nu/\ell^2$):
no dimension enters it. As $\nu \to \infty$ it tends to the diffusion kernel
with $\beta = \ell^2/2$.

::: kernellib.matern_graph_kernel

::: kernellib.diffusion_kernel

::: kernellib.regularized_laplacian_kernel

::: kernellib.random_walk_kernel

::: kernellib.cosine_graph_kernel

::: kernellib.commute_time_kernel

## GMRF structure

The graph side of intrinsic GMRFs (Besag / ICAR, BYM2) in gaussx and
pyrox-lgm. `structure_matrix(graph)` is the Besag structure $R = L$ (a
`gaussx_linalg.SparseOperator`, or a `gaussx_linalg.KroneckerSum` on a grid), and with
`scaled=True` it is BYM2-scaled per connected component.
`graph_null_space` gives the sum-to-zero constraints, one per component.
`mesh_graph(vertices, triangles, weighting="cotangent")` has the P1 FEM
stiffness matrix as its Laplacian.

```python
counties = kl.graph_from_adjacency(queen_contiguity)
R = kl.structure_matrix(counties, scaled=True)  # s * L, ready for BYM2
N0 = kl.graph_null_space(counties)  # one column per island group
mesh = kl.mesh_graph(vertices, triangles, weighting="cotangent")
```

**Covariance form and precision form on one graph.** The graph Matérn kernel
$(2\nu/\ell^2 + \lambda)^{-\nu}$ and gaussx's SPDE precision
$\tau^2(\kappa^2 + \lambda)^{\alpha}$ are the same prior, with $\nu = \alpha$ and
`lengthscale = sqrt(2 * alpha) / kappa`, once both are normalised to average
variance 1. Use `normalization="unnormalized"` on the graph side.

::: kernellib.structure_matrix

::: kernellib.graph_null_space

::: kernellib.mesh_graph

## Graph kernel classes and features

`GraphMatern` and `GraphHeat` are the kernel objects of `matern_graph_kernel`
and `diffusion_kernel` (with $\beta = \ell^2/2$): they hold the graph, take
`(N, 1)` integer node indices as inputs and are normalised to average
marginal variance $\sigma^2$, so they plug into `KRR`, `to_operator` and the
feature-map contract. Their Gram path is dense (a `V x V` eigendecomposition);
they are Gram-only kernels, with no pointwise form.

`GraphEigenFeatures(M)` is the rank-`M` alternative for a large graph: at
`fit` it takes the `M` smallest Laplacian eigenpairs (`laplacian_eigpairs`,
any `method`), and the features are
$\phi(i) = U_{i,:M}\,\operatorname{diag}(\sqrt{\Phi(\lambda_{1:M})})$. The
spectrum $\Phi$ is normalised over the **retained** eigenvalues,
$\sum_{k \le M} \Phi_k = V\sigma^2$, so the truncated prior has average
marginal variance $\sigma^2$ at every `M` (pyrox-gp's
`LaplacianInducingFeatures` makes the same choice). At `M = V` the features
reproduce the dense kernel. Lengthscale and variance stay differentiable;
the eigenpairs are fixed at `fit`.

```python
k = kl.GraphMatern(rivers, nu=1.5, lengthscale=5.0, normalization="unnormalized")
nodes = einx.id("n -> n 1", jnp.arange(rivers.n_nodes))
fm = kl.GraphEigenFeatures(256, method="lanczos").fit(k, nodes, key=key)
Phi = fm(nodes)  # (V, 256), no V x V matrix
```

::: kernellib.GraphMatern

::: kernellib.GraphHeat

::: kernellib.GraphEigenFeatures

## Rooted trees

A **rooted tree** is a tree with one root, edge lengths and an additive
weight function $\Omega$ (equal to 1 at the root and conserved at every
junction: a node's weight is the sum of its children's). Euclidean kernels
are wrong on such networks and are not even valid on path distance. The
tail-up and tail-down moving-average covariances of Ver Hoef & Peterson
(2010) are the standard valid models: they hold on **any** rooted tree,
binary or not, by construction. They do **not** extend to graphs with loops
(braided channels, meshed grids); for those use `matern_graph_kernel` or the
other graph kernels, and note that `RootedTree.from_graph` raises on a
graph that is not a tree. Other uses: sewer or drainage systems, radial
power-distribution feeders, airway or vascular trees, neuron dendrites.

`RootedTree` holds the tree (`from_parents`, or `from_graph` to orient a
tree-shaped `Graph` away from a root). Weights are a user array (checked for
additivity), `"leaf_count"` (Shreve order over the number of leaves) or
`"uniform"` (equal split at each junction). `RootedTree.sites(edge, offset)`
places points anywhere on the edges and computes, on the host in NumPy, the
`TreeSites`: path distance $h$, the distances $a \le b$ to the closest common
ancestor, the ancestor--descendant mask and the weights
$\pi_{ij} = \sqrt{\Omega(\text{leafward}) / \Omega(\text{rootward})}$.

`TailUp` is non-zero only between ancestor--descendant pairs,
$C = \pi_{ij}\,C_1(h_{ij})$; `TailDown` correlates every pair, as a function
of $h$ (connected pairs) or of $(a, b)$ (the others). Both take `(N, 1)` site
indices into the `TreeSites`, like the graph kernels, and combine by
addition into a full model.

```python
tree = kl.RootedTree.from_parents(parent, length)  # weights="leaf_count"
sites = tree.sites(edge, offset)  # points on edges, host-side
up = kl.TailUp(sites, "spherical", range=5.0)
k = up + kl.TailDown(sites, "exponential", range=2.0)
idx = einx.id("n -> n 1", jnp.arange(sites.n_sites))
K = k(idx, idx)  # (N, N), positive definite
```

### Stream networks

The construction was developed for stream networks and keeps the literature
names `TailUp` / `TailDown`; "up" reads as "away from the root".

| Here (general) | Stream networks (Ver Hoef & Peterson) |
|---|---|
| root | outlet |
| toward the root / toward the leaves | downstream / upstream |
| ancestor--descendant pair | flow-connected pair |
| junction: the closest common ancestor | confluence |
| `weights` (additive function $\Omega$) | watershed area, Shreve order, ... |
| `TailUp`: tail points toward the leaves | tail-up |
| `TailDown`: tail points toward the root | tail-down |

Credits: Ver Hoef & Peterson (2010), *A moving average approach for spatial
statistical models of stream networks*, JASA 105(489), 6--18; Ver Hoef,
Peterson & Theobald (2006), *Environ. Ecol. Stat.* 13; Peterson & Ver Hoef
(2010), *Ecology* 91(3), a mixed tail-up / tail-down example. The R package
SSN2 is the reference behaviour (not a dependency).

::: kernellib.RootedTree

::: kernellib.TreeSites

::: kernellib.TailUp

::: kernellib.TailDown

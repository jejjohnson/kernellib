---
status: draft
version: 0.1.0
date: 2026-09-25
---

# kernellib: A Scalable Kernel Library Between gaussx and pyrox-gp

## Summary

kernellib becomes the home for **kernels and kernel methods that are not
Gaussian processes**: kernel functions and their composition, spectral
densities and feature maps, kernel ridge regression, dependence measures
(HSIC, CKA, MMD), kernel embeddings, and kernel derivatives. It sits between
[gaussx](https://github.com/jejjohnson/gaussx) (structured linear algebra,
solvers, operators) and
[pyrox-gp](https://github.com/jejjohnson/pyrox) (GP models with NumPyro
priors and guides), and it inherits scale from gaussx rather than
reimplementing it: every kernel can be turned into a gaussx linear operator,
and every algorithm in kernellib solves through gaussx's solver strategies.

gaussx's own kernel layer moves here too: the kernel operators, the Nyström /
RFF operators, the matrix-level HSIC / MMD statistics, and the Falkon and
EigenPro primitives. After the move gaussx is kernel-agnostic linear
algebra, which is what its vision document already claims, and **everything
with a kernel in it lives in kernellib**.

The existing kernellib code (2018, numpy / scikit-learn / numba) is retired.
Its *scope* survives; its code does not.

The dependency chain after the refactor:

```
lineax · matfree · equinox · einx          geonnax
          │                                   │
          ▼                                   │
        gaussx   ◄────────────────────────────┤   (gaussx never imports kernellib)
          │                                   │
          ▼                                   │
       kernellib ◄────────────────────────────┘   (kernellib never imports numpyro)
          │
          ▼
       pyrox-gp   (Parameterized wrappers, priors, guides, GP models)
          │
          ▼
       pyrox-nn
```

---

## Motivation: what exists today

The survey below is of `gaussx@0.1.0`, `pyrox-gp@0.1.5`, the current
`kernellib@master`, and `pysim`.

**gaussx already contains the scalable half of a kernel library.** It is all
kernel-agnostic: each entry point takes a callable `k(x, x') -> scalar` (or
`k(params, x, x')`) and never a concrete kernel. Every row below except the
grid helpers, the two preconditioners and `stable_squared_distances` moves to
kernellib (see *Boundaries*). Nothing else in gaussx depends on them.

| gaussx symbol | What it is |
|---|---|
| `KernelOperator`, `ImplicitKernelOperator`, `ImplicitCrossKernelOperator` | Matrix-free kernel matvecs with custom JVPs; `O(N)` memory via `lax.scan` |
| `nystrom_operator`, `rff_operator` | Low-rank kernel approximations as `LowRankUpdate` (Woodbury solves for free) |
| `center_kernel`, `centering_operator`, `hsic`, `mmd_squared` | Kernel statistics on *matrices / operators* |
| `falkon_preconditioner`, `falkon_solve`, `falkon_predict` | Falkon preconditioned CG for Nyström KRR |
| `eigenpro_preconditioner`, `eigenpro_step_size`, `eigenpro_correction` | EigenPro spectral preconditioning primitives for kernel SGD |
| `NystromPreconditioner`, `PartialCholeskyPreconditioner` | Preconditioners for CG on kernel systems |
| `stable_rbf_kernel`, `stable_squared_distances`, `batched_kernel_matvec` | Mixed-precision Gram assembly |
| `create_grid`, `grid_data`, `cubic_interpolation_weights` | KISS-GP grids |

**pyrox-gp owns the concrete kernels.** Two files, plus the spectral helpers:

| pyrox-gp module | Contents | Depends on pyrox / numpyro? |
|---|---|---|
| `pyrox_gp._src.kernels` | `rbf_kernel`, `matern_kernel`, `periodic_kernel`, `linear_kernel`, `rational_quadratic_kernel`, `polynomial_kernel`, `cosine_kernel`, `white_kernel`, `constant_kernel`, `kernel_add`, `kernel_mul` on Gram matrices | **No** (einx, jax, jaxtyping only) |
| `pyrox_gp._protocols.Kernel` | `eqx.Module` with abstract `__call__(X1, X2) -> Gram`, default `gram`, `diag` | **No** |
| `pyrox_gp._kernels` | `RBF`, `Matern`, ... as `Parameterized` wrappers with `get_param`, priors, autoguides | **Yes** |
| `pyrox_gp._basis._spectral_density`, `_rff` | Spectral density and RFF prior draws; dispatch by `isinstance(kernel, RBF | Matern)` | Yes (numpyro.distributions, concrete classes) |
| `pyrox_gp._context` | Per-call context so several kernel evaluations share one hyperparameter draw | Yes |

pyrox-nn imports `spectral_density`, `fourier_basis`, `_kernel_context` and
`Kernel` from pyrox-gp.

**The two halves are not connected.** pyrox-gp never constructs a
`KernelOperator` or `ImplicitKernelOperator` in source (one docstring mention).
Its kernels return Gram matrices; gaussx's operators want pointwise scalars.
There is no object today that is both "an RBF kernel with a lengthscale" and
"something `gaussx_linalg.solve` can be handed".

**Three HSIC implementations, no shared kernel.** `kernellib.dependence.hsic`,
`pysim.kernel.hsic` (HSIC / KA / CKA, randomized Nyström and RFF variants,
bandwidth heuristics) and `gaussx.hsic` (matrix-level) all exist. None of
them can be fed a kernel object.

**Old kernellib is not reusable code.** numpy, scikit-learn estimators,
numexpr, numba, a Python 2 era `setup.py`, and 1000 lines of hand-derived
RBF / ARD derivative kernels. Under JAX the derivatives are `jax.jacfwd` of a
pointwise kernel. What is worth keeping is the feature list: KRR, RFF,
Nyström, FastFood, HSIC / RHSIC and their input-gradients, kernel PCA style
embeddings, graph kernels from adjacency matrices, Laplacian and Schrödinger
eigenmaps, LPP.

---

## Goals and non-goals

### Goals

1. One kernel abstraction, usable without NumPyro, that pyrox-gp wraps rather
   than duplicates.
2. Scale inherited from gaussx: any kernel → gaussx operator; any algorithm
   → any gaussx solver strategy (`DenseSolver`, `CGSolver`, `BBMMSolver`,
   `PreconditionedCGSolver`, `AutoSolver`).
3. Kernel methods that are not GPs as first-class citizens: KRR (dense,
   Nyström / Falkon, EigenPro), dependence measures, kernel embeddings and
   PCA, derivatives, feature maps.
4. Spectral side of kernels (densities, RFF / ORF / Laplace-eigenfunction
   feature maps) in one place, shared by pyrox-gp pathwise sampling and
   pyrox-nn spectral layers.
5. Zero behaviour change for pyrox-gp and pyrox-nn users across the migration.
6. gaussx ends up kernel-agnostic: no module, symbol or docs page in gaussx
   has a kernel in it.

### Non-goals

| Not this | Lives in |
|---|---|
| Priors, guides, sample sites, `Parameterized` | pyrox-gp |
| GP models, ELBOs, conditionals, Markov / sparse GPs | pyrox-gp (modelling), gaussx (`_gp` recipes) |
| Structured operators, solvers, preconditioners, logdets | gaussx |
| Basis-function zoo (Laplace eigenfunctions, spherical harmonics, Slepian, wavelets, Gabor) | geonnax |
| Information theory (entropy and MI estimators, kNN estimators) | out of scope (pysim is retired, see below); KDE and KECA are in scope (see decision log) |
| Multi-output kernels (LMC, ICM, OILMM) | pyrox-gp, for now (see open questions) |
| Positivity transforms / constrained optimisation of hyperparameters | caller (optax / pyrox-gp), see open questions |
| numpy / PyTorch backends | never |

---

## Ownership map

The rule in one sentence: **anything with a kernel in it lives in kernellib,
from the operators up; gaussx is kernel-agnostic linear algebra; geonnax is
kernel-agnostic feature-map arithmetic.**

| Responsibility | Owner | Notes |
|---|---|---|
| Pointwise kernel math, Gram assembly, composition | **kernellib** | Moved from `pyrox_gp._src.kernels` |
| Kernel abstraction (`AbstractKernel`, `AbstractPointwiseKernel`, `AbstractStationaryKernel`) | **kernellib** | `pyrox_gp.Kernel` becomes an alias |
| Kernel *operators* (`KernelOperator`, `ImplicitKernelOperator`, `ImplicitCrossKernelOperator`) and the `to_operator` bridge | **kernellib** | Moved from gaussx; lineax operators with custom JVPs, so they plug into every gaussx solver unchanged |
| Low-rank kernel operators (`nystrom_operator`, `rff_operator`, `fastfood_operator`) | **kernellib** | Nyström / RFF moved from gaussx; FastFood new |
| Matrix-level kernel statistics (`hsic`, `cka`, `mmd_squared`, `center_kernel`, `centering_operator`) | **kernellib** | Moved from gaussx into `kernellib.functional`; unbiased HSIC and CKA new |
| Falkon and EigenPro primitives (preconditioners, one CG solve, step size, correction) | **kernellib** | Moved from gaussx, next to the estimators that use them |
| `stable_rbf_kernel`, `batched_kernel_matvec`, `batched_kernel_rmatvec` | **kernellib** | Moved from gaussx |
| Spectral densities, frequency sampling | **kernellib** | Method on stationary kernels; replaces isinstance dispatch in `pyrox_gp._basis` |
| Feature maps (`NystromFeatures`, `RandomFourierFeatures`, `OrthogonalRandomFeatures`, `FastFoodFeatures`, `LaplaceEigenfunctionFeatures`) | **kernellib** | Draw landmarks / frequencies / scalings from the kernel; use `geonnax.randfeat` and `geonnax.basis` for the arithmetic |
| Bandwidth heuristics (median / mean / Silverman / Scott, subsampled, k-th neighbour) | **kernellib** | Ported from pysim |
| `KRR`, `Falkon`, `EigenPro` estimators (fit / predict, landmark selection, training loops) | **kernellib** | |
| HSIC / CKA / kernel alignment / MMD over *kernels and data*, randomized variants, permutation tests, input gradients | **kernellib** | Ported from pysim; every path ends in the matrix-level functions above |
| Kernel PCA, kernel embeddings, graph kernels from adjacency | **kernellib** | Over `gaussx_linalg.eig`, `root_decomposition`, `LowRankUpdate`; randomized KPCA over `gaussx_sketch.randomized_eigh` |
| Graphs: neighbour search, `Graph` / `GridGraph`, builders and edge weights, proximity graphs, Laplacian and incidence operators, `laplacian_eigpairs`, graph spectra and graph kernels (incl. graph Matérn) | **kernellib** (`_graph/`) | Operators are `gaussx_linalg.SparseOperator` / `gaussx_linalg.KroneckerSum`; geonnax keeps graph *bases*, city2graph / libpysal / NetworkX stay docs-only data sources fed through `graph_from_edges` |
| GMRF structure: Besag / BYM2-scaled `structure_matrix`, `graph_null_space` constraints, cotangent `mesh_graph` | **kernellib** (`_graph/_structure.py`) | The graph side only; the GMRF precisions, SPDE builders and constrained samplers are gaussx's (and pyrox-lgm's), which take the graph's operators |
| Landmark selection (`select_landmarks`), preconditioned `KRR` | **kernellib** | Built on gaussx's randomized primitives (below) |
| Kernel derivatives (∂k/∂x, Gram blocks of derivatives, derivative of a KRR predictor) | **kernellib** | Autodiff of `pairwise` |
| Kernel density estimation (weighted Parzen, score / Hessian) and kernel entropy components (KECA / OKECA) | **kernellib** (`_density/`, `_decomposition/_keca.py`) | Johnson et al. 2020 §5 |
| Structured operators (`LowRankUpdate`, `Kronecker`, ...), solvers and strategies, preconditioners (`NystromPreconditioner`, `PartialCholeskyPreconditioner`), `trace_product`, `stable_squared_distances`, grids for interpolated operators, Gaussians, GP recipes, SSMs | **gaussx** | Kernel-agnostic. `stable_squared_distances` stays because gaussx's ensemble localization uses it and gaussx cannot import kernellib |
| Randomized linear algebra: `randomized_eigh`, `rp_cholesky`, sketching operators, `hadamard_transform` | **gaussx** | Kernel-agnostic, so they are gaussx's; kernellib calls them (`hadamard_transform` moved to gaussx in K7 and is re-exported as `kernellib.hadamard_transform`) |
| `Parameterized` kernel wrappers, priors, context scoping | **pyrox-gp** | Delegates the math to kernellib |
| Basis functions on boxes, spheres, graphs; RFF forward helpers | **geonnax** | kernellib depends on it |

---

## The kernel contract

This is the one design decision that everything else hangs on. gaussx wants a
pointwise scalar function; pyrox-gp and every closed-form fast path want a Gram
matrix. Both must be first-class, and multi-output / structured kernels in
pyrox-gp only have a Gram form. So the hierarchy has three levels:

```python
class AbstractKernel(eqx.Module):
    """Anything that produces a Gram matrix. Same surface as today's pyrox_gp.Kernel."""

    @abstractmethod
    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]: ...

    def gram(self, X: Float[Array, "N D"]) -> Float[Array, "N N"]:
        return self(X, X)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return jnp.diag(self(X, X))  # overridden by every concrete kernel


class AbstractPointwiseKernel(AbstractKernel):
    """A kernel defined by k(x, x'). Gains the implicit-operator path."""

    @abstractmethod
    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]: ...

    def __call__(self, X1, X2):
        return jax.vmap(lambda x: jax.vmap(lambda y: self.pairwise(x, y))(X2))(X1)


class AbstractStationaryKernel(AbstractPointwiseKernel):
    """k(x, x') = variance * shape(r), r = ||(x - x') / lengthscale||."""

    lengthscale: Float[Array, ""] | Float[Array, " D"]
    variance: Float[Array, ""]

    @abstractmethod
    def shape(self, r2: Float[Array, ""]) -> Float[Array, ""]: ...
    @abstractmethod
    def spectral_density(self, omega: Float[Array, " D"]) -> Float[Array, ""]: ...
    def sample_frequencies(self, key, n: int) -> Float[Array, "n D"]: ...  # for RFF

    def pairwise(self, x, y): ...  # variance * shape(scaled r²)
    def __call__(self, X1, X2): ...  # closed-form Gram via stable squared distances
    def diag(self, X):
        return self.variance * jnp.ones(X.shape[0])
```

Rules:

- **Hyperparameters are plain array fields.** No transforms, no priors, no
  contexts. A kernel is a frozen PyTree of positive numbers; constraining
  them is the optimiser's or pyrox-gp's job.
- **Stationary kernels override `__call__`** with the closed-form Gram path.
  A double `vmap` of RBF is both slower and less stable than
  `gaussx_linalg.stable_squared_distances`; the pointwise form exists for autodiff
  and implicit operators, not as the default Gram path.
- **`pairwise` is the differentiation point.** Kernel derivatives, HSIC
  input-gradients and the custom-JVP implicit operators all go through it.
- **`AbstractKernel` keeps only `__call__` abstract**, so `pyrox_gp.Kernel`
  can be replaced by an alias without touching `LMCKernel`, `ICMKernel`,
  `OILMMKernel`, warped kernels or any user subclass.

### Composition

Composition happens at the kernel level, not on evaluated matrices as
`kernel_add` / `kernel_mul` do today:

```python
class Sum(AbstractPointwiseKernel):
    kernels: tuple[AbstractKernel, ...]


class Product(AbstractPointwiseKernel):
    kernels: tuple[AbstractKernel, ...]


class Scaled(AbstractPointwiseKernel):
    kernel: AbstractKernel
    scale: Float[Array, ""]


class ActiveDims(AbstractPointwiseKernel):
    kernel: AbstractKernel
    dims: tuple[int, ...]  # static


class Warped(AbstractPointwiseKernel):
    kernel: AbstractKernel
    warp: Callable  # input transform
```

`Sum` / `Product` of pointwise kernels are pointwise (so they still get the
implicit path); of Gram-only kernels they fall back to Gram arithmetic.
`__add__`, `__mul__`, `__rmul__` are sugar over these. The existing
`kernel_add` / `kernel_mul` matrix helpers stay in `kernellib.functional` for
callers that already hold matrices.

### The bridge to gaussx

```python
def to_operator(
    kernel: AbstractKernel,
    X: Float[Array, "N D"],
    *,
    noise: float | Float[Array, ""] | None = None,
    implicit: bool = False,
) -> lx.AbstractLinearOperator:
    """K(X, X) (+ noise I) as a gaussx operator, PSD/symmetric tagged."""


def to_cross_operator(
    kernel: AbstractKernel,
    X1: Float[Array, "N D"],
    X2: Float[Array, "M D"],
    *,
    implicit: bool = False,
    batch_size: int = 1024,
) -> lx.AbstractLinearOperator:
    """K(X1, X2) as a gaussx operator."""
```

Mapping:

| `implicit` | Kernel type | Returns |
|---|---|---|
| `False` | any | `lx.MatrixLinearOperator(kernel(X, X) [+ noise I], tags={symmetric, psd})` |
| `True`  | pointwise | `kernellib.ImplicitKernelOperator(kernel_fn, X, noise_var, params=params)` |
| `True`  | Gram-only | `TypeError` naming the kernel; no silent densification |
| cross, `True` | pointwise | `kernellib.ImplicitCrossKernelOperator(kernel_fn, X1, X2, batch_size, params=params)` |

`kernel_fn` and `params` come from `eqx.partition(kernel, eqx.is_array)`:
the array leaves are `params` (so the operator's custom JVP differentiates
through hyperparameters), the static remainder is closed over in
`kernel_fn = lambda p, x, y: eqx.combine(p, static).pairwise(x, y)`.

This is the whole "inherit scale" mechanism. The operators are lineax
`AbstractLinearOperator`s carrying `symmetric` / `positive_semidefinite` tags,
and gaussx's strategies dispatch on those tags rather than on operator type,
so after the bridge everything else is gaussx:

```python
K = kl.to_operator(kernel, X, noise=1e-2, implicit=True)
alpha = gaussx_linalg.solve(
    K, y, solver=gaussx_linalg.PreconditionedCGSolver(preconditioner_rank=100)
)
```

---

## Package layout

```
src/kernellib/
├── __init__.py            # public API, flat, re-exports only
├── _einx.py               # einx wrappers (copied pattern from gaussx; D9 rule: no raw reshape/einsum)
├── _testing.py            # PSD checks, pointwise-vs-gram, finite-difference derivative asserts
├── functional/            # arrays in, arrays out — no kernel objects, no keys
│   ├── _stationary.py     #   rbf, matern, rational_quadratic, periodic, cosine, white, constant
│   ├── _mixed_precision.py #  stable_rbf_kernel (moved)
│   ├── _nonstationary.py  #   linear, polynomial
│   ├── _distances.py      #   lengthscale-scaled distances (ported expansion; see decisions log)
│   ├── _compose.py        #   kernel_add, kernel_mul on matrices (kept for matrix callers)
│   ├── _statistics.py     #   center_kernel, centering_operator, hsic (biased / unbiased), cka, mmd_squared (moved from gaussx, extended)
│   ├── _graph.py          #   graph_heat_spectrum, graph_matern_spectrum (K4)
│   └── _special.py        #   private special functions (log Bessel K for the RationalQuadratic density)
├── _kernels/
│   ├── _base.py           # AbstractKernel, AbstractPointwiseKernel, AbstractStationaryKernel
│   ├── _stationary.py     # RBF, Matern(nu static ∈ {0.5,1.5,2.5}), RationalQuadratic, Periodic, Cosine, White, Constant
│   ├── _nonstationary.py  # Linear, Polynomial(degree static)
│   ├── _compose.py        # Sum, Product, Scaled, ActiveDims, Warped, Stretch, Shift, Periodised + operator sugar
│   ├── _feature.py        # FeatureKernel, Modulated
│   ├── _residual.py       # nystrom_kernel, Residual
│   └── _derivative.py     # Derivative, DerivativeIndexed, derivative_inputs
├── _derivatives/          # layer 0: derivative operators of callables
│   └── _operators.py      #   gradient, jacobian, hessian, laplacian, divergence, curl (KD1)
├── _operators/
│   ├── _kernel.py         # KernelOperator (moved from gaussx)
│   ├── _implicit.py       # ImplicitKernelOperator (moved)
│   ├── _implicit_cross.py # ImplicitCrossKernelOperator (moved)
│   ├── _batched.py        # batched_kernel_matvec / rmatvec (moved)
│   ├── _low_rank.py       # nystrom_operator, rff_operator (moved)
│   ├── _fastfood.py       # hadamard_transform, FastFoodParams, fastfood_params / _features / _operator / _frequencies (gaussx#62)
│   ├── _utils.py          # vmap_over_batch_dims, _to_frozenset (copied from gaussx private helpers)
│   └── _bridge.py         # to_operator, to_cross_operator
├── _spectral/
│   ├── _base.py           # AbstractFeatureMap: fit(kernel, X) -> fitted map; __call__(X) -> Φ; operator(X) -> LowRankUpdate
│   ├── _rff.py            # draw_rff_cosine_basis, evaluate_rff_cosine_paths (moved from pyrox-gp)
│   ├── _feature_maps.py   # RandomFourierFeatures, OrthogonalRandomFeatures (over geonnax.randfeat), FastFoodFeatures, NystromFeatures
│   ├── _landmarks.py      # select_landmarks: uniform, ridge leverage, RPCholesky (gaussx_sketch.rp_cholesky), greedy (K8)
│   └── _laplace.py        # HSGP-style Laplace-eigenfunction approximation over geonnax.basis.fourier_basis / fourier_eigenvalues
├── _heuristics.py         # estimate_lengthscale(X, method=median|mean|silverman|scott|gaussian, subsample, kth), sigma<->gamma, grids (pysim port)
├── _regression/
│   ├── _base.py           # AbstractEstimator: config in the constructor, fit(X, y[, key]) -> fitted module, predict(X)
│   ├── _krr.py            # KRR: any gaussx solver strategy, dense or implicit operator; preconditioner="nystrom"|"rpcholesky" (K9); quadratic penalties (K13)
│   ├── _penalties.py      # hsic_penalty, laplacian_penalty: the penalty operators M for fair KRR and LapRLS (K13)
│   ├── _falkon.py         # falkon_preconditioner, falkon_solve, falkon_predict, FalkonPreconditioner, FalkonInfo (moved)
│   ├── _eigenpro.py       # eigenpro_preconditioner, eigenpro_step_size, eigenpro_correction, EigenProPreconditioner (moved)
│   └── _estimators.py     # Falkon and EigenPro estimators over the moved primitives (EigenPro is the lax.scan loop)
├── _dependence/
│   ├── _hsic.py           # hsic / cka / kernel_alignment on kernels + data; approx= for Nyström / RFF / FastFood
│   ├── _features.py       # fitting the approx= feature-map template per kernel
│   ├── _mmd.py            # mmd_squared over one kernel + two samples; linear-time estimator
│   ├── _distance.py       # distance covariance / correlation, energy distance (the Distance kernel under HSIC / CKA / MMD)
│   ├── _taylor.py         # taylor_statistics, TaylorStatistics (kernel Taylor diagrams)
│   ├── _streaming.py      # CKAAccumulator: mini-batch CKA over a dataset (K12)
│   └── _permutation.py    # permutation_test(statistic, ...) for any of the above
├── _graph/                # layer 1: graphs, Laplacians, eigenpairs, graph kernels, GMRF structure (K1–K6, K15)
│   ├── _types.py          # GraphTopology, AbstractGraph, Graph (static edge list, traced weights), GridGraph (no stored edges)
│   ├── _neighbors.py      # KNNGraph, nearest_neighbors (exact JAX; pynndescent / sklearn lazily), radius_neighbors
│   ├── _construct.py      # graph_from_neighbors, knn_graph, radius_graph, grid_graph, graph_from_adjacency, graph_from_edges,
│   │                      # edge_weights, mesh_graph; dense adjacency_matrix
│   ├── _weights.py        # edge weightings: heat, local (self-tuning) heat, connectivity, cosine, any kernel
│   ├── _proximity.py      # delaunay_graph, gabriel_graph, relative_neighborhood_graph (scipy.spatial.Delaunay, lazily) (K15)
│   ├── _laplacian.py      # dense graph_laplacian (the sparse Laplacian is a method on the graph types)
│   ├── _eigpairs.py       # laplacian_eigpairs (Kronecker / dense / lanczos / arpack), n_components_graph (K3)
│   ├── _kernels.py        # diffusion, regularized Laplacian, random walk, cosine, commute time, graph Matérn (K4)
│   └── _structure.py      # structure_matrix (Besag / BYM2-scaled), graph_null_space (K6)
├── _decomposition/
│   ├── _kpca.py           # KernelPCA: dense eigh, eigen_solver="randomized" (gaussx_sketch.randomized_eigh, K10), approx= feature maps;
│   │                      # supervised / fair target_weight, pre-images (K14)
│   ├── _eigenmaps.py      # LaplacianEigenmaps, SchrodingerEigenmaps, the potentials, combine_potentials, spatial_spectral_graph (K5)
│   ├── _projections.py    # LocalityPreservingProjections, SchrodingerEigenmapProjections (K5)
│   └── _kernel_projections.py  # KernelLocalityPreservingProjections, KernelSchrodingerProjections (K5)
├── _density/              # layer 2: kernel density estimation
│   └── _kde.py            #   KernelDensity: weighted Parzen, log-space / streaming, score + Hessian, Scott / Silverman / LOO (KD6)
└── sklearn/               # opt-in scikit-learn adapters (extra kernellib[sklearn]); never imported by the core
```

`functional/` is the array-level namespace: pure kernel functions and the
matrix-level statistics that used to be `gaussx.hsic` and friends. The same
names at the top level (`kernellib.hsic`) are the kernel-and-data versions.

Manifold learning from the old `decomposition/` (Laplacian eigenmaps,
Schrödinger eigenmaps, LPP, neighbour graphs) came back into scope on
2026-09-26 (see the decisions log), and the graph code then moved out of
`_decomposition/` into its own layer-1 package `_graph/`: kernel-weighted
edges use `_kernels/` (layer 0), and the decompositions (layer 2) use the
graphs. The layout and phases (K1–K15) are in the
[kernellib roadmap](../../docs/roadmap/roadmap-kernellib.md), §3.

Dependencies:

```toml
dependencies = [
  "jax>=0.10", "jaxlib>=0.10", "equinox>=0.13.8", "jaxtyping>=0.3",
  "einx>=0.4.3", "lineax>=0.1.1",
  "gaussx>=0.1.0",          # >=0.2.0 once the kernel layer is removed there
  "geonnax @ git+https://github.com/jejjohnson/geonnax.git@v0.0.5",   # until it ships to PyPI
]
```

No numpyro. No scikit-learn in the core, and no numpy beyond what JAX
brings. The opt-in `kernellib.sklearn` adapters (extra `kernellib[sklearn]`)
are the only place scikit-learn is imported; see the decisions log.

---

## Boundaries in detail

### gaussx: the kernel layer moves out

The rule: **anything with a kernel in it lives in kernellib, from the
operators up. gaussx is kernel-agnostic linear algebra.** An earlier draft
split by "matrices in, matrices out → gaussx", which left a `_kernels/`
package and a kernels docs page in gaussx next to a library called kernellib.
That was a boundary drawn for tidiness of *signatures*, not of *concepts*,
and it is gone.

The move is clean. Nothing inside gaussx depends on its kernel pieces: no
module outside `_kernels/` and the three kernel-operator files imports them,
and the solver strategies dispatch on lineax tags rather than on operator
type, so a kernel operator defined in kernellib plugs into `gaussx_linalg.solve`
exactly as one defined in gaussx does. pyrox-gp uses none of these symbols
in source. The one internal consumer is `stable_squared_distances`, used by
`euclidean_distance` in the ensemble-localization code.

| Moves to kernellib (~2000 lines + tests) | Stays in gaussx |
|---|---|
| `KernelOperator`, `ImplicitKernelOperator`, `ImplicitCrossKernelOperator` (+ `implicit_cross_kernel`) | `LowRankUpdate`, `Kronecker`, `BlockDiag`, `Toeplitz`, `Circulant`, ... every kernel-agnostic operator |
| `nystrom_operator`, `rff_operator` | `NystromPreconditioner`, `PartialCholeskyPreconditioner` (probe *any* operator) |
| `center_kernel`, `centering_operator`, `hsic`, `mmd_squared` | `trace_product`, `solve`, `logdet`, `eig`, `root_decomposition`, all primitives and strategies |
| `falkon_preconditioner`, `falkon_solve`, `falkon_predict`, `FalkonPreconditioner` | `create_grid`, `grid_data`, `cubic_interpolation_weights` (belong to `InterpolatedOperator` / KISS-GP) |
| `eigenpro_preconditioner`, `eigenpro_step_size`, `eigenpro_correction`, `EigenProPreconditioner` | `stable_squared_distances` |
| `stable_rbf_kernel`, `batched_kernel_matvec`, `batched_kernel_rmatvec` | `_gp/` recipes, `_ssm/`, `_quadrature/`, `_inference/`, distributions |
| `tests/kernels/*`, `tests/operators/test_kernel*.py`, `tests/operators/test_implicit*.py`, `tests/linalg/test_batched_matvec.py`, the `stable_rbf_kernel` tests | everything else |
| `docs/api/kernels.md` and the kernel rows of `docs/api/operators.md` | |

**Why `stable_squared_distances` stays (option 1).** It is a distance
primitive, not a kernel: the `‖x‖² + ‖z‖² − 2x·z` expansion with float64
accumulation and a clamp at zero, in `_linalg/_mixed_precision.py` next to
the other mixed-precision helpers. Kernels are one consumer; Gaspari–Cohn
localization in gaussx's ensemble Kalman code is another, and gaussx cannot
import kernellib. The alternatives were a private copy of 48 lines of subtle
numerics inside gaussx (two implementations that drift) or moving the
localization code, which is ensemble-filtering territory that gaussx's vision
already assigns to filterax. kernellib's `functional/_distances.py` keeps its
own lengthscale-aware expansion ported from pyrox-gp (see decisions log); a
future opt-in mixed-precision Gram path would call the gaussx function.

**Private helpers.** The three operator files use `vmap_over_batch_dims` and
`_to_frozenset` from gaussx's private `_operators/` internals. kernellib copies
both (a few lines each) into `_operators/_utils.py` rather than importing
private names.

**gaussx changes:**

1. Remove the kernel layer in **gaussx 0.2.0**: the files, their tests, the
   `__init__` exports, `docs/api/kernels.md`, and the `_kernels/` row in
   `docs/architecture.md`. No deprecation shims: gaussx cannot re-export from
   kernellib without creating the cycle, and there are no external users to
   protect. The CHANGELOG entry names the new home of every symbol.
2. Add a `LowRankUpdate × LowRankUpdate` fast path to `trace_product`
   (`tr(UUᵀVVᵀ) = ‖UᵀV‖²_F`). This is generic linear algebra and stays a
   gaussx contribution; it is what makes randomized HSIC `O(n m²)`.
3. Documentation: the ecosystem diagrams in `docs/vision.md` and
   `docs/architecture.md` gain a kernellib node between gaussx and pyrox-gp,
   and the "not this, go here" table gains a row for kernels and kernel
   methods.

gaussx must never import kernellib. gaussx tests that need a kernel (e.g.
for `NystromPreconditioner`) use inline lambdas as they do now.

### pyrox-gp: wrappers stay, math moves

| Today | After |
|---|---|
| `pyrox_gp._src.kernels.rbf_kernel` etc. | Module body becomes `from kernellib.functional import *` re-exports for one deprecation cycle, then the module is removed |
| `pyrox_gp._protocols.Kernel` | `Kernel = kernellib.AbstractKernel` (alias). Same abstract method, same `gram` / `diag` defaults, so every existing subclass is unaffected |
| `pyrox_gp._kernels.RBF.__call__` calls `_k.rbf_kernel(X1, X2, self.get_param(...), ...)` | Unchanged in phase 2. In phase 4 gains `frozen() -> kernellib.RBF`, which resolves the params once inside the current context and returns a plain kernellib kernel |
| `pyrox_gp._basis._spectral_density.spectral_density(kernel, omega)` with `isinstance(kernel, RBF | Matern)` | `kernel.frozen().spectral_density(omega)` for pyrox kernels; kernellib kernels pass through. Same public signature, so pyrox-nn is unaffected |
| `pyrox_gp._basis._rff.draw_rff_cosine_basis` | Thin wrapper over `kernellib.spectral.draw_rff_cosine_basis(kernel.frozen(), ...)`; numpyro sampling of the frequencies stays here if it is a sample site, otherwise it moves entirely |
| `pyrox_gp._context._kernel_context` | Unchanged. `frozen()` is called inside it |

`pyrox_gp.SDEKernel` continues to be re-exported from `gaussx._ssm`; it is a
state-space object, not a covariance function, and is out of kernellib's
scope.

pyrox-gp adds `kernellib>=0.1` to its dependencies. pyrox-nn is untouched:
its imports of `spectral_density`, `fourier_basis`, `_kernel_context` and
`Kernel` from pyrox-gp all keep resolving.

### geonnax: bases and feature-map primitives

kernellib depends on geonnax for the things geonnax already does well and
kernellib should not duplicate:

| geonnax symbol | kernellib use |
|---|---|
| `randfeat.rff_forward`, `rff_cosine_forward`, `orthogonal_blocks`, `OrthogonalRandomFeatures` | RFF / ORF feature maps; kernellib supplies the frequencies from `sample_frequencies` |
| `basis.fourier_basis`, `fourier_eigenvalues` | Laplace-eigenfunction (HSGP) approximation of any stationary kernel on a box: `Φ diag(S(√λ)) Φᵀ` as a `LowRankUpdate` |
| `basis.graph_laplacian_eigpairs` | Graph kernels and future eigenmaps |
| `basis.real_spherical_harmonics`, `harmonic_degrees` | Kernels on the sphere via spherical-harmonic expansions (later) |
| `basis.rbf_basis`, `wendland_c2`, `wendland_c4` | Compactly supported kernels (later) |

geonnax depends only on jax, equinox, jaxtyping, einops, einx, so there is
no cycle. It is pinned by git tag exactly as pyrox-gp pins it until it is
on PyPI.

### pysim: retired into kernellib

pysim is no longer used; kernellib is its successor. Its kernel and linear
halves are reimplemented here in JAX (with its bugs fixed, not reproduced),
and its documentation's derivations live on in the similarity-measures
notebook:

| pysim | kernellib |
|---|---|
| `HSIC(center, bias, kernel, gamma)` with `score(normalize)`: HSIC (centred, unnormalised), KA (uncentred, normalised), CKA (centred, normalised) | `hsic(kx, ky, X, Y, *, center=True, estimator="biased" \| "unbiased")`, `cka(...)`, `kernel_alignment(...)` |
| `RandomizedHSIC` (Nyström) and `RFFHSIC` | `hsic(..., approx=NystromFeatures(...) \| RandomFourierFeatures(...) \| FastFoodFeatures(...))`: the feature map yields `LowRankUpdate` operators for `X` and `Y`, and `kernellib.functional.hsic` evaluates `‖Φ̃xᵀ Φ̃y‖²_F / n²` in `O(n m²)` through gaussx's low-rank `trace_product` fast path |
| `estimate_sigma` / `estimate_gamma` (mean, median, Silverman, Scott; subsample; k-th percentile neighbour), `sigma_to_gamma`, `get_sigma_grid` | `estimate_lengthscale(X, *, method, subsample, percent, key)`, `lengthscale_to_gamma`, `lengthscale_grid` |
| `RandomFourierFeatures` (sklearn transformer) | `RandomFourierFeatures(n_features, key).fit(kernel)` eqx.Module with `__call__(X) -> Φ` and `operator(X)` |
| `LinearRV` (RV coefficient) | `cka(Linear(), Linear(), X, Y)`, documented rather than aliased |
| Distance correlation (`docs/linear/dist.md`, never implemented) | `Distance(exponent)` kernel; `distance_covariance_squared` = 4 `hsic`, `distance_correlation_squared` = `cka`, `energy_distance` = 2 `mmd_squared` (Sejdinovic et al., 2013) |
| `viz.TaylorDiagram` (matplotlib) and the kernel Taylor diagram of `docs/viz/taylor.md` | `taylor_statistics(kx, ky, X, Y)` returns the coordinates; plotting stays out of kernellib and lives in the notebook |
| `docs/` derivations (RV, HSIC, MMD, linear-algebra tricks, Taylor diagrams) | `docs/notebooks/similarity_measures.ipynb` |
| `information/*` KDE | `KernelDensity` (`_density/`, weighted, with score / Hessian and bandwidth selection) |
| `information/*` (entropy, MI, kNN) | out of scope |

Old kernellib's `hsic_rbf_derivative` / `rhsic_rff_derivative` become
`jax.grad(hsic, argnums=...)` with respect to `X`; a convenience
`hsic_input_gradient` is exposed for discoverability.

---

## Public API sketch

Two conventions throughout. Dependence measures are plain functions
returning scalars. Estimators and feature maps are immutable equinox
modules: the constructor holds configuration, `fit` returns a *new* fitted
module, `predict` / `__call__` act on the fitted one, and everything is
`jit` / `grad` / `vmap` compatible because fitted state is plain fields.

Two namespaces. `kernellib.functional` is arrays in, arrays out: pure kernel
functions and the matrix-level statistics. The top level is kernels and data
in.

### Kernels and the bridge

```python
import gaussx_linalg
import gaussx_sketch
import jax
import jax.numpy as jnp
import kernellib as kl

k = kl.RBF(lengthscale=jnp.array([1.0, 0.5]), variance=1.0) + kl.White(1e-3)
K = k(X1, X2)  # Gram, closed-form path
kd = k.diag(X)
s = k.spectral_density(omega)  # stationary kernels only
ell = kl.estimate_lengthscale(X, method="median", subsample=2000, key=key)

# operator level (moved from gaussx): callable + points in, lineax operator out
K_op = kl.ImplicitKernelOperator(kernel_fn, X, noise_var=0.1, params=params)
K_nm = kl.ImplicitCrossKernelOperator(kernel_fn, X, Z, batch_size=1024)

# the bridge builds those from a kernel object
K_op = kl.to_operator(k, X, noise=0.1, implicit=True)
alpha = gaussx_linalg.solve(
    K_op, y, solver=gaussx_linalg.PreconditionedCGSolver(preconditioner_rank=100)
)
```

### Dependence

The dense path and the randomized path end in the same matrix-level
function; only what it is handed differs.

```python
# matrix level: matrices or operators in, scalar out
h = kl.functional.hsic(K, L)  # biased (moved from gaussx)
h = kl.functional.hsic(K, L, estimator="unbiased")
c = kl.functional.cka(K, L)
m = kl.functional.mmd_squared(K_xx, K_yy, K_xy)
Kc = kl.functional.center_kernel(K)  # LowRankUpdate in, LowRankUpdate out

# kernel level: kernels and data in
kx = kl.RBF(lengthscale=kl.estimate_lengthscale(X))
ky = kl.RBF(lengthscale=kl.estimate_lengthscale(Y))
h = kl.hsic(kx, ky, X, Y)  # -> functional.hsic(kx.gram(X), ky.gram(Y))
h = kl.hsic(kx, ky, X, Y, estimator="unbiased")
c = kl.cka(kx, ky, X, Y)
a = kl.kernel_alignment(kx, ky, X, Y)  # uncentred, normalised
m = kl.mmd(kx, X, Y)  # one kernel, two samples
p = kl.permutation_test(kl.hsic, kx, ky, X, Y, n_perms=500, key=key)
g = kl.hsic_input_gradient(kx, ky, X, Y)  # jax.grad through pairwise

# randomized: the feature map owns the randomness
h = kl.hsic(kx, ky, X, Y, approx=kl.NystromFeatures(n_components=300, key=key))
h = kl.hsic(kx, ky, X, Y, approx=kl.RandomFourierFeatures(n_features=1024, key=key))
h = kl.hsic(kx, ky, X, Y, approx=kl.FastFoodFeatures(n_features=1024, key=key))
# internally: functional.hsic(approx.fit(kx, X).operator(X), approx.fit(ky, Y).operator(Y))
# both operands are LowRankUpdate; gaussx_linalg.trace_product uses ||U^T V||_F^2
```

### Approximation

A feature map is built from a kernel and a key. It can give you the
feature matrix, or a gaussx `LowRankUpdate` that already solves and takes
logdets through Woodbury.

```python
# operator level: arrays in, LowRankUpdate out
K_low = kl.nystrom_operator(K_XZ, K_ZZ_op)  # moved from gaussx
K_low = kl.rff_operator(X, omega, b)  # moved from gaussx
K_low = kl.fastfood_operator(
    X, kl.fastfood_params(d, D, lengthscale, key)
)  # LowRankUpdate

# kernel level
k = kl.Matern(nu=1.5, lengthscale=0.7)

nys = kl.NystromFeatures(n_components=500, key=key, selection="uniform").fit(k, X)
phi = nys(X_test)  # (N, 500) features  K_xz L_zz^{-T}
K_low = nys.operator(X)  # kl.nystrom_operator under the hood
nys.landmarks  # the Z that was chosen

rff = kl.RandomFourierFeatures(n_features=2048, key=key).fit(
    k
)  # omega ~ k.sample_frequencies
orf = kl.OrthogonalRandomFeatures(n_features=2048, key=key).fit(
    k
)  # geonnax.randfeat.orthogonal_blocks
ff = kl.FastFoodFeatures(n_features=2048, key=key).fit(
    k
)  # B, Pi, G drawn; S from k's radial density
lap = kl.LaplaceEigenfunctionFeatures(bounds=(-L, L), n_per_dim=32).fit(
    k
)  # geonnax.basis.fourier_basis
phi = rff(X)
K_low = ff.operator(X)

# any of them plugs into gaussx directly
alpha = gaussx_linalg.solve(K_low + 1e-2 * gx.identity(N), y)  # Woodbury, O(N m^2)
```

### Regression

The primitives and the estimators live side by side; the estimator adds
landmark selection, operator construction from the kernel, the training loop
and `predict`.

```python
# primitive level (moved from gaussx)
P = kl.falkon_preconditioner(K_mm, regularization=lam)
alpha = kl.falkon_solve(K_nm_op, y, P, regularization=lam, max_iter=20)
y_hat = kl.falkon_predict(kernel_fn, Z, alpha, X_test)

# estimator level
model = kl.KRR(k, regularization=1e-2, solver=gaussx_linalg.AutoSolver()).fit(X, y)
model = kl.Falkon(k, n_inducing=2000, regularization=1e-3, max_iter=20).fit(
    X, y, key=key
)
model = kl.EigenPro(
    k, epochs=10, batch_size=512, subsample_size=4000, n_components=100
).fit(X, y, key=key)

y_hat = model.predict(X_test)
dy = kl.gradient(model.predict, X_test)  # ∂f̂/∂x, (N, D)
model.alpha, model.landmarks  # fitted state is plain fields

# the fitted model is a PyTree, so hyperparameter gradients just work
loss = jax.grad(lambda ell: kl.KRR(kl.RBF(ell), 1e-2).fit(X, y).loss(X_val, y_val))(1.0)
```

### Derivatives and decomposition

```python
dk = jax.grad(k.pairwise)(x, y)  # ∂k(x, y)/∂x: one-off kernel derivatives stay jax.grad
kd = kl.DerivativeIndexed(k)  # value / partial covariances as a kernel
H = kl.hessian(model.predict, X)  # (N, D, D); also jacobian, laplacian
div, vort = kl.divergence(F, X), kl.curl(F, X)  # F: (N, D) -> (N, D)
emb = kl.kernel_pca(k, X, n_components=10, solver=gaussx_linalg.DenseSolver())
Kg = kl.diffusion_kernel(adjacency, beta=0.5)
```

### pyrox-gp on top

Unchanged shape: it freezes its parameterized kernel once inside the
context and hands a plain kernellib kernel down.

```python
k_frozen = gp_kernel.frozen()  # inside _kernel_context
rff = kl.RandomFourierFeatures(1024, key).fit(k_frozen)  # pathwise prior draws
```

---

## Migration plan

Each phase is one or more PRs, independently shippable, with no user-facing
breakage. Repo names in bold. The gaussx removal comes *after* kernellib's
first release so there is never a window in which the kernel operators exist
nowhere.

### Phase 0: scaffold (**kernellib**)

1. Tag the current `master` as `v0.1.0-legacy` and keep it on a `legacy`
   branch. The old code is not carried forward.
2. Rename the default branch to `main` to match gaussx and pyrox
   (decision for the owner; the rest of the plan assumes `main`).
3. Fresh tree scaffolded from `pypackage_template`: `src/` layout with
   hatchling, `uv` groups (`dev`, `lint`, `typecheck`, `docs`), ruff, `ty`,
   pytest with doctests and the coverage gate plus `slow` / `integration`
   markers, pre-commit, release-please with manifest, the template's CI
   workflows, the two-tool docs pipeline, `CLAUDE.md` / `AGENTS.md` /
   `CODE_REVIEW.md`, `Makefile`.
4. Version `0.0.1`. The `kernellib` name is free on PyPI (checked
   2026-09-25).
5. Import-guard test: `import kernellib` must not put `numpyro` or `sklearn`
   in `sys.modules`.

### Phase 1: kernels, operators and the bridge (**kernellib**)

- `functional/`: copy `pyrox_gp._src.kernels` and its tests verbatim
  (distances stay on the ported expansion, see decisions log); add
  `stable_rbf_kernel` (moved) and `_statistics.py` (`center_kernel`,
  `centering_operator`, `hsic`, `mmd_squared` moved from gaussx, plus the
  unbiased estimator and `cka`).
- `_operators/`: copy `KernelOperator`, `ImplicitKernelOperator`,
  `ImplicitCrossKernelOperator`, `batched_kernel_matvec`, `nystrom_operator`,
  `rff_operator` from gaussx with their tests; copy the two private helpers.
- `_kernels/`: the three abstract classes, the concrete kernels, composition.
- `_operators/_bridge.py`: `to_operator`, `to_cross_operator`.
- Tests: see the testing section. Includes one integration test that solves
  a kernel system through `gaussx_linalg.CGSolver` via the implicit bridge and
  matches the dense solve.
- Release `kernellib 0.1.0`.

### Phase 2: pyrox-gp consumes kernellib (**pyrox**)

- Add `kernellib>=0.1.0` to `packages/pyrox-gp/pyproject.toml`.
- `pyrox_gp._src.kernels` becomes re-exports with a `DeprecationWarning` on
  import; its tests move to kernellib (done in phase 1) and are deleted here.
- `pyrox_gp._protocols.Kernel = kernellib.AbstractKernel`.
- Replace the two docstring references to `gaussx.ImplicitKernelOperator`
  and `gaussx.stable_rbf_kernel` with their kernellib names.
- Full pyrox test suite green with no other change. This is the proof the
  alias is safe.

### Phase 3: remove the kernel layer from gaussx (**gaussx**)

- Delete `_kernels/` except `_grid.py`, the three kernel-operator files,
  `batched_kernel_matvec`, `stable_rbf_kernel`, their tests, their
  `__init__` exports, and `docs/api/kernels.md`. Keep
  `stable_squared_distances`, the grid helpers and the preconditioners.
- Add the `LowRankUpdate × LowRankUpdate` fast path to `trace_product` with
  a test against the dense value.
- Update `docs/vision.md` and `docs/architecture.md` (kernellib node, "go
  here instead" row, `_kernels/` row removed).
- Release **gaussx 0.2.0**; CHANGELOG names the new home of every removed
  symbol. kernellib raises its pin to `gaussx>=0.2.0` in phase 4.

### Phase 4: spectral side (**kernellib**, then **pyrox**)

- kernellib: `spectral_density` and `sample_frequencies` on every stationary
  kernel; `_spectral/_rff.py` with the moved draw / evaluate helpers;
  `AbstractFeatureMap` with `fit` / `__call__` / `operator`;
  `RandomFourierFeatures`, `OrthogonalRandomFeatures` wrappers over geonnax;
  `NystromFeatures`; `LaplaceEigenfunctionFeatures`; `FastFoodFeatures` over
  the operator-level FastFood functions (already landed, see decisions log).
- pyrox: `frozen()` on `_ParameterizedKernel`; `_basis._spectral_density`
  and `_basis._rff` delegate. pyrox-nn tests green with no change.
- Release `kernellib 0.2.0`, `pyrox-gp` patch.

### Phase 5: algorithms (**kernellib**)

In order of value, each its own PR:

1. `_heuristics.py` (pysim port) — small, needed by everything below.
2. `_regression/_krr.py` and the `AbstractEstimator` base.
3. `_dependence/_hsic.py`, `_mmd.py`, `_permutation.py` (pysim port, plus
   gradients); the randomized path over the phase 4 feature maps.
4. `_regression/_falkon.py`, `_eigenpro.py`: the moved primitives plus the
   `Falkon` and `EigenPro` estimators.
5. `_decomposition/_kpca.py`, `_graph.py`.

Release `kernellib 0.3.0`.

### Phase 6: documentation (**pyrox**)

- pyrox `design_docs/pyrox/boundaries.md`: ownership rows for kernels move
  from `pyrox.gp` to kernellib.
- No code changes.

---

## Testing strategy

Following the gaussx rules: unmarked tests under a second, `slow` for
sweeps, pinned keys when randomness is incidental, sampling bounds stated
in a comment when it is not.

Per concrete kernel (parametrised over the kernel zoo):

- Symmetry: `k(X1, X2) == k(X2, X1).T`.
- PSD: smallest eigenvalue of `k.gram(X)` ≥ `-tol`.
- `diag(X)` equals `jnp.diag(gram(X))`.
- Pointwise-vs-Gram: `vmap²(pairwise)` equals the overridden `__call__`.
- Stationary: shift invariance; `spectral_density` integrates to
  `variance` (Bochner) on a grid; an RFF Gram with many features converges
  to the exact Gram (`slow`).
- `jax.grad` through hyperparameters is finite; `jit` and `vmap` over a
  batch of inputs both work.

Bridge:

- `to_operator(implicit=True)` matvec equals dense Gram matvec.
- CG solve through the implicit operator matches dense solve.
- Gradient of `solve(to_operator(k, X), y)` w.r.t. `k.lengthscale` matches
  the dense gradient (exercises the custom JVP with kernellib params).

Algorithms:

- KRR matches the closed-form solution for small `n`, for every gaussx
  solver strategy.
- Falkon and EigenPro converge to KRR on small problems (`slow`).
- `hsic` on dense kernels equals `functional.hsic` on the same matrices;
  randomized HSIC converges to dense as `m → n`; CKA of a matrix with itself
  is one; unbiased HSIC of independent draws has mean zero within its
  sampling bound.
- `gradient`, `hessian` and `laplacian` of a KRR predictor match the
  closed-form RBF ARD derivatives (also at the training points) and finite
  differences for Matérn; `divergence` / `curl` satisfy the vector-calculus
  identities and vanish on `DivergenceFree` / `CurlFree` posterior means.
- Every reimplemented pysim function is compared against a numpy
  reference implementation written inline in the test (not against pysim,
  which is not a dependency).

Moved code:

- gaussx's kernel tests move verbatim with the code (`tests/kernels/*`,
  the kernel-operator and batched-matvec tests, the `stable_rbf_kernel`
  tests) and keep passing before anything else is touched.
- Unbiased HSIC matches the Song et al. formula written out densely; `cka`
  of a matrix with itself is one and is scale invariant.
- `center_kernel` of a `LowRankUpdate` stays a `LowRankUpdate` and its
  `as_matrix()` equals `H K H`.
- FastFood frequencies equal the dense `S H G Pi H B` product;
  `fastfood_operator` Gram is unbiased within a sampling bound and its
  error is comparable to `rff_operator` for the RBF kernel (`slow`).

gaussx (its own suite): `trace_product` on two `LowRankUpdate` operands
equals the dense value.

---

## Versioning and release

- kernellib: semver `0.x` via release-please, conventional commits, same as
  gaussx. Public API is only what `kernellib/__init__.py` exports.
- Pins: kernellib `gaussx>=0.1.0`, raised to `>=0.2.0` once the kernel
  layer is removed there; pyrox-gp `kernellib>=0.1.0` (then `>=0.2.0` after
  phase 4). Never upper-bound within `0.x` unless a break is
  known.
- The pin cascade (gaussx → kernellib → pyrox-gp → pyrox-nn) is the main
  ongoing cost of a separate package. Mitigations: keep kernellib's public
  surface small; land breaking changes in kernellib behind a deprecation
  cycle so pyrox-gp can update on its own cadence; run pyrox's test suite
  against kernellib `main` in a weekly extended workflow.

---

## Risks and open questions

| # | Question | Proposed answer |
|---|---|---|
| 1 | PyPI name `kernellib` may be taken | Check before phase 1's release; fallback `kernellib-jax` |
| 2 | Default branch `master` → `main` | Yes, in phase 0 |
| 3 | Where do positivity constraints live? A plain optax user needs softplus somewhere | Not in kernellib v0. Document the pattern (`eqx.tree_at` + `jax.nn.softplus` in the user's loss). Revisit a `kernellib.transforms` module if it is requested |
| 4 | Multi-output kernels (LMC, ICM, OILMM) | Stay in pyrox-gp. They are Gram-only `AbstractKernel` subclasses, so they still type-check against kernellib; moving them is a later decision |
| 5 | `Matern` with general `nu` vs the three closed forms | Static `nu ∈ {0.5, 1.5, 2.5}` as pyrox-gp does today; general `nu` via Bessel is a later addition |
| 6 | float64 assumptions in stable Gram paths | Same as gaussx: accumulate in float64 when x64 is enabled, otherwise degrade gracefully; test both |
| 7 | `to_operator(implicit=...)` default | Explicit `False`. No size heuristic; the caller knows their `N` |
| 8 | pyrox-gp `frozen()` inside NumPyro tracing | Params are resolved through the existing per-call context, so a `frozen()` call inside `_kernel_context` sees one draw. Needs a regression test in pyrox-gp under `handlers.trace` and `handlers.seed` |
| 9 | Manifold learning (eigenmaps, LPP, Schrödinger) from old kernellib | **Resolved 2026-09-26**: brought into scope (decisions log), shipped in #43 and extended by the roadmap's K1–K5 with the `_graph/` package |
| 10 | gaussx 0.2.0 removes public symbols with no shims | Accepted: no external users, pyrox-gp does not use them, and a shim would need the forbidden gaussx → kernellib import. The CHANGELOG maps every symbol to its new name |
| 11 | FastFood scaling `S` for non-RBF kernels | RBF: `s_i ~ χ(d)` scaled by `‖G‖_F⁻¹`. Other stationary kernels: draw `s_i` from the kernel's radial spectral distribution via `sample_frequencies` norms. Documented per kernel; tested by RFF-vs-FastFood Gram agreement |
| 12 | Should `stable_squared_distances` follow the kernels? | No (option 1): it is a distance primitive with a non-kernel consumer inside gaussx; a private copy or moving localization were both worse |

---

## Decisions log

| Date | Decision |
|---|---|
| 2026-09-24 | kernellib is a standalone repo and package, not a fourth workspace member in pyrox, so non-Bayesian users get it without NumPyro |
| 2026-09-24 | Old kernellib code is retired to a `legacy` branch; nothing is ported line by line |
| 2026-09-24 | ~~gaussx keeps all Falkon / EigenPro / HSIC / MMD / Nyström / RFF *operations*; kernellib owns the *algorithms*~~ Superseded 2026-09-25 |
| 2026-09-24 | ~~Placement test: needs a kernel object or a random key → kernellib; matrices / operators in, matrices / operators out → gaussx~~ Superseded 2026-09-25 |
| 2026-09-24 | ~~gaussx gains four additions (unbiased HSIC, CKA, low-rank centering, FastFood)~~ Superseded 2026-09-25: all four are kernellib work except the `trace_product` fast path |
| 2026-09-24 | kernellib API conventions: dependence measures are plain functions; estimators and feature maps are immutable eqx modules with config in the constructor, `fit` returning a new module, and `operator(X)` returning a gaussx `LowRankUpdate` |
| 2026-09-24 | Randomized HSIC / CKA / MMD reuse the matrix-level `hsic` on `LowRankUpdate` operands rather than a separate feature-matrix code path |
| 2026-09-24 | pysim's HSIC family and bandwidth heuristics are reimplemented in kernellib; pysim itself is not changed |
| 2026-09-24 | geonnax is a dependency for basis functions and random-feature primitives; kernellib does not duplicate them |
| 2026-09-24 | Kernel contract: `AbstractKernel` (Gram-only, abstract `__call__`) ⊃ `AbstractPointwiseKernel` (abstract `pairwise`) ⊃ `AbstractStationaryKernel` (shape + spectral density). `pyrox_gp.Kernel` becomes an alias of the first |
| 2026-09-24 | kernellib never imports numpyro; gaussx never imports kernellib |
| 2026-09-25 | The whole kernel layer of gaussx moves to kernellib: kernel operators, Nyström / RFF operators, matrix-level HSIC / MMD / centering, Falkon and EigenPro primitives, `stable_rbf_kernel`, batched kernel matvecs. Rule: anything with a kernel in it lives in kernellib, from the operators up |
| 2026-09-25 | gaussx 0.2.0 removes those symbols outright, no deprecation shims. The only gaussx additions are the low-rank `trace_product` fast path and docs |
| 2026-09-25 | `stable_squared_distances` stays in gaussx (option 1); kernellib wraps it |
| 2026-09-25 | Matrix-level functions live in `kernellib.functional`; the same names at the top level take kernels and data |
| 2026-09-25 | Phase order: kernellib 0.1.0 (with the moved code) → pyrox-gp consumes → gaussx 0.2.0 removal → spectral → algorithms |
| 2026-09-25 | `functional/` distances stay on the expansion ported from pyrox-gp rather than routing through `gaussx_linalg.stable_squared_distances`. That function casts to `float32` by default, and called with the input dtype it performs the same expansion, so routing would either change pyrox-gp's kernel values (breaking goal 5) or add nothing. Revisit if a mixed-precision Gram path is wanted; it would be opt-in |
| 2026-09-25 | Phase 1 kernel contract as built: `spectral_density` / `sample_frequencies` are not yet on `AbstractStationaryKernel`; they arrive with the spectral phase so no kernel is forced to stub them now |
| 2026-09-25 | `AbstractKernel` carries a non-abstract `pairwise` (raises `TypeError`) and an `is_pointwise` property (False). Composites are pointwise exactly when all children are, which is what `to_operator(implicit=True)` checks. `__call__` stays the only abstract method, so the `pyrox_gp.Kernel` alias is unaffected |
| 2026-09-25 | `Periodic` and `Cosine` subclass `AbstractPointwiseKernel`, not `AbstractStationaryKernel`: the lengthscale acts after the sine, not on the distance. Both are PSD for 1-D inputs only, as documented |
| 2026-09-25 | `to_operator(implicit=True)` needs a concrete `noise`: the moved `ImplicitKernelOperator` stores `noise_var` as a static float. Traced or differentiated noise uses `implicit=False`. Making the noise a leaf is a possible later change to the operator |
| 2026-09-25 | Gap found before phase 3: phase 1 never copied the Falkon / EigenPro primitives or `stable_rbf_kernel`, which phase 3 deletes from gaussx. They are copied into kernellib (`_regression/`, `functional/`) before the gaussx removal, so no symbol exists nowhere. The phase 5 estimators build on the moved primitives |
| 2026-09-25 | FastFood implemented at the operator level following gaussx#62: `fastfood_params` draws the diagonals and permutations (lengthscale scalar or ARD), `fastfood_features` applies them with `hadamard_transform`, and `fastfood_operator` returns a `LowRankUpdate` over the features, like `rff_operator`. The separate `FastFoodOperator` class planned earlier is dropped: the structured product only speeds up feature generation, and the covariance operator is the same low-rank form. `hadamard_transform` is kernel-agnostic arithmetic that could live in gaussx or geonnax; it stays here until something else needs it. The kernel-level `FastFoodFeatures` waits for the spectral phase's feature-map base class |
| 2026-09-25 | Spectral contract as built: `spectral_density(omega)` takes frequency *vectors* `(..., D)` (ARD needs them; the Laplace-eigenfunction path evaluates per-axis frequencies) and `sample_frequencies(key, n, d)` returns lengthscale-scaled draws. Neither is abstract. A kernel opts in through `unit_spectral_density(omega_sq, d)` and `sample_unit_frequencies(key, shape, dtype)` for its unit-variance, unit-lengthscale form, and the base class applies `det(Λ)`, `Λω` and the variance, so a user stationary kernel that only defines `shape` still works and raises `NotImplementedError` naming itself on the spectral path |
| 2026-09-25 | Matern frequencies are drawn from the joint multivariate Student-t (`g * sqrt(nu / u)`, one Gamma draw per frequency vector). pyrox-gp's coordinate-wise Student-t draw is the Matern spectrum only in 1-D; a test pins that it fails the characteristic-function check in 3-D. `RationalQuadratic` gets a sampler (Gamma scale mixture of Gaussians) but no density, which needs a Bessel K that JAX lacks |
| 2026-09-25 | `draw_rff_cosine_basis` / `evaluate_rff_cosine_paths` moved to `_spectral/_rff.py` with the pyrox-gp return layout: frequencies at unit lengthscale, lengthscale applied at evaluation, so pyrox-gp's pathwise samplers can pair one draw with hyperparameters cached on a conditioned GP. The kernellib version reads the hyperparameters straight off the kernel; the override arguments stay in the pyrox-gp wrapper. kernellib's pin rises to `gaussx>=0.2.0` in the same PR |
| 2026-09-25 | Feature maps as built: `fit(kernel, X)` takes the inputs as well as the kernel (the API sketch showed `fit(k)`), because an isotropic kernel does not know its input dimension and Nyström selects landmarks from `X`. The random maps store their draw at unit lengthscale and unit variance and read the kernel's hyperparameters at call time, so gradients reach them through a fitted map; Nyström forms `K_ZZ` at call time for the same reason. `operator(X)` is one shared zero-base `LowRankUpdate(Φ, Φ)` rather than per-map calls to `nystrom_operator` / `fastfood_operator`, which build the same operator |
| 2026-09-25 | Orthogonal random features take their directions from `geonnax.randfeat.orthogonal_blocks` but their lengths from the kernel's own radial law (norms of `sample_unit_frequencies`), so ORF works for Matern and RationalQuadratic, not just RBF. `FastFoodFeatures` does the same for FastFood's row lengths `S` (risk 11): norms of unit samples in `d_padded` dimensions, which reduces to `fastfood_params`' χ law for RBF and is exact for the elliptical Matern / RQ laws because their marginals on the unpadded coordinates are the `D`-dimensional laws. A test pins that keeping the RBF `S` for Matern-½ is biased |
| 2026-09-25 | `LaplaceEigenfunctionFeatures` takes half-widths `L` (scalar or per axis, the geonnax and pyrox-nn convention) rather than the sketched `bounds=(-L, L)`; with `L=None` they are `boundary_factor * max|X_d|` (default 1.5), with the Riutort-Mayol rule for choosing the factor in the docstring. The spectral density is evaluated at the per-axis frequency vectors, not at `sqrt` of the summed eigenvalue, which is what makes ARD exact; for an isotropic kernel the two agree (tested). `fit` evaluates the density once so a kernel without one fails there, not at the first call |
| 2026-09-26 | Heuristics as built: `estimate_lengthscale(X, method, *, percent, subsample, key, scale, ard)` with pysim's median / mean / Silverman / Scott rules and three fixes: Silverman and Scott are multiplied by the data's standard deviation (pysim returned the bare `n`-dependent factor), the `percent` neighbour index is counted from the subsample actually used, and self-distances are excluded. `ard=True` returns one lengthscale per dimension. The conversions are named for lengthscales (`lengthscale_to_gamma`, `gamma_to_lengthscale`) and the grid is `lengthscale_grid`; pysim's `get_gamma_grid`, which returned lengthscales, is not carried over |
| 2026-09-26 | Estimator contract as built: `AbstractEstimator` with `fit(X, y, *, key=None)` returning a fitted copy (`dataclasses.replace`), `predict`, `is_fitted` and a differentiable `loss` (MSE). Weights are always `alpha`; targets `(N,)` or `(N, C)`. `KRR(kernel, regularization, solver=gaussx_linalg.DenseSolver(), implicit=False)` solves `(K + λ n I) α = y`: the ridge is scaled by `n`, the Falkon convention, so the two agree when Falkon uses every point as a centre and `λ` does not need retuning as `N` grows. Any gaussx solver strategy works; `implicit=True` builds the `ImplicitKernelOperator` (concrete `λ` only, as with `to_operator`) |
| 2026-09-26 | Dependence as built: `hsic`, `cka`, `kernel_alignment` take `(kernel_x, kernel_y, X, Y)`; MMD is `mmd_squared(kernel, X, Y)` at the top level, matching the `functional` name (the sketch said `mmd`), with biased, unbiased and linear-time estimators. The randomised path computes the statistics from the feature matrices (`‖Φ̄xᵀΦ̄y‖²/n²` and the low-rank form of the unbiased estimator) rather than handing `LowRankUpdate` operands to `functional.hsic`, whose `center_kernel` materialises `N x N`. The `approx` map is a template fitted per kernel with split keys (once on the pooled sample for MMD). `permutation_test(statistic, X, Y, *, key, n_permutations, kind)` takes a `(X, Y) -> scalar` callable and a `kind` (`"independence"` shuffles `Y`, `"two_sample"` shuffles the pooled sample) instead of the sketch's `permutation_test(kl.hsic, kx, ky, X, Y)`, because the two nulls need different permutations. `hsic_input_gradient` is not a separate function: `jax.grad` of `hsic` with respect to the inputs is tested instead |
| 2026-09-26 | `Falkon(kernel, n_inducing, regularization, max_iter, tol, implicit=True, batch_size, jitter)` picks centres uniformly (key required when `M < N`), builds `falkon_preconditioner` on `kernel(Z, Z)` and runs `falkon_solve` against the streamed cross kernel; with every point a centre it equals `KRR` (tested). `EigenPro(kernel, epochs, batch_size, subsample_size, n_components, decay)` runs `lax.scan` SGD with `α_B -= (η/b) g` and `α_S += (η/(b m)) V D Vᵀ K_SB g`, the RKHS-normalised form of the EigenPro update; the spectral exponent is `decay` so that `alpha` is always the weights. Building it exposed three defects in the moved EigenPro primitives, fixed in a separate commit: the `n_components + 1`-step Lanczos misestimated the tail eigenvalue (now dense `eigh` of the already-dense `K_mm`), `β` subtracted `e_i(x)² / (m λ_i)` instead of `(1 - r_i) e_i(x)²`, and the step size used the unpreconditioned top eigenvalue |
| 2026-09-26 | scikit-learn compatibility through an opt-in adapter package, `kernellib.sklearn`, behind the `kernellib[sklearn]` extra. The core estimators stay immutable equinox modules (`fit` returns a fitted copy, so `jax.grad` goes through it); the adapters are mutable scikit-learn estimators that hold the fitted kernellib object (`model_`, `feature_map_`). `import kernellib` still loads no scikit-learn. Kernel fields are nested parameters (`kernel__lengthscale`, `kernel__kernels__0__variance`), set by rebuilding the kernel, so model selection searches over them; `kernel=None` means an RBF at the median-heuristic lengthscale. Regressors (`KernelRidge`, `FalkonRegressor`, `EigenProRegressor`) and transformers (all five feature maps) pass `check_estimator`; `HSIC` (with `normalize=True` for CKA) and `MMD` reimplement pysim's estimator-style classes with permutation p-values but are not predictors, so they follow the conventions without the checks |
| 2026-09-26 | Decomposition as built, and manifold learning brought into scope (the earlier deferral is superseded). `nearest_neighbors(X, k, backend=...)` returns a `KNNGraph`: exact batched brute force in JAX by default, with `pynndescent` (extra `kernellib[neighbors]`) and `sklearn` backends imported lazily inside the function, so `import kernellib` still loads neither (the import guard now also lists pynndescent and numba). `adjacency_matrix` / `graph_laplacian` are dense; the graph kernels (`diffusion`, `regularized_laplacian`, `random_walk`, `cosine_graph`, `commute_time`) are spectral functions of the Laplacian from the old `decomposition/graph.py`. `LaplacianEigenmaps`, `SchrodingerEigenmaps` (potentials: `barrier_potential`, `label_potential`, `spatial_spectral_potential`, with Cahill's `tr(L)/tr(V)` normalisation of α) and `LocalityPreservingProjections` solve the generalised problems densely in JAX or, with `eigen_solver="arpack"`, sparsely with SciPy (SciPy is already a JAX dependency). `KernelPCA` has an exact path and an `approx=` feature-map path. scikit-learn adapters for all four pass `check_estimator`; the Schrödinger adapter takes partial labels as `y` (`-1` unlabelled) |
| 2026-09-26 | `_derivatives.py` is dropped. Kernel derivatives, derivative Gram blocks, predictor gradients and HSIC input gradients are one-line compositions of `jax.grad` / `jacfwd` / `vmap` with `pairwise`, `predict` and `hsic`; a tutorial notebook documents them instead of a module wrapping them |
| 2026-09-29 | Narrows the entry above. Derivative *helpers* stay a tutorial, but derivative *kernels* are objects, because a GP with gradient observations needs the joint covariance as a kernel that composes with `Sum`, `to_operator` and the solvers, which a recipe cannot provide (#58, prompted by mlkernels' `k.diff`). `Derivative(k, dx, dy)` is ∂ₓᵢ∂ₓ'ⱼk for fixed dimensions; `DerivativeIndexed(k)` takes rows `[x, i]` (`i = -1` value, `i = d` partial) and keeps the `(N1, N2)` Gram contract, so any mix of value and partial observations is one Gram; `derivative_inputs` builds the rows. Both are autodiff of `pairwise` and reject kernels whose GP is not mean-square differentiable (`Matern(nu=0.5)`, `White`) |
| 2026-09-29 | pysim is retired and kernellib is its successor (supersedes "pysim itself is not changed"). Its remaining kernel-side content moves here: the `Distance` kernel with distance covariance / correlation and energy distance as HSIC / CKA / MMD under it, `taylor_statistics` for kernel Taylor diagrams, the RV coefficient documented as linear CKA, and its derivations as a notebook. Information-theory estimators stay out of scope |
| 2026-10-05 | The graph, GMRF-structure, randomized-kernel and dependence-penalty work (phases K1–K15) is planned and recorded in the [kernellib roadmap](../../docs/roadmap/roadmap-kernellib.md), which is the reference for those decisions; this document's package layout and ownership map were refreshed to match it (K11). Graph code lives in its own layer-1 package `_graph/`; randomized primitives (`randomized_eigh`, `rp_cholesky`, sketching, `hadamard_transform`) are gaussx's |
| 2026-10-12 | Amends 2026-09-26 and 2026-09-29. Derivative *operators on functions* become public in `_derivatives/` (layer 0): `gradient`, `jacobian`, `hessian`, `laplacian`, `divergence`, `curl` (#268). They are no longer a tutorial recipe, because sensitivity maps (KD3), stochastic traces (KD2), derivative penalties (KD5), density-gradient / SCMS and classifier-margin derivatives all need the same batched, pointwise contract. Kernel derivative Grams stay kernels (`Derivative`, `DerivativeIndexed`); one-off derivatives of a kernel's `pairwise` stay `jax.grad`. The squared-distance clip in the Gram path now acts on the value only, so second derivatives of a predictor at its training points are exact (the tie in `clip` used to halve them) |
| 2026-10-12 | `Tanh` (sigmoid) kernel, `σ² tanh(γ xᵀx′ + c₀)`, added with an `is_psd` contract (#271, KD4). `AbstractKernel.is_psd` is a property defaulting to `True`, like `is_pointwise`; `Tanh` returns `False`; `Sum` / `Product` are PSD iff all parts are, `Scaled` iff its kernel is and the scale is not negative (a traced scale is assumed non-negative), `ActiveDims`, `Warped`, `Periodised`, `Modulated` and `DerivativeIndexed` follow their kernel, `Derivative` is PSD only for `dx == dy` (one-sided and mixed blocks are cross-covariances), and `Residual` is `False` (only a Nyström residual is PSD, which the types cannot show). Centring in randomized `KernelPCA` carries the PSD tag over, never adds it, and `KRR`'s Nyström / RP-Cholesky preconditioners reject a non-PSD kernel. `Periodic` and `Cosine` keep `True` (their 1-D-only caveat depends on the input dimension and stays documented). `to_operator` warns (`UserWarning`) and tags the operator `symmetric` only when `not kernel.is_psd`, never `positive_semidefinite` (a false PSD tag sends gaussx down Cholesky paths); `to_cross_operator` carries no tags, so it does not warn. A large enough ridge (`λn > -λ_min(K)`) makes `KRR` usable with it. The derivative tables of Johnson et al. (2020) are pinned to autodiff in `tests/test_kernel_derivative_tables.py`, with the corrected ARD row (the paper has two sign errors there) |
| 2026-10-12 | KDE and KECA brought into scope (amends the non-goals and the pysim table; user decision, #273). `KernelDensity` (`_density/`, layer 2) is a weighted Parzen estimator evaluated in log space through a private `AbstractStationaryKernel._log_shape` hook, normalised by $S(0) = \int k$ (`spectral_density`), with a closed-form RBF score / Hessian and KD1 autodiff otherwise. The only entropy quantity in scope is the quadratic information potential $\hat V = \mathbf 1^\top K\mathbf 1/N^2$ that KECA ranks by (KD7). Entropy and MI estimators stay out |

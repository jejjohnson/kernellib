---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

| Layer | Path | Owns |
|---|---|---|
| 0 | `functional/` | Pure kernel functions on arrays; matrix-level `hsic`, `cka`, `mmd_squared`, `center_kernel`, graph spectra |
| 0 | `_kernels/` | `AbstractKernel` ⊃ `AbstractPointwiseKernel` ⊃ `AbstractStationaryKernel`, concrete kernels, composition, feature / Nyström / derivative kernels |
| 0 | `_derivatives/` | Derivative operators of callables: gradient, Jacobian, Hessian, Laplacian, divergence, curl; sensitivity maps (stochastic traces planned) |
| 1 | `_operators/` | `KernelOperator`, `ImplicitKernelOperator`, `ImplicitCrossKernelOperator`, `GramOperator`, Nyström / RFF / FastFood low-rank operators; the `to_operator` / `to_cross_operator` bridge |
| 1 | `_spectral/` | Feature maps (RFF, ORF, FastFood, Nyström, Laplace eigenfunctions), `select_landmarks`, RFF prior draws |
| 1 | `_heuristics.py` | Bandwidth heuristics |
| 1 | `_graph/` | Graph types, neighbour search, builders, Laplacians, eigenpairs, graph kernels, GMRF structure |
| 2 | `_regression/` | `KRR`, `Falkon`, `EigenPro`, penalties, the Falkon / EigenPro primitives |
| 2 | `_dependence/` | HSIC, CKA, MMD, distance covariance, permutation tests, streaming CKA |
| 2 | `_decomposition/` | Kernel PCA, Laplacian / Schrödinger eigenmaps, LPP / SEP and their kernel forms |
| 2 | `_density/` | `KernelDensity`: weighted Parzen estimator, score / Hessian, bandwidth selection |
| adapter | `sklearn/` | scikit-learn estimators wrapping the core objects (extra `kernellib[sklearn]`) |
| shared | `_einx.py`, `_testing.py` | einx wrappers; `tree_allclose`, `random_pd_matrix` |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A Gram matrix by hand (`exp(-‖x−y‖²/2ℓ²)`) | a kernel class (`RBF`, `Matern`, …) or `kernellib.functional` |
| Pairwise squared distances | the stationary kernel base (`functional/_distances._pairwise_sq_dist`, over `gaussx.stable_squared_distances`); never `‖x‖² + ‖y‖² − 2xᵀy` by hand, which loses close points in float32; for mixed precision, `functional.stable_rbf_kernel` / `gaussx.stable_squared_distances` |
| `K + σ²I` then `jnp.linalg.solve` / `cholesky` | `to_operator(kernel, X, noise=σ²)` → `gaussx.solve` / `logdet` (PSD-tagged, structure-aware) |
| A matrix-free kernel matvec | `to_operator(..., implicit=True)`, `ImplicitKernelOperator`, `batched_kernel_matvec` |
| A kernel matrix with missing rows, or with a learned or per-row noise | `gram_plus_diagonal(kernel, X, d, mask=...)` |
| Random Fourier / orthogonal / FastFood / Nyström features | `RandomFourierFeatures`, `OrthogonalRandomFeatures`, `FastFoodFeatures`, `NystromFeatures`, `LaplaceEigenfunctionFeatures` |
| Choosing Nyström landmarks | `select_landmarks` (`rpcholesky` recommended) |
| A bandwidth / lengthscale rule | `estimate_lengthscale`, `lengthscale_to_gamma`, `lengthscale_grid` |
| HSIC / CKA / MMD / distance covariance, a permutation test | `hsic`, `cka`, `mmd_squared`, `distance_covariance_squared`, `permutation_test` (matrix level: `kernellib.functional`) |
| Kernel ridge regression, a CG / preconditioned solve | `KRR` (any gaussx solver strategy), `Falkon`, `EigenPro` |
| Centering a Gram | `functional.center_kernel` / `centering_operator` |
| A k-NN graph, a Laplacian, its eigenpairs | `knn_graph`, `graph_from_edges`, `laplacian_eigpairs`, the graph types' `laplacian_operator` |
| A graph kernel or GMRF structure matrix | `diffusion_kernel`, `matern_graph_kernel`, …; `structure_matrix`, `graph_null_space` |
| Kernel PCA / eigenmaps / LPP | `KernelPCA`, `LaplacianEigenmaps`, `LocalityPreservingProjections`, … |
| `log(mean(K(X*, X)))`, a Parzen / KDE density, its score or Hessian | `KernelDensity` (log-space, closed-form RBF score / Hessian, Scott / Silverman / LOO bandwidth) |
| GP derivative covariances | `Derivative`, `DerivativeIndexed`, `derivative_inputs` |
| `vmap(grad(lambda x: f(x[None])[0]))`, a Hessian / Laplacian / divergence / curl of a predictor or vector field | `gradient(f, X)`, `jacobian`, `hessian`, `laplacian`, `divergence`, `curl` |
| `mean(grad(f)(X) ** 2, axis=0)`, a feature or sample relevance from gradients | `sensitivity(f, X)`, `point_sensitivity(f, X)` |
| A trace of a product, a Hadamard transform, an RP-Cholesky | gaussx (`trace_product`, `hadamard_transform`, `rp_cholesky`) |
| RFF arithmetic, Fourier / Wendland / spherical-harmonic / Slepian bases, a Legendre series | `functax.basis.features`, `.fourier`, `.local`, `.sphere`, `.slepian`, `.polynomial` |
| lon/lat to unit vectors, sphere point sets, an icosphere, Gauss–Legendre nodes | `functax.geometry`, `functax.quad` |
| Interpolating or kriging with a kernellib kernel | `functax.interp.RBF` / `Kriging` with `to_functax_kernel(kernel)` |
| A transpose, reshape, axis reduction or inserted-axis broadcast | `kernellib._einx` (`einsum`, `rearrange`, `reduce`, `repeat`) and `einx.<op>` |

## The contracts



### 1. Kernels

- **Pick the level.** `AbstractKernel` needs only the Gram-level
  `__call__(X1, X2) -> (N1, N2)`; `AbstractPointwiseKernel` adds
  `pairwise(x, y) -> ()` (the single differentiation point: derivative
  kernels, the implicit operators' custom JVP, HSIC input gradients);
  `AbstractStationaryKernel` needs `lengthscale` and `variance` fields and
  `shape(r2)`, and gets the closed-form Gram and `diag` for free. Whether a
  kernel is pointwise is the **`is_pointwise` property**, never an
  `isinstance` check (composites are `AbstractKernel`s).
- **Hyperparameters are plain array fields**:
  `eqx.field(default=..., converter=jnp.asarray)`. A Python float would
  become static under `eqx.partition(kernel, eqx.is_array)` and silently stop
  being differentiable through `to_operator(implicit=True)`. Settings that
  pick a code path (`Matern.nu`, `Polynomial.degree`) are
  `eqx.field(static=True)`; validation goes in `__check_init__`.
- **Override cheap paths** where they exist: `diag`, and the private
  `_gram_structure(X) -> GramParts | None` that lets `to_operator` keep a
  diagonal or low-rank Gram structured.
- **Spectral support is opt-in**: `unit_spectral_density(omega_sq, d)` and
  `sample_unit_frequencies(key, shape, dtype)` on a stationary kernel; the
  base turns them into `spectral_density`, `sample_frequencies(key, n, d)`
  and `spectral_variance`. Multivariate frequencies are drawn jointly
  (Matérn's multivariate Student-t), never coordinate-wise.
- **Numerics.** A kernel smooth in r² uses `_smooth_in_r2` (a double-where
  Taylor branch) so `jax.hessian` of `pairwise` is exact at x = y; a rough
  kernel joins the rejection list in `_derivative._check_differentiable`.
  Composites (`Sum`, `Product`, `Scaled`, `ActiveDims`, `Warped`,
  `Periodised`) build from each child's own Gram path.
- **`kernellib.functional`** is arrays in, arrays out, no kernel objects and
  no keys. Its kernel functions take **variance before lengthscale**
  (`rbf_kernel(X1, X2, variance, lengthscale)`), the classes declare
  lengthscale first.
- **Join the zoo.** A new kernel gets a `pytest.param` in `ZOO`
  (`tests/test_kernels.py`): agreement with `functional`, symmetry, PSD,
  `diag`, pointwise-vs-Gram, gradients, `filter_jit` / `vmap`. Spectral
  kernels also go through `tests/spectral/test_density.py`.

### 2. Operators and feature maps

- **Kernel operators** subclass `lx.AbstractLinearOperator`; a new class is
  appended to `_KERNEL_OPERATORS` in `_operators/__init__.py` (which
  registers lineax's predicates and `linearise`) **and** gets an
  `lx.diagonal` registration (gaussx's partial-Cholesky and preconditioned
  CG need the O(N) diagonal). **Tags are claims**: an operator built from a
  raw callable needs `tags={symmetric, positive_semidefinite}` by hand or
  gaussx's fast paths are skipped; a PSD tag on a non-square operator raises.
- **The bridge.** `to_operator(kernel, X, *, noise=None, implicit=False,
  structure="auto")` is the one way from a kernel to a gaussx-ready operator.
  `implicit=True` needs a pointwise kernel and a concrete `noise` (the fused
  `noise_var` is static); a Gram-only kernel raises rather than densifies.
- **Feature maps** subclass `AbstractFeatureMap`: `fit(kernel, X)` returns a
  new map (`dataclasses.replace`), `features(X) -> (N, R)`; configuration is
  static, fitted state (including a trailing `kernel=None` field) are leaves;
  random maps store draws at **unit** lengthscale and variance and read the
  hyperparameters at call time (so gradients flow), accept `Sum` / `Scaled`
  composites via `_require_spectral`, and name their PRNG field `key`.

### 3. Estimators

- **Core estimators are immutable `eqx.Module`s.** Configuration in the
  constructor (static when it is an int, bool or string); fitted fields
  default to `None`, declared after the required ones; `fit(...)` returns a
  **new** module via `dataclasses.replace`; `predict` / `transform` raise
  `RuntimeError` when unfitted. Regressors subclass `AbstractEstimator`
  (`_regression/_base.py`) and implement `_predict`.
- **Solves go through gaussx**: `KRR` takes any `gx.AbstractSolverStrategy`
  and builds preconditioned CG from `gx.NystromPreconditioner` /
  `gx.PartialCholeskyPreconditioner`; never hand-roll CG.
- **Keys.** A `key` is required wherever the result depends on it
  (randomized fits, sampling); `key=None` only where a key merely seeds a
  solver (roadmap decision 6, `docs/roadmap/roadmap.md`).
- **scikit-learn adapters** (`kernellib.sklearn`) are the mutable mirror:
  `__init__` stores parameters verbatim, `fit` returns `self`, fitted
  attributes end in `_`, NumPy in and out, `_KernelParamsMixin` before
  `BaseEstimator`, and every adapter passes `check_estimator`
  (`tests/sklearn/test_estimator_checks.py`, integration tier).

### 4. JAX numerics and the einx convention

- Pure functions; explicit keys; no Python control flow on traced values;
  builders that need concrete indices (graph construction) run eagerly and
  say so.
- The test suite runs with x64 on (`tests/conftest.py`); build constants with
  the input's dtype.
- **einx for every operation on a dense array**, in `src/` and `tests/`:
  contractions and transposes `einsum(A, x, "j i, j -> i")` (never `A.T @ x`,
  `jnp.einsum`, `jnp.transpose`); reshapes `rearrange` (never `.reshape`);
  axis reductions `reduce(K, "i j -> j", "mean")` (never `jnp.mean(K,
  axis=0)`); inserted-axis broadcasts `einx.subtract("i j, j -> i j", K,
  col)` (never `K - col[None, :]`). Use the `kernellib._einx` wrappers
  (tensor first, pattern last for `einsum`; raw `einx.<op>` takes the pattern
  first). Fine as they are: `L @ z` without a transpose, full reductions,
  `jnp.eye` / `jnp.diag`, `jnp.concatenate` / `jnp.stack`, lineax operator
  methods, and `axis=` on scipy / numpy sparse objects. **No test or lint
  rule enforces this** (older tests still break it), so grep your diff for
  `axis=`, `[:, None]`, `[None, :]`, `.T` and `reshape` before committing.

### The public API

- `__all__` in `src/kernellib/__init__.py` is the contract: sorted in RUF022
  order and unique (`tests/test_public_api.py`); a new non-package top-level
  module joins `SUBMODULES` there with its own sorted `__all__`.
- Each public name gets `::: kernellib.<Name>` on its page in `docs/api/` and
  a row in `docs/api/index.md` (no test checks this), and
  `uv run poe capabilities`.
- Google-style docstrings with jaxtyping shapes and an **executable**
  `Examples:` block: `--doctest-modules` runs every one in the fast tier, so
  verify the expected output against what the code prints. A doctest over
  5 s goes into `_SLOW_DOCTESTS` in `tests/conftest.py`; `kernellib.sklearn`
  doctests are integration automatically.

## Python

Type hints on every public function, Google-style docstrings,
`eqx.Module` (not dataclasses) for anything that flows through JAX
(NamedTuples are fine for results such as `PermutationTestResult`).

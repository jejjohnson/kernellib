# API Reference

Everything listed in `kernellib.__all__` is importable from the top level:

```python
import kernellib as kl

kl.__version__
```

The submodules are an implementation detail you are welcome to reach into,
but never have to. Modules appear here as each phase of the
[architecture](../architecture/) lands.

## Modules

| Module | Contents |
|---|---|
| [Kernels](kernels.md) | `AbstractKernel`, `AbstractPointwiseKernel`, `AbstractStationaryKernel`, `RBF`, `Matern`, `RationalQuadratic`, `Periodic`, `Cosine`, `SpectralMixture`, `White`, `Constant`, `Linear`, `SphericalLinear`, `Polynomial`, `Tanh`, `Index`, `Distance`, `Sum`, `Product`, `Scaled`, `ActiveDims`, `Warped`, `Stretch`, `Shift`, `Periodised`, `FeatureKernel`, `Modulated`, `ChangePoints`, `Additive`, `Orthogonal`, `GaussianDensity`, `EmpiricalDensity`, `sobol_shares`, `nystrom_kernel`, `Residual`, `Derivative`, `DerivativeIndexed`, `derivative_inputs`, `to_operator`, `to_cross_operator`, `to_functax_kernel`; `Gneiting`, `Advected`, `RandomAdvectionRBF` and `LinearModelKernel` (space–time, on the Geo page); `CurlFree`, `DivergenceFree`, `Helmholtz`, `vector_inputs` (vector fields, on the Geo page) |
| [Derivatives](derivatives.md) | `gradient`, `jacobian`, `hessian`, `laplacian`, `divergence`, `curl`: batched, exact derivatives of predictors and vector fields; `sensitivity`, `point_sensitivity`: sensitivity maps of predictors and dataset functionals |
| [Functional](functional.md) | `rbf_kernel`, `matern_kernel`, `rational_quadratic_kernel`, `periodic_kernel`, `cosine_kernel`, `linear_kernel`, `spherical_linear_kernel`, `polynomial_kernel`, `tanh_kernel`, `distance_kernel`, `white_kernel`, `constant_kernel`, `kernel_add`, `kernel_mul`, `stable_rbf_kernel`; `centering_operator`, `center_kernel`, `hsic`, `cka`, `mmd_squared` |
| [Operators](operators.md) | `KernelOperator`, `ImplicitKernelOperator`, `ImplicitCrossKernelOperator`, `GramOperator`, `gram_plus_diagonal`, `weighted_cross`, `implicit_cross_kernel`, `batched_kernel_matvec`, `batched_kernel_rmatvec`, `nystrom_operator`, `rff_operator`, `fastfood_params`, `fastfood_features`, `fastfood_operator`, `FastFoodParams`, `fastfood_frequencies`, `hadamard_transform` |
| [Spectral](spectral.md) | `AbstractStationaryKernel.spectral_density` / `sample_frequencies`, `AbstractFeatureMap`, `RandomFourierFeatures`, `OrthogonalRandomFeatures`, `FastFoodFeatures`, `NystromFeatures`, `select_landmarks`, `LaplaceEigenfunctionFeatures`, `DivergenceFreeFeatures`, `CurlFreeFeatures`, `HelmholtzFeatures`, `PeriodicFeatures`, `SphericalHarmonicFeatures`, `SlepianFeatures` and `MeshLaplaceFeatures` (on the Geo page, with `MeshMatern`, `MeshHeat`, `AbstractMeshKernel`), `KroneckerFeatures` (separable space × time), `SumFeatures` (one map per part of a sum), `GraphEigenFeatures` (on the Graphs page), `draw_rff_cosine_basis`, `evaluate_rff_cosine_paths`, `spectral_mixture_start` |
| [Heuristics](heuristics.md) | `estimate_lengthscale`, `lengthscale_to_gamma`, `gamma_to_lengthscale`, `lengthscale_grid` |
| [Dependence](dependence.md) | `hsic`, `cka`, `kernel_alignment`, `mmd_squared`, `distance_covariance_squared`, `distance_correlation_squared`, `energy_distance`, `taylor_statistics`, `TaylorStatistics`, `permutation_test`, `PermutationTestResult` |
| [Regression](regression.md) | `AbstractEstimator`, `KRR`, `Falkon`, `EigenPro`, `falkon_preconditioner`, `falkon_solve`, `falkon_predict`, `FalkonPreconditioner`, `FalkonInfo`, `eigenpro_preconditioner`, `eigenpro_step_size`, `eigenpro_correction`, `EigenProPreconditioner` |
| [Graphs](graph.md) | `AbstractGraph`, `Graph`, `GraphTopology`, `GridGraph`; `knn_graph`, `graph_from_neighbors`, `radius_graph`, `radius_neighbors`, `grid_graph`, `graph_from_adjacency`, `graph_from_edges`, `edge_weights`; `delaunay_graph`, `gabriel_graph`, `relative_neighborhood_graph`; `nearest_neighbors`, `KNNGraph`, `adjacency_matrix`, `graph_laplacian`; `laplacian_eigpairs`, `n_components_graph`; `matern_graph_kernel`, `diffusion_kernel`, `regularized_laplacian_kernel`, `random_walk_kernel`, `cosine_graph_kernel`, `commute_time_kernel`; `GraphMatern`, `GraphHeat`, `GraphEigenFeatures`; `RootedTree`, `TreeSites`, `TailUp`, `TailDown`; `structure_matrix`, `graph_null_space`, `mesh_graph` |
| [Decomposition](decomposition.md) | `KernelPCA` (dense, randomized and feature-map paths; supervised / fair; pre-images), `LaplacianEigenmaps`, `SchrodingerEigenmaps`, `LocalityPreservingProjections`, `SchrodingerEigenmapProjections`, `KernelLocalityPreservingProjections`, `KernelSchrodingerProjections`, `laplacian_eigenmap`, `schrodinger_eigenmap`, `combine_potentials`, `barrier_potential`, `label_potential`, `spatial_spectral_graph`, `spatial_spectral_potential` |
| [Density](density.md) | `KernelDensity`: weighted Parzen estimator with log-space evaluation, closed-form (RBF) or autodiff score and Hessian, Scott / Silverman / leave-one-out bandwidths, streaming `batch_size` path |
| [scikit-learn](sklearn.md) | Optional `kernellib.sklearn`: `KernelRidge`, `FalkonRegressor`, `EigenProRegressor`, feature-map transformers, `HSIC`, `MMD`, `KernelDensity` |

## Package overview

::: kernellib
    options:
      members: false
      show_root_heading: false
      show_source: false

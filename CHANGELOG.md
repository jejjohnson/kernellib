# Changelog

## [0.0.31](https://github.com/jejjohnson/kernellib/compare/v0.0.30...v0.0.31) (2026-12-30)


### Features

* **operators:** add GramOperator, a kernel matrix with missing rows and the noise apart ([#420](https://github.com/jejjohnson/kernellib/issues/420)) ([3d12e93](https://github.com/jejjohnson/kernellib/commit/3d12e93044d1be8bae06d37fc72edd06bfb07bc6))

## [0.0.30](https://github.com/jejjohnson/kernellib/compare/v0.0.29...v0.0.30) (2026-12-30)


### Features

* **kernels:** add a linear kernel on the sphere for emulators with many inputs ([#415](https://github.com/jejjohnson/kernellib/issues/415)) ([687cb67](https://github.com/jejjohnson/kernellib/commit/687cb67b161dc95bf6e7a2818af5509e27ba0053)), refs [#406](https://github.com/jejjohnson/kernellib/issues/406)
* **kernels:** averages of rbf, linear and constant at an uncertain input ([#419](https://github.com/jejjohnson/kernellib/issues/419)) ([d11a867](https://github.com/jejjohnson/kernellib/commit/d11a86741b54d0e11a405c9dfa173a99e7e00308)), refs [#418](https://github.com/jejjohnson/kernellib/issues/418)

## [0.0.29](https://github.com/jejjohnson/kernellib/compare/v0.0.28...v0.0.29) (2026-12-29)


### Features

* **kernels:** add ChangePoints, one kernel on each side of a place ([#412](https://github.com/jejjohnson/kernellib/issues/412)) ([5cef330](https://github.com/jejjohnson/kernellib/commit/5cef3305d09672cb57d9ea1640538031e67f251e))
* **kernels:** add label, additive and spectral mixture kernels ([#407](https://github.com/jejjohnson/kernellib/issues/407)) ([2a13516](https://github.com/jejjohnson/kernellib/commit/2a13516aad9a9cc18eb400a3e41c70450d637217))
* **spectral:** add a feature map for sums of kernels ([#411](https://github.com/jejjohnson/kernellib/issues/411)) ([086cfdd](https://github.com/jejjohnson/kernellib/commit/086cfddf303517574385c2190487e2ad7df4eccd))

## [0.0.28](https://github.com/jejjohnson/kernellib/compare/v0.0.27...v0.0.28) (2026-12-28)


### Bug Fixes

* **distances:** take squared distances from gaussx, so float32 keeps close points ([#399](https://github.com/jejjohnson/kernellib/issues/399)) ([f055b97](https://github.com/jejjohnson/kernellib/commit/f055b978fca22bffb35e66f17662c1590355fd0b))
* **docs:** judge the tide of page 9.2 over exactly eight weeks ([#396](https://github.com/jejjohnson/kernellib/issues/396)) ([6a766e8](https://github.com/jejjohnson/kernellib/commit/6a766e8abbb31be0e95cf61e9e961c2d5609f5ee))

## [0.0.27](https://github.com/jejjohnson/kernellib/compare/v0.0.26...v0.0.27) (2026-12-27)


### Features

* **geo:** the covariance of a linear model driven by random pushes ([#358](https://github.com/jejjohnson/kernellib/issues/358)) ([bca7486](https://github.com/jejjohnson/kernellib/commit/bca74865e7f155c008ccfe6b4e0369916f94ab1f)), refs [#355](https://github.com/jejjohnson/kernellib/issues/355)

## [0.0.26](https://github.com/jejjohnson/kernellib/compare/v0.0.25...v0.0.26) (2026-12-25)


### Features

* **operators:** read blocks of a kernel operator without forming it ([#353](https://github.com/jejjohnson/kernellib/issues/353)) ([014c3aa](https://github.com/jejjohnson/kernellib/commit/014c3aa280c99c08c023592b0e7860c030c19021))

## [0.0.25](https://github.com/jejjohnson/kernellib/compare/v0.0.24...v0.0.25) (2026-12-24)


### Bug Fixes

* **docs:** the docs build no longer depends on doi.org ([#342](https://github.com/jejjohnson/kernellib/issues/342)) ([ae2f75e](https://github.com/jejjohnson/kernellib/commit/ae2f75e0ccf86c6abfe8c11a1cef4d8a9efc1cc8))
* the package imports where warnings are errors ([#351](https://github.com/jejjohnson/kernellib/issues/351)) ([f0cc6de](https://github.com/jejjohnson/kernellib/commit/f0cc6dedb525ec2f06fcea76e7df8ad8803b34df))

## [0.0.24](https://github.com/jejjohnson/kernellib/compare/v0.0.23...v0.0.24) (2026-12-05)


### Features

* **geo:** add the localisation tapers and localization_matrix ([#328](https://github.com/jejjohnson/kernellib/issues/328)) ([aca0391](https://github.com/jejjohnson/kernellib/commit/aca0391bfd94f299b21b88adde4b50f4ebbbe109)), closes [#325](https://github.com/jejjohnson/kernellib/issues/325)
* **kernels:** closed-form kernel means and initial errors for RBF and Matérn ([#322](https://github.com/jejjohnson/kernellib/issues/322)) ([663b0c5](https://github.com/jejjohnson/kernellib/commit/663b0c5aff83b9732328e8cd8816f648b3c887f8)), closes [#321](https://github.com/jejjohnson/kernellib/issues/321)

## [0.0.23](https://github.com/jejjohnson/kernellib/compare/v0.0.22...v0.0.23) (2026-12-01)


### Bug Fixes

* **operators:** register lineax.conj and lineax.materialise for the kernel operators ([#316](https://github.com/jejjohnson/kernellib/issues/316)) ([26943cb](https://github.com/jejjohnson/kernellib/commit/26943cbcbe0d40ca0f1aeda079a86e4009045215)), closes [#314](https://github.com/jejjohnson/kernellib/issues/314)

## [0.0.22](https://github.com/jejjohnson/kernellib/compare/v0.0.21...v0.0.22) (2026-10-21)


### Features

* **density:** add KernelDensity, a weighted Parzen estimator with score, Hessian and bandwidth selection ([#281](https://github.com/jejjohnson/kernellib/issues/281)) ([49d2b5f](https://github.com/jejjohnson/kernellib/commit/49d2b5fc0e556ffcf20d7a85aa6eed133744258f))
* **derivatives:** add gradient, jacobian, hessian, laplacian, divergence and curl operators ([#278](https://github.com/jejjohnson/kernellib/issues/278)) ([3eac194](https://github.com/jejjohnson/kernellib/commit/3eac194a6330b0efa9f2b00f460f63fe955ba3a9)), closes [#268](https://github.com/jejjohnson/kernellib/issues/268)
* **derivatives:** add sensitivity and point_sensitivity maps (KD3) ([#280](https://github.com/jejjohnson/kernellib/issues/280)) ([a50ad0c](https://github.com/jejjohnson/kernellib/commit/a50ad0ce22616eb064ddba35471cbeeaa6e38805))
* **kernels:** tanh (sigmoid) kernel and closed-form derivative tests ([#277](https://github.com/jejjohnson/kernellib/issues/277)) ([98fbbc7](https://github.com/jejjohnson/kernellib/commit/98fbbc71aeb33ae3a42fc0fa518eb0e1948a9b4a))

## [0.0.21](https://github.com/jejjohnson/kernellib/compare/v0.0.20...v0.0.21) (2026-10-12)


### Features

* **geo:** add curl-free, divergence-free and helmholtz vector-field kernels (GEO15) ([#262](https://github.com/jejjohnson/kernellib/issues/262)) ([c28f4e6](https://github.com/jejjohnson/kernellib/commit/c28f4e666b889d2bc5ff7041308ab0005ed33adb)), closes [#214](https://github.com/jejjohnson/kernellib/issues/214)
* **geo:** add divergence-free and curl-free hilbert-space features for 2-d vector fields (GEO23) ([#263](https://github.com/jejjohnson/kernellib/issues/263)) ([95554a4](https://github.com/jejjohnson/kernellib/commit/95554a44966fe335904396e28195b29281fb2054)), closes [#223](https://github.com/jejjohnson/kernellib/issues/223)
* **geo:** add Gibbs and Paciorek–Schervish nonstationary kernels (GEO14) ([#256](https://github.com/jejjohnson/kernellib/issues/256)) ([271924f](https://github.com/jejjohnson/kernellib/commit/271924fb0496b0ad09fc66466e54d7a0bb6f2c0b)), closes [#213](https://github.com/jejjohnson/kernellib/issues/213)
* **geo:** add latitude-dependent and axially symmetric sphere kernels (GEO11) ([#255](https://github.com/jejjohnson/kernellib/issues/255)) ([415ab97](https://github.com/jejjohnson/kernellib/commit/415ab97e38306b8cf5807890cea4678be1e6677d)), closes [#210](https://github.com/jejjohnson/kernellib/issues/210)
* **graph:** add RootedTree and tail-up / tail-down tree kernels (GEO16) ([#261](https://github.com/jejjohnson/kernellib/issues/261)) ([09f8156](https://github.com/jejjohnson/kernellib/commit/09f8156268d5796e09bc23875a4d4fcc4e946a59)), closes [#215](https://github.com/jejjohnson/kernellib/issues/215)
* **spectral:** add KroneckerFeatures for separable space-time feature products (GEO24) ([#260](https://github.com/jejjohnson/kernellib/issues/260)) ([3054555](https://github.com/jejjohnson/kernellib/commit/3054555de00099bee36b65c55962138c0598a7b0)), closes [#224](https://github.com/jejjohnson/kernellib/issues/224)

## [0.0.20](https://github.com/jejjohnson/kernellib/compare/v0.0.19...v0.0.20) (2026-10-11)


### Features

* **geo:** add advected and random-advection transport kernels (GEO13) ([#249](https://github.com/jejjohnson/kernellib/issues/249)) ([ef44ae2](https://github.com/jejjohnson/kernellib/commit/ef44ae22febb3860127e85eb338e75f6a6e02a96)), closes [#212](https://github.com/jejjohnson/kernellib/issues/212)
* **geo:** add the Gneiting non-separable space-time kernel (GEO12) ([#248](https://github.com/jejjohnson/kernellib/issues/248)) ([a52c8b1](https://github.com/jejjohnson/kernellib/commit/a52c8b104221a502b41e0e7b88b0b7fe013e0950)), closes [#211](https://github.com/jejjohnson/kernellib/issues/211)
* **geo:** covariance tapering into a sparse gaussx operator (GEO8) ([#241](https://github.com/jejjohnson/kernellib/issues/241)) ([a247023](https://github.com/jejjohnson/kernellib/commit/a247023c77f1712f37c10af7085ba55b9f8e719a)), closes [#207](https://github.com/jejjohnson/kernellib/issues/207)
* **geo:** SphereMatern and SphereHeat kernels as Legendre series (GEO9) ([#242](https://github.com/jejjohnson/kernellib/issues/242)) ([b7ef4ca](https://github.com/jejjohnson/kernellib/commit/b7ef4cabf041c48b3a0eca12b2c4d22b2c4d6ead)), closes [#208](https://github.com/jejjohnson/kernellib/issues/208)
* **graph:** add GraphEigenFeatures and GraphMatern / GraphHeat kernels (GEO20) ([#250](https://github.com/jejjohnson/kernellib/issues/250)) ([4a1362d](https://github.com/jejjohnson/kernellib/commit/4a1362df0cc9501f7122627a6995635f60a6f9a8)), closes [#220](https://github.com/jejjohnson/kernellib/issues/220)
* **spectral:** add MeshLaplaceFeatures, Matérn on triangulated surfaces (GEO21) ([#251](https://github.com/jejjohnson/kernellib/issues/251)) ([ad499c9](https://github.com/jejjohnson/kernellib/commit/ad499c936f9783f87ed53d0b028397a397a90623)), closes [#221](https://github.com/jejjohnson/kernellib/issues/221)
* **spectral:** add SlepianFeatures, cap-localised spherical-harmonic features (GEO19) ([#244](https://github.com/jejjohnson/kernellib/issues/244)) ([3fdf12a](https://github.com/jejjohnson/kernellib/commit/3fdf12a4b7de93b45c5a1d10f056a89276af6fca))
* **spectral:** PeriodicFeatures, exact Bessel-series features of the Periodic kernel (GEO22) ([#245](https://github.com/jejjohnson/kernellib/issues/245)) ([eeb2a7e](https://github.com/jejjohnson/kernellib/commit/eeb2a7e90db4b0bdc7dc2ae48ac7136a529b856d)), closes [#222](https://github.com/jejjohnson/kernellib/issues/222)
* **spectral:** SphericalHarmonicFeatures for sphere-series kernels (GEO10) ([#243](https://github.com/jejjohnson/kernellib/issues/243)) ([0e815c0](https://github.com/jejjohnson/kernellib/commit/0e815c0fa4a9208b707cfec8d7b327a4491b1c65)), closes [#209](https://github.com/jejjohnson/kernellib/issues/209)

## [0.0.19](https://github.com/jejjohnson/kernellib/compare/v0.0.18...v0.0.19) (2026-10-10)


### Features

* **geo:** add great_circle_distance, chordal_distance and EARTH_RADIUS_KM (GEO1) ([#231](https://github.com/jejjohnson/kernellib/issues/231)) ([eef64d2](https://github.com/jejjohnson/kernellib/commit/eef64d2dc337565ba6bdcad15b4359d9803e13e2))
* **geo:** add great-circle kernels positive definite on the sphere (GEO3) ([#233](https://github.com/jejjohnson/kernellib/issues/233)) ([aeeda87](https://github.com/jejjohnson/kernellib/commit/aeeda8760940117ad2e131ccf74f9df3a17dcf43))
* **geo:** add LinearTransform and GeometricAnisotropy kernel wrappers (GEO6) ([#236](https://github.com/jejjohnson/kernellib/issues/236)) ([3ad116e](https://github.com/jejjohnson/kernellib/commit/3ad116ed874c0656b112e6a1fd8f2cb334993945))
* **geo:** add the Chordal kernel wrapper for lon/lat inputs (GEO2) ([#232](https://github.com/jejjohnson/kernellib/issues/232)) ([388e636](https://github.com/jejjohnson/kernellib/commit/388e636536616e35e7657b9056fb6a2cb9c0ad9f))
* **geo:** classical geostatistics covariance models (GEO5) ([#235](https://github.com/jejjohnson/kernellib/issues/235)) ([20bb87b](https://github.com/jejjohnson/kernellib/commit/20bb87bd69dc35bc4f2b3d144faffbe9968773cc))
* **geo:** empirical_variogram and fit_variogram (GEO7) ([#237](https://github.com/jejjohnson/kernellib/issues/237)) ([676ff01](https://github.com/jejjohnson/kernellib/commit/676ff015ed1a2f006040356417e98be7945bb0ca))
* **geo:** great-circle metric for neighbour search and lengthscale heuristics (GEO4) ([#234](https://github.com/jejjohnson/kernellib/issues/234)) ([57827e6](https://github.com/jejjohnson/kernellib/commit/57827e63b0d21e72d2f38fa639460e79a1da1cea)), closes [#203](https://github.com/jejjohnson/kernellib/issues/203)
* **spectral:** funk_hecke_coefficients for zonal kernels on the sphere (GEO18) ([#238](https://github.com/jejjohnson/kernellib/issues/238)) ([0e31c7f](https://github.com/jejjohnson/kernellib/commit/0e31c7fe36f2f321ca1099d324353da8626b31d1))


### Bug Fixes

* **regression:** adapt KRR to gaussx 0.6.4's solver defaults; pin gaussx v0.6.5 ([#229](https://github.com/jejjohnson/kernellib/issues/229)) ([4e329c6](https://github.com/jejjohnson/kernellib/commit/4e329c6b44b372cd8abe33f1624b329eac1c9bdf))

## [0.0.18](https://github.com/jejjohnson/kernellib/compare/v0.0.17...v0.0.18) (2026-10-08)


### Features

* **graph:** residual-check and restart laplacian_eigpairs(method="lanczos") ([#185](https://github.com/jejjohnson/kernellib/issues/185)) ([b8af74c](https://github.com/jejjohnson/kernellib/commit/b8af74c73d5c02e6f7b32f816020ce4e7f03cfe2)), closes [#181](https://github.com/jejjohnson/kernellib/issues/181)


### Bug Fixes

* **decomposition:** reject signed-weight graphs under the eigenmap degree constraint ([#186](https://github.com/jejjohnson/kernellib/issues/186)) ([a3b06c2](https://github.com/jejjohnson/kernellib/commit/a3b06c21652fe1b1a60631d83a84216af5544626)), closes [#180](https://github.com/jejjohnson/kernellib/issues/180)
* **regression:** KRR GMRES honours tol/max_steps; KernelRidge exposes tol/max_steps/throw ([#187](https://github.com/jejjohnson/kernellib/issues/187)) ([ec5a857](https://github.com/jejjohnson/kernellib/commit/ec5a8571264dfb7653584f81bf314d029d4bce18)), closes [#182](https://github.com/jejjohnson/kernellib/issues/182)

## [0.0.17](https://github.com/jejjohnson/kernellib/compare/v0.0.16...v0.0.17) (2026-10-07)


### Features

* **decomposition:** eigen_solver="lobpcg", a JAX-native sparse eigensolver for graph embeddings ([#174](https://github.com/jejjohnson/kernellib/issues/174)) ([d667fd1](https://github.com/jejjohnson/kernellib/commit/d667fd13d5620432953c85d9e3bebe2607cb845d)), closes [#91](https://github.com/jejjohnson/kernellib/issues/91)
* **regression:** CG iteration stats and non-throwing solves on KRR, jit select_landmarks ([#168](https://github.com/jejjohnson/kernellib/issues/168)) ([17cf82e](https://github.com/jejjohnson/kernellib/commit/17cf82e7b7fc53a668e594b9bbb359b7f65150ad))
* **regression:** laplacian_penalty accepts an AbstractGraph ([#165](https://github.com/jejjohnson/kernellib/issues/165)) ([1faccea](https://github.com/jejjohnson/kernellib/commit/1faccea1d63412a03efd707b6b7693eb534db61c)), closes [#153](https://github.com/jejjohnson/kernellib/issues/153)


### Bug Fixes

* **decomposition:** centre the KernelPCA pre-image targets ([#167](https://github.com/jejjohnson/kernellib/issues/167)) ([3a83a09](https://github.com/jejjohnson/kernellib/commit/3a83a090e1baf531f07718f018fa432d2fa58af6))
* **decomposition:** check Lanczos eigenpair residuals and grow the Krylov space until they converge ([#171](https://github.com/jejjohnson/kernellib/issues/171)) ([acce208](https://github.com/jejjohnson/kernellib/commit/acce20866823f1ba8e8f3b9f95e5d261e5ab6245))
* **graph:** neighbour backends return distances in X's dtype ([#170](https://github.com/jejjohnson/kernellib/issues/170)) ([35a7002](https://github.com/jejjohnson/kernellib/commit/35a7002e6dee130ed71a4d064555d3b5abbc0a7a))
* **graph:** tell obtuse hull edges from non-Delaunay edges in mesh_graph ([#164](https://github.com/jejjohnson/kernellib/issues/164)) ([7b7759a](https://github.com/jejjohnson/kernellib/commit/7b7759a112f974f488c55730ee1ba5fc588b584b))
* **regression:** float32 / small-lambda robustness for KRR, Falkon and EigenPro ([#172](https://github.com/jejjohnson/kernellib/issues/172)) ([961ee41](https://github.com/jejjohnson/kernellib/commit/961ee4146265c6e516edcfc5afb7898212a6f15d)), closes [#162](https://github.com/jejjohnson/kernellib/issues/162)


### Performance Improvements

* **graph:** closed-form path/cycle eigenpairs for Kronecker laplacian_eigpairs ([#166](https://github.com/jejjohnson/kernellib/issues/166)) ([c8912f7](https://github.com/jejjohnson/kernellib/commit/c8912f79c0b2371edf0cad6ae74ec9c833e46fed))

## [0.0.16](https://github.com/jejjohnson/kernellib/compare/v0.0.15...v0.0.16) (2026-10-05)


### Features

* **decomposition:** graph-input eigenmaps, combine_potentials, SEP and kernel LPP / SEP (K5) ([#146](https://github.com/jejjohnson/kernellib/issues/146)) ([cc29fd6](https://github.com/jejjohnson/kernellib/commit/cc29fd651bdbdba91b7d9a98daa63c454c370a69))
* **graph:** add Delaunay, Gabriel and relative-neighbourhood proximity graphs (K15) ([#145](https://github.com/jejjohnson/kernellib/issues/145)) ([fb96a39](https://github.com/jejjohnson/kernellib/commit/fb96a39f2fe24eff2062c4ee586370e24afaea2d))

## [0.0.15](https://github.com/jejjohnson/kernellib/compare/v0.0.14...v0.0.15) (2026-10-03)


### Features

* **graph:** add GMRF null spaces, scaled structure matrices and mesh graphs (K6) ([#139](https://github.com/jejjohnson/kernellib/issues/139)) ([60dcaa5](https://github.com/jejjohnson/kernellib/commit/60dcaa5f96009c44f425ce9004078e614b7178c8))
* **graph:** laplacian_eigpairs and n_components_graph (K3) ([#137](https://github.com/jejjohnson/kernellib/issues/137)) ([74888ac](https://github.com/jejjohnson/kernellib/commit/74888acc9ad5c96bc8648de6ae75e9ba570a439c))

## [0.0.14](https://github.com/jejjohnson/kernellib/compare/v0.0.13...v0.0.14) (2026-10-03)


### Features

* **decomposition:** randomized KernelPCA via gx.randomized_eigh (K10) ([#134](https://github.com/jejjohnson/kernellib/issues/134)) ([60d098c](https://github.com/jejjohnson/kernellib/commit/60d098caffd3b3a4d7712020082eaa0ea2b41e08)), closes [#118](https://github.com/jejjohnson/kernellib/issues/118)
* **graph:** graph builders and radius neighbours (K2, part 2) ([#130](https://github.com/jejjohnson/kernellib/issues/130)) ([a8e57fe](https://github.com/jejjohnson/kernellib/commit/a8e57fe5a335c3b341f42bd67431ed6426ab98b6)), closes [#110](https://github.com/jejjohnson/kernellib/issues/110)
* **graph:** sparse graph types and their gaussx operators (K2, part 1) ([#127](https://github.com/jejjohnson/kernellib/issues/127)) ([5755e7a](https://github.com/jejjohnson/kernellib/commit/5755e7ae2799f9f437d5a1b3015837f0a80fc8e9))
* **regression:** preconditioned KRR with Nystrom and RPCholesky (K9) ([#133](https://github.com/jejjohnson/kernellib/issues/133)) ([ca4e98a](https://github.com/jejjohnson/kernellib/commit/ca4e98ad55a6ab7a0d5b7a4d7a7290f7bf4bca1a)), closes [#117](https://github.com/jejjohnson/kernellib/issues/117)
* **spectral:** select_landmarks with RPCholesky and greedy pivoting (K8) ([#131](https://github.com/jejjohnson/kernellib/issues/131)) ([2b975ce](https://github.com/jejjohnson/kernellib/commit/2b975ce90a4df36ad436f907174980300b4624cb)), closes [#116](https://github.com/jejjohnson/kernellib/issues/116)

## [0.0.13](https://github.com/jejjohnson/kernellib/compare/v0.0.12...v0.0.13) (2026-10-01)


### Bug Fixes

* wave-1 review follow-ups (jit-safe checks, symmetric penalties, jitted plain KPCA) ([#108](https://github.com/jejjohnson/kernellib/issues/108)) ([96ba637](https://github.com/jejjohnson/kernellib/commit/96ba63738391ba287dcd98e0a44effb590d9f776))

## [0.0.12](https://github.com/jejjohnson/kernellib/compare/v0.0.11...v0.0.12) (2026-09-30)


### Features

* **decomposition:** supervised and fair KernelPCA, pre-images and center_cross_kernel (K14) ([#104](https://github.com/jejjohnson/kernellib/issues/104)) ([0bc6fa1](https://github.com/jejjohnson/kernellib/commit/0bc6fa11f2deddcd3ca8d4c2c094b40f78f31085))
* **dependence:** gradient-safe CKA, U-centred unbiased HSIC, CKAAccumulator and a Gaussian bandwidth (K12) ([#101](https://github.com/jejjohnson/kernellib/issues/101)) ([6af61dc](https://github.com/jejjohnson/kernellib/commit/6af61dc96231b208f725a1ee910c6cac08a8ab99))
* **regression:** quadratic-penalty KRR for fair KRR and LapRLS (K13) ([#103](https://github.com/jejjohnson/kernellib/issues/103)) ([97399d8](https://github.com/jejjohnson/kernellib/commit/97399d898bd7822352093779768dbc247a8699a3))

## [0.0.11](https://github.com/jejjohnson/kernellib/compare/v0.0.10...v0.0.11) (2026-09-29)


### Features

* **dependence:** distance kernel, distance correlation and energy distance ([#74](https://github.com/jejjohnson/kernellib/issues/74)) ([0477606](https://github.com/jejjohnson/kernellib/commit/0477606c3d64336b51c8d74f09ffd7daae78a67b))
* **dependence:** taylor_statistics for kernel taylor diagrams ([#75](https://github.com/jejjohnson/kernellib/issues/75)) ([df9578f](https://github.com/jejjohnson/kernellib/commit/df9578f07d93f969d748777ba0ee9fa1f839f2c1))

## [0.0.10](https://github.com/jejjohnson/kernellib/compare/v0.0.9...v0.0.10) (2026-09-29)


### Features

* **kernels:** Derivative and DerivativeIndexed, derivative kernels as objects ([#66](https://github.com/jejjohnson/kernellib/issues/66)) ([97ef44f](https://github.com/jejjohnson/kernellib/commit/97ef44f634e140891b2d449ffa42e2934d88d042))
* **kernels:** kernels from functions of the inputs, FeatureKernel and Modulated ([#63](https://github.com/jejjohnson/kernellib/issues/63)) ([7ecd52f](https://github.com/jejjohnson/kernellib/commit/7ecd52f0984172fc2c79e9fc0c0e40b5cbae7b73))
* **kernels:** nystrom_kernel and Residual, approximations as kernels ([#64](https://github.com/jejjohnson/kernellib/issues/64)) ([2ebe5c0](https://github.com/jejjohnson/kernellib/commit/2ebe5c04293e6a85d73e2dccaabe97a3881ff4a3))
* **kernels:** transform methods, elwise and is_stationary ([#65](https://github.com/jejjohnson/kernellib/issues/65)) ([b6c45d1](https://github.com/jejjohnson/kernellib/commit/b6c45d12029d7e00f3710cb6a1eeff18dd6812a1))
* **operators:** keep diagonal and low-rank Gram structure in to_operator ([#61](https://github.com/jejjohnson/kernellib/issues/61)) ([9b558ad](https://github.com/jejjohnson/kernellib/commit/9b558ad822047807746cf101b6b097557402b187))

## [0.0.9](https://github.com/jejjohnson/kernellib/compare/v0.0.8...v0.0.9) (2026-09-29)


### Features

* **functional:** keep low-rank operators low-rank through center_kernel and HSIC/CKA ([#49](https://github.com/jejjohnson/kernellib/issues/49)) ([027f4de](https://github.com/jejjohnson/kernellib/commit/027f4de518f97bd3565b21af150691886376bcbc))
* **kernels:** closed-form spectral density for RationalQuadratic ([#50](https://github.com/jejjohnson/kernellib/issues/50)) ([e69f158](https://github.com/jejjohnson/kernellib/commit/e69f158d3802b94db75ffbc7e60e090eff7a682f))
* **kernels:** spectral densities and frequency samplers for Scaled and Sum ([#51](https://github.com/jejjohnson/kernellib/issues/51)) ([16167ed](https://github.com/jejjohnson/kernellib/commit/16167ed9f99b2878709b278acb279d12fdf2bee4))
* **regression:** report the CG iterations falkon_solve used, and make tol work ([#48](https://github.com/jejjohnson/kernellib/issues/48)) ([ea18b76](https://github.com/jejjohnson/kernellib/commit/ea18b769c792331a84421228bb90fac501ad19ed))
* **spectral:** leverage-score landmark selection for NystromFeatures ([#53](https://github.com/jejjohnson/kernellib/issues/53)) ([4e3eb44](https://github.com/jejjohnson/kernellib/commit/4e3eb44c6f6a8167dc7ec8136da5f18702f3af84))


### Bug Fixes

* **regression:** stream EigenPro's beta estimate in a lax.scan ([#47](https://github.com/jejjohnson/kernellib/issues/47)) ([6d9eabc](https://github.com/jejjohnson/kernellib/commit/6d9eabc5d84f9d6c102a1e2fca87f0f59db750e1))

## [0.0.8](https://github.com/jejjohnson/kernellib/compare/v0.0.7...v0.0.8) (2026-09-26)


### Features

* **decomposition:** kernel PCA, graph kernels, Laplacian and Schrödinger eigenmaps, LPP ([#43](https://github.com/jejjohnson/kernellib/issues/43)) ([b4078d5](https://github.com/jejjohnson/kernellib/commit/b4078d5b24a079864c3c055d24ed44e80122b2ed))

## [0.0.7](https://github.com/jejjohnson/kernellib/compare/v0.0.6...v0.0.7) (2026-09-26)


### Features

* phase 5 algorithms — heuristics, KRR, dependence measures, Falkon and EigenPro ([#30](https://github.com/jejjohnson/kernellib/issues/30)) ([9999b4d](https://github.com/jejjohnson/kernellib/commit/9999b4d479ba64ff983de8278e44ad6e785cd6d8))
* **sklearn:** opt-in scikit-learn adapters for estimators, feature maps, HSIC and MMD ([#31](https://github.com/jejjohnson/kernellib/issues/31)) ([4095ba5](https://github.com/jejjohnson/kernellib/commit/4095ba546d9d41d29410458969c325dac84f98ec))

## [0.0.6](https://github.com/jejjohnson/kernellib/compare/v0.0.5...v0.0.6) (2026-09-26)


### Features

* **spectral:** feature maps (RFF, ORF, FastFood, Nyström) and Laplace-eigenfunction features ([#28](https://github.com/jejjohnson/kernellib/issues/28)) ([d458da1](https://github.com/jejjohnson/kernellib/commit/d458da1e52a6878198f98cea9cd157c686b2c711))

## [0.0.5](https://github.com/jejjohnson/kernellib/compare/v0.0.4...v0.0.5) (2026-09-25)


### Features

* **spectral:** spectral densities, frequency samplers and RFF prior draws ([#22](https://github.com/jejjohnson/kernellib/issues/22)) ([d318219](https://github.com/jejjohnson/kernellib/commit/d3182199427cf216ab8af95ca60517ff5aa42468))

## [0.0.4](https://github.com/jejjohnson/kernellib/compare/v0.0.3...v0.0.4) (2026-09-25)


### Features

* **operators:** add FastFood random features ([#19](https://github.com/jejjohnson/kernellib/issues/19)) ([864f536](https://github.com/jejjohnson/kernellib/commit/864f536dbce7ed4480c2831da02d41fbecf8a53c))


### Bug Fixes

* **operators:** register lineax.diagonal; port gaussx kernel notebooks and guidance ([#18](https://github.com/jejjohnson/kernellib/issues/18)) ([0dca689](https://github.com/jejjohnson/kernellib/commit/0dca689bdca09fef28b94ed313595505b6493d89))

## [0.0.3](https://github.com/jejjohnson/kernellib/compare/v0.0.2...v0.0.3) (2026-09-25)


### Features

* **regression:** move Falkon, EigenPro and stable_rbf_kernel from gaussx ([#16](https://github.com/jejjohnson/kernellib/issues/16)) ([2864cac](https://github.com/jejjohnson/kernellib/commit/2864cac15211a04267ccab8a7fb252e0056d483b))

## [0.0.2](https://github.com/jejjohnson/kernellib/compare/v0.0.1...v0.0.2) (2026-09-25)


### Features

* **functional:** move kernel statistics from gaussx; add unbiased HSIC and CKA ([#12](https://github.com/jejjohnson/kernellib/issues/12)) ([99123b2](https://github.com/jejjohnson/kernellib/commit/99123b2fbe3ddcc36a58f55af3a3ae02f6306bf6))
* **functional:** port pure kernel functions from pyrox-gp ([#9](https://github.com/jejjohnson/kernellib/issues/9)) ([095c905](https://github.com/jejjohnson/kernellib/commit/095c905bdbd25f4940d68f21b8085002e3135ce2))
* **kernels:** kernel classes, composition, and the to_operator bridge ([#14](https://github.com/jejjohnson/kernellib/issues/14)) ([ba00616](https://github.com/jejjohnson/kernellib/commit/ba00616e17ad247bc5d81240db447da4c219b4b9))
* **operators:** move kernel operators from gaussx ([#11](https://github.com/jejjohnson/kernellib/issues/11)) ([1231826](https://github.com/jejjohnson/kernellib/commit/12318260c7dec6e9aac0278f12588097d4487c20))

## Changelog

## Changelog

All notable changes to this project will be documented in this file.

See [Conventional Commits](https://www.conventionalcommits.org/) for commit guidelines.

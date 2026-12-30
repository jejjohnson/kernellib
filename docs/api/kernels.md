# Kernels

Kernel objects: the abstract contract, concrete kernels, composition, and the
bridge to gaussx-compatible operators.

The contract has three levels. `AbstractKernel` produces a Gram matrix;
`AbstractPointwiseKernel` adds ``pairwise(x, y)``, which autodiff and the
matrix-free operators use; `AbstractStationaryKernel` is
``variance * shape(||(x - x') / lengthscale||²)`` with a closed-form Gram path.
Hyperparameters are plain array fields.

```python
import gaussx_linalg
import kernellib as kl

k = kl.RBF(lengthscale=0.5) + kl.White(1e-2)
K = kl.to_operator(k, X, noise=1e-2, implicit=True)
alpha = gaussx_linalg.solve(
    K, y, solver=gaussx_linalg.PreconditionedCGSolver(preconditioner_rank=100)
)
```

Kernels are equinox modules and `pairwise` is a scalar JAX function, so
kernel derivatives and hyperparameter gradients are compositions of
`jax.grad`, `jax.jacfwd` and `jax.vmap`; the
[Kernels and JAX](../kernels-and-jax/) tutorial shows each. Derivatives of
a fitted predictor or a vector field (gradient, Hessian, Laplacian,
divergence, curl) are the operators on the [Derivatives](derivatives.md)
page.

## Contract

::: kernellib.AbstractKernel

::: kernellib.AbstractPointwiseKernel

::: kernellib.AbstractStationaryKernel

## Stationary

::: kernellib.RBF

::: kernellib.Matern

::: kernellib.RationalQuadratic

::: kernellib.Periodic

::: kernellib.Cosine

::: kernellib.SpectralMixture

::: kernellib.White

::: kernellib.Constant

### Kernel means and initial errors

Bayesian quadrature (`integrix.expect.bayes_quad`) needs the kernel means $z_n = \int k(x, x_n) \mathrm{d}\Pi(x)$ and the initial error $\iint k(x, x') \mathrm{d}\Pi(x) \mathrm{d}\Pi(x')$ of a probability measure $\Pi$. Two kernels supply them in closed form, as methods on plain arrays that integrix looks up by name; kernellib imports nothing for them, and a kernel without a method is integrated numerically in integrix.

| Kernel | Gaussian $\mathcal{N}(\mu, \Sigma)$ | Uniform on a box $[l, u]$ |
|---|---|---|
| `RBF` (isotropic or ARD) | `gaussian_kernel_mean`, `gaussian_initial_error`, any dimension | `box_kernel_mean`, `box_initial_error`, any dimension |
| `Matern`, $\nu \in \{1/2, 3/2, 5/2\}$ | none | `box_kernel_mean`, `box_initial_error`, one dimension only |

The box measure has unit mass, so its kernel means are averages, not volumes. The RBF forms factor over dimensions on a box and use $\det(I + D^{-1} \Sigma)$ with $D = \mathrm{diag}(\ell^2)$ for a Gaussian. Matérn's box forms are an exponential times a polynomial on an interval; in more dimensions the kernel is not a product over dimensions, so the methods raise `NotImplementedError` and integrix falls back to its numerical rule.

### Averages at an uncertain input

A float that drifts under the ice reports a place with an error, $x \sim \mathcal{N}(\mu, \Sigma)$. A GP needs three averages there, and so does the Bayesian GP-LVM, where the inputs are hidden:

| Method | Average | Shape |
|---|---|---|
| `psi0(state)` | $\mathbb{E}[k(x, x)]$ | scalar |
| `psi1(state, Z)` | $\mathbb{E}[k(x, z_m)]$ | `(M,)` |
| `psi2(state, Z)` | $\mathbb{E}[k(z_m, x)\, k(x, z_{m'})]$ | `(M, M)` |

`RBF`, `Linear` and `Constant` have them in closed form, in any number of dimensions. `state` is anything with a `mean` and a `cov` operator, such as `gaussx_infer.GaussianState`. `integrix.expect.compute_psi_statistics` finds the methods by name, and integrates the other kernels numerically.

## Inner product

::: kernellib.Linear

::: kernellib.SphericalLinear

::: kernellib.Polynomial

::: kernellib.Tanh

!!! warning "Tanh is not positive semidefinite in general"
    `is_psd` is `False`: `to_operator` warns and tags the operator symmetric
    only. Add a ridge larger than $-\lambda_{\min}(K)$ before a Cholesky-type
    solve (`KRR` with a large enough `regularization` does this).

References: Smola, Ovari & Williamson (2001), *Regularization with dot-product
kernels* (positive-definite dot-product kernels need non-negative Taylor
coefficients, which `tanh` lacks); Lin & Lin (2003), *A study on sigmoid
kernels for SVM and the training of non-PSD kernels by SMO-type methods*.

### Paper and scikit-learn parameter mapping

Johnson, Laparra, Pérez-Suay, Mahecha & Camps-Valls (2020), *Kernel methods and their
derivatives*, PLOS ONE 15(10): e0235885 ([arXiv:2007.14706](https://arxiv.org/abs/2007.14706)),
write the kernels in the parameterisation on the left.

| Paper (Table 1) | kernellib | Notes |
|---|---|---|
| Linear $x^\top y$ | `Linear(variance=1, bias=0)` | kernellib: $\sigma^2 x^\top y + b$ |
| Poly $(\gamma x^\top y + c_0)^p$ | `Polynomial(variance=γ**p, bias=c0/γ, degree=p)` | exact for $\gamma > 0$ |
| RBF $\exp(-\gamma\lVert x - y\rVert^2)$ | `RBF(lengthscale=1/sqrt(2γ), variance=1)` | $\gamma = 1/(2\ell^2)$ |
| Tanh $\tanh(\gamma x^\top y + c_0)$ | `Tanh(variance=1, scale=γ, bias=c0)` | scikit-learn `"sigmoid"` |
| ARD $\nu^2 e^{-\frac12\sum_d (h^d/\lambda_d)^2}$ | `RBF(lengthscale=λ, variance=ν²)` | $h = x - y$ |

### Kernel derivative tables

Derivatives of $k(x, y)$ with respect to the first argument, with
$u = \gamma x^\top y + c_0$, $h = x - y$ and $j \ne k$. Every entry is
pinned against `jax.grad` / `jax.hessian` of `pairwise` in
`tests/test_kernel_derivative_tables.py`.

| Kernel | $\partial k/\partial x^j$ | $\partial^2k/\partial (x^j)^2$ | $\partial^2k/\partial x^j\partial x^k$ |
|---|---|---|---|
| Linear | $\sigma^2 y^j$ | $0$ | $0$ |
| Poly $(\gamma x^\top y + c_0)^p$ | $\gamma p\,y^j u^{p-1}$ | $p(p-1)(\gamma y^j)^2u^{p-2}$ | $p(p-1)\gamma^2y^jy^ku^{p-2}$ |
| RBF $e^{-\gamma\lVert h\rVert^2}$ | $-2\gamma h^j k$ | $2\gamma(2\gamma (h^j)^2 - 1)k$ | $4\gamma^2h^jh^kk$ |
| Tanh $\tanh u$ | $\gamma y^j\operatorname{sech}^2u$ | $-2(\gamma y^j)^2\operatorname{sech}^2(u)\,k$ | $-2\gamma^2y^jy^k\operatorname{sech}^2(u)\,k$ |
| ARD | $-\dfrac{h^j}{\lambda_j^2}k$ | $\Big(\dfrac{(h^j)^2}{\lambda_j^4} - \dfrac1{\lambda_j^2}\Big)k$ | $\dfrac{h^j}{\lambda_j^2}\dfrac{h^k}{\lambda_k^2}k$ |

!!! note "Errata in the paper's ARD row"
    The ARD entries above are the corrected ones. Table 1 of the paper prints
    $+(h^j/\lambda_j^2)\,k$ (sign error) and Table 2 prints
    $(1/\lambda_j^2 + (h^j/\lambda_j^2)^2)\,k$ (sign of the $1/\lambda_j^2$
    term). Both disagree with autodiff and with the paper's own RBF row
    ($\gamma = 1/(2\lambda^2)$ gives $(h^2/\lambda^4 - 1/\lambda^2)k$). Checked
    against the arXiv e-print LaTeX (2020-10-06); confirm against the version
    of record before citing the errata publicly. The tests assert the corrected
    forms and that the printed ones fail.

## Labels

`Index` is the covariance between fields, looked up by the integer label in one
column: field `p` of reading `n`. Multiplied by a kernel of the other columns it
gives the covariance of several fields that are read at different places, the
intrinsic coregionalisation model (Bonilla, Chai & Williams, 2008).

::: kernellib.Index

## Distance-induced

`Distance` turns HSIC and MMD into the distance-based statistics of Székely
et al.; see [Dependence](dependence.md#distance-based-statistics).

::: kernellib.Distance

## Composition

Besides the constructors below, every kernel has shorthand methods returning
them: `k.stretch(c)` (`Warped` with `Stretch`), `k.shift(c)` (`Shift`; a
no-op for stationary kernels), `k.transform(w)` (`Warped`), `k.select(dims)`
(`ActiveDims`) and `k.periodic(p)` (`Periodised`). `k.elwise(X1, X2)`
evaluates the kernel on paired rows, and `k.is_stationary` reports
stationarity for composites too.

| mlkernels | kernellib |
|---|---|
| `EQ()`, `Matern12/32/52()`, `RQ(a)` | `RBF()`, `Matern(nu=0.5/1.5/2.5)`, `RationalQuadratic(alpha=a)` |
| `Delta()`, `Linear()` | `White()`, `Linear()` |
| `k.stretch(c)`, `k.shift(c)`, `k.select(d)`, `k.transform(f)`, `k.periodic(p)` | the same methods |
| `k.elwise(x, y)`, `k.stationary` | `k.elwise(X1, X2)`, `k.is_stationary` |
| `TensorProductKernel(f)`, `f * k` | `FeatureKernel(f)`, `Modulated(k, f)` |
| `SubspaceKernel`, `PosteriorKernel` (noise-free) | `nystrom_kernel(k, Z)`, `Residual(k, approx)` |

::: kernellib.Sum

::: kernellib.Product

::: kernellib.Scaled

::: kernellib.ActiveDims

::: kernellib.Warped

::: kernellib.Stretch

::: kernellib.Shift

::: kernellib.Periodised

## Additive kernels

`Additive` sums every product of up to $R$ of the $D$ one-input kernels, in
$O(DR)$ products by the Newton-Girard recursion in place of
$\sum_{r \le R} \binom{D}{r}$ (Duvenaud, Nickisch & Rasmussen, 2011). With one
`Orthogonal` kernel per input the terms can't trade a constant between them (Lu,
Boukouvalas & Hensman, 2022), so `kernel.component((0, 2))` is what inputs 0 and 2
do together, and `sobol_shares` says how much of the variance that is.

| Density | Kernels | Averages |
|---|---|---|
| `GaussianDensity(mean, scale)` | `RBF` | closed form |
| `EmpiricalDensity(points, weights)` | any one-input pointwise kernel | sums over the points |

::: kernellib.Additive

::: kernellib.Orthogonal

::: kernellib.GaussianDensity

::: kernellib.EmpiricalDensity

::: kernellib.sobol_shares

## Feature kernels and modulation

`FeatureKernel(phi)` is the inner product of features, rank `R` and kept
low-rank by `to_operator`; with a fitted feature map it is that map's kernel
approximation as a kernel. `Modulated(k, a)` scales a kernel by an
input-dependent amplitude. `ChangePoints(kernels, locations, width, dim)` goes
smoothly from one kernel to the next along one input column, such as from the
mixed layer to the deep ocean along depth; it is a sum of `Modulated` kernels.

::: kernellib.FeatureKernel

::: kernellib.Modulated

::: kernellib.ChangePoints

## Approximations as kernels

`nystrom_kernel(k, Z)` is the Nyström kernel $k(x, Z) K_{ZZ}^{-1} k(Z, x')$
as a (low-rank) kernel, and `Residual(k, approx)` what an approximation
misses; with a Nyström approximation that is the GP covariance given the
values at the landmarks.

::: kernellib.nystrom_kernel

::: kernellib.Residual

## Derivative kernels

Covariances of a GP's partial derivatives, as kernels.
`Derivative(k, dx=i, dy=j)` is $\partial_{x_i}\partial_{x'_j} k$;
`DerivativeIndexed(k)` takes rows `[x, i]` (`i = -1` for a value,
`i = d` for $\partial_d f$) and gives the joint covariance of any mix of
value and gradient observations, which `derivative_inputs` builds.

```python
Xa = kl.derivative_inputs(X)  # values, then every partial
K = kl.to_operator(kl.DerivativeIndexed(kl.RBF()), Xa, noise=1e-4)
alpha = gaussx_linalg.solve(K, jnp.concatenate([y, dy.T.ravel()]))
```

When every point has the same rows (all partials, with or without the value),
`kernel.gram_blocks(X1, X2)` gives the same matrix from one pass per pair of
points: the $(D+1)^2$ entries of a block share their work, where the Gram of the
rows computes each entry from the start.

::: kernellib.Derivative

::: kernellib.DerivativeIndexed

::: kernellib.derivative_inputs

## Bridge to gaussx

::: kernellib.to_operator

::: kernellib.to_cross_operator

## Bridge to functax

`to_functax_kernel(kernel)` hands any kernel to functax's kernel interpolation schemes, `functax.interp.RBF` and `functax.interp.Kriging`, which take a callable `k(targets, sources)` returning the `(M, N)` cross-kernel. functax sits below kernellib and never imports it, so the adapter lives here.

```python
from functax.geometry import Points
from functax.interp import RBF

k = kl.to_functax_kernel(kl.RBF(lengthscale=0.3))
plan = RBF(k).plan(Points(X), Points(X_star))  # (M, N) read-out
f_star = plan(y)
```

::: kernellib.to_functax_kernel

# Operators

Kernel linear operators, moved from gaussx. Each is a
`lineax.AbstractLinearOperator` with lineax's structural predicates registered
(including `lineax.diagonal`, which gaussx's partial-Cholesky preconditioner
reads), so it works with `gaussx_linalg.solve`, `gaussx_linalg.logdet` and every gaussx
solver strategy.

Most code should not build these directly: `to_operator(kernel, X, ...)` and
`to_cross_operator(kernel, X1, X2, ...)` turn a kernel object into the right
operator and set its tags. See the
[matrix-free GP example](../matrix-free-gp/) for an end-to-end walkthrough.

## Choosing between the four kernel operators

All four are **matrix-free and scan-based**: none of them ever materializes
its kernel block. The word *implicit* in two of the names is therefore not the
distinction it appears to be. What separates them is the **shape contract**,
whether a **noise term is fused in**, and the **scan granularity**:

| | `KernelOperator` | `ImplicitKernelOperator` | `ImplicitCrossKernelOperator` | `GramOperator` |
|---|---|---|---|---|
| **Shape** | Rectangular $(N, M)$ | Square $(N, N)$ | Rectangular $(N, M)$ | Square $(N, N)$ |
| **Points** | `X1`, `X2` (independent) | `X` (one set) | `X_data`, `X_inducing` | `X` (one set) |
| **Noise term** | — | **fused** `+ noise_var * I` | — | **apart**, as a second operator |
| **Missing rows** | — | — | — | `mask=` |
| **Scan step** | one row of `X1` | one row of `X` | `batch_size` rows (default 1024) | `block_size` rows (default 256) |
| **Peak memory/step** | $O(M)$ | $O(N)$ | $O(\texttt{batch\_size} \times M)$ | $O(\texttt{block\_size} \times N)$ |
| **Kernel** | `k(params, x, x')` (required) | `k(x, x')` or `k(params, x, x')` | `k(x, z)` or `k(params, x, z)` | any kernel object, Gram-only too |
| **Gradient** | `jax.custom_jvp` | `jax.custom_jvp` with `params=` | `jax.custom_jvp` with `params=` | each row recomputed (`jax.checkpoint`) |
| **Built by** | — | `to_operator(..., implicit=True)` | `to_cross_operator(..., implicit=True)` | `gram_plus_diagonal(kernel, X, d)` |

!!! warning "The custom JVP follows `params`, not the class"
    `KernelOperator` takes `params` as a required argument, so its matvec
    always runs under a `jax.custom_jvp` that differentiates the kernel
    without materializing Jacobians. The two `Implicit*` operators default to
    `params=None`, and in that mode `mv` runs the ordinary scan with no custom
    rule: autodiff falls back to differentiating straight through the scan.
    Pass a `params` pytree (and use the `k(params, x, x')` signature) if you
    differentiate with respect to hyperparameters and want the efficient
    path. `to_operator` and `to_cross_operator` always do this for you: they
    split a kernel's arrays out as `params`.

!!! note "Tags are claims, not inferences"
    An operator does not work out for itself that a kernel is symmetric or
    positive semidefinite. `to_operator` tags its result symmetric and PSD. If
    you build an `ImplicitKernelOperator` from a callable, pass
    `tags=frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})`
    yourself, or gaussx cannot pick its symmetric / PSD fast paths.

Practical guidance:

- Building a **training covariance** you will pass to CG, preconditioned CG
  or BBMM? Use `to_operator(kernel, X, noise=..., implicit=True)`, which
  returns an `ImplicitKernelOperator`. The fused noise term means $K$ and
  $\sigma^2 I$ never exist as separate operators. The noise must be a
  concrete value on this path; use `implicit=False` to trace or
  differentiate it.
- Is the noise **learned**, or different for each reading, or do some readings
  not exist? Use `gram_plus_diagonal(kernel, X, d, mask=...)`. It keeps $K$ and
  $\mathrm{diag}(d)$ apart, so $d$ can be traced and gaussx's preconditioners can
  read it from the system.
- Need a **general kernel block** between two point sets from a raw callable?
  `KernelOperator`.
- Need a **data-inducing block** and want to trade peak memory for throughput?
  `to_cross_operator(kernel, X, Z, implicit=True, batch_size=...)`, which
  returns an `ImplicitCrossKernelOperator`. Tune `batch_size`.

!!! note "Naming rule for future kernel operators"
    Every kernel operator here is matrix-free, so *implicit*, *lazy*, and
    *matrix-free* carry no information in a class name, and neither would
    *scan*, since all three scan. Name a new kernel operator after the part of
    its **contract** that differs: what shape it produces, what it fuses in,
    or what point sets it relates. The existing `Implicit*` names predate this
    rule and are kept for compatibility; see
    [gaussx#135](https://github.com/jejjohnson/gaussx/issues/135) for the
    rename discussion that began before the move.

::: kernellib.KernelOperator

::: kernellib.ImplicitKernelOperator

::: kernellib.ImplicitCrossKernelOperator

::: kernellib.GramOperator

::: kernellib.gram_plus_diagonal

::: kernellib.weighted_cross

::: kernellib.implicit_cross_kernel

::: kernellib.batched_kernel_matvec

::: kernellib.batched_kernel_rmatvec

## Structured Gram operators

With the default `structure="auto"`, `to_operator` keeps the structure a
kernel's Gram matrix already has instead of materialising it:

| Kernel | `to_operator(kernel, X, noise=σ²)` |
|---|---|
| `White` | diagonal (`lineax.DiagonalLinearOperator`, PSD-tagged) |
| `Constant`, `Linear` | `gaussx_linalg.LowRankUpdate`, rank 1 / `D + 1`, on a diagonal base |
| `Sum`, `Scaled`, `ActiveDims`, `Warped` of the above | one `LowRankUpdate`: factors concatenated, diagonals added |
| anything with a dense part (`RBF`, `Product`, ...) | dense `MatrixLinearOperator`, as before |

`gaussx_linalg.solve` and `gaussx_linalg.logdet` then use the Woodbury identity and the
matrix-determinant lemma, ``O(N R^2)`` instead of ``O(N^3)``, so a Bayesian
linear model `kl.Linear() + kl.White(0.1)` on a million points never forms an
``N x N`` matrix. Pass `structure="dense"` for the old dense operator.

```python
op = kl.to_operator(
    kl.Linear(bias=1.0) + kl.White(0.1), X
)  # gaussx_linalg.LowRankUpdate
alpha = gaussx_linalg.solve(op, y)  # Woodbury
```

A pure low-rank Gram (no `White`, no `noise`) is singular for rank below
``N``: add noise before solving. `White` is taken as observation noise,
``σ² I``, which differs from its dense Gram only when `X` repeats a row.

## Low-rank approximations

Nyström ($K \approx K_{nm} K_{mm}^{-1} K_{mn}$), random-Fourier-feature and
FastFood approximations, returned as `gaussx_linalg.LowRankUpdate` so solves and
log-determinants go through Woodbury automatically. See the
[kernel approximations example](../kernel-approximations/).

::: kernellib.nystrom_operator

::: kernellib.rff_operator

### FastFood

FastFood (Le, Sarlós & Smola, 2013) produces RBF random features from
structured frequencies $V = \frac{1}{\ell\sqrt{d}} S H G \Pi H B$, applied with
a fast Walsh-Hadamard transform: $O(D)$ storage and $O(D \log d)$ time per
input instead of RFF's $O(Dd)$ for both.

| | RFF | FastFood |
|---|---|---|
| Storage | $O(Dd)$ | $O(D)$ |
| Feature map, per input | $O(Dd)$ | $O(D \log d)$ |
| Feature columns per frequency | 1 (random phase) | 2 (cosine and sine) |
| Kernels | any stationary kernel, given its spectral samples | RBF |

```python
import kernellib as kl

params = kl.fastfood_params(d=X.shape[1], n_components=2048, lengthscale=1.2, key=key)
Phi = kl.fastfood_features(X, params)  # (N, 4096)
K_op = kl.fastfood_operator(X, params)  # LowRankUpdate, K ≈ Phi Phi^T
```

::: kernellib.fastfood_params

::: kernellib.FastFoodParams

::: kernellib.fastfood_features

::: kernellib.fastfood_operator

::: kernellib.fastfood_frequencies

`hadamard_transform` is implemented in gaussx (`gaussx_sketch.hadamard_transform`,
which its SRHT sketch also uses) and re-exported here unchanged.

::: kernellib.hadamard_transform

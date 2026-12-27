# Geo

Kernels and tools for data on the Earth. Geographic inputs are ``(N, 2)``
arrays of ``(lon, lat)``, longitude first, in degrees by default
(``degrees=False`` for radians). Distances come back in units of ``radius``:
``radius=1.0`` gives the great-circle angle in radians and
``radius=EARTH_RADIUS_KM`` kilometres.

See also the [Kernels on the Earth guide](../geo/), which says which
distance and kernel to choose, and the
[Kernels on the Earth notebook](../geo-kernels/), which works through every
section of this page with physical units and figures.

!!! note "Positive-definiteness on the sphere"
    Feeding great-circle distance into an RBF kernel, or a Matérn with
    $\nu > \tfrac12$, does **not** give a positive-definite kernel on the sphere
    (Gneiting 2013). Use a Euclidean kernel of the **chordal** distance, or a
    kernel proven valid on great-circle distance.

## Distances

```python
import kernellib as kl

d_km = kl.functional.great_circle_distance(X1, X2, radius=kl.EARTH_RADIUS_KM)
c_km = kl.functional.chordal_distance(X1, X2, radius=kl.EARTH_RADIUS_KM)
U = kl.functional.lonlat_to_unit(X)  # (N, 3) unit vectors
```

The chordal distance $2R\sin(\theta/2)$ is a monotone function of the
great-circle angle $\theta$, so both order neighbours identically; any
Euclidean kernel of the chordal distance is positive definite on the sphere.

::: kernellib.EARTH_RADIUS_KM

::: kernellib.functional.great_circle_distance

::: kernellib.functional.chordal_distance

::: kernellib.functional.lonlat_to_unit

## Kernels on the sphere

`Chordal` maps each ``(lon, lat)`` point to $R\,u(x) \in \mathbb{R}^3$ and
applies any Euclidean kernel there, so the usual RBF, Matérn, rational
quadratic, sums and products all work on global data:

```python
k = kl.Chordal(kl.Matern(nu=1.5, lengthscale=500.0), radius=kl.EARTH_RADIUS_KM)
K = k(X, X)  # (N, N), positive definite
```

It is positive definite whenever the base kernel is: for points $x_i$, the
Gram $[k(x_i, x_j)]$ equals the base kernel's Gram on the points
$R\,u(x_i) \in \mathbb{R}^3$, which is positive semidefinite. A stationary
base kernel sees the chordal distance $2R\sin(\theta/2) \approx R\theta$, so
its lengthscale is in the units of ``radius`` at local scales. The smoothness
of the base kernel carries over to the sphere.

Random-feature maps take the 3-D points; `NystromFeatures` accepts the
`Chordal` kernel directly:

```python
U = k.to_cartesian(X)
rff = kl.RandomFourierFeatures(512, key).fit(k.kernel, U)
Phi = rff(U)  # Phi @ Phi.T ≈ k(X, X)
```

For ``(lon, lat, t)`` inputs, multiply by a kernel in time:
``kl.Product(kl.ActiveDims(k, dims=(0, 1)), kl.ActiveDims(kl.Matern(...), dims=(2,)))``.

::: kernellib.Chordal

## Great-circle kernels

Kernels of the great-circle angle $\theta \in [0, \pi]$ that are proven
positive definite on the sphere: $k(x, x') = \sigma^2\,\psi(\theta / c)$ with
$c = \ell / R$, so ``lengthscale`` is in the units of ``radius`` (kilometres
with ``radius=kl.EARTH_RADIUS_KM``) and ranges mean what they mean in
geostatistics. The families and constraints are those of Gneiting (2013),
Table 1; the constraints are checked at construction ($c \le \pi$ only when
``lengthscale`` is concrete, not under ``jit``). The last three are compactly
supported: exactly zero for $\theta \ge c$, which gives sparse Grams and
tapers.

```python
k = kl.GreatCircleWendland(lengthscale=1500.0, radius=kl.EARTH_RADIUS_KM)
K = k(X, X)  # X: (N, 2) lon/lat in degrees
```

| Kernel | $\psi(t)$, $t = \theta / c$ | Constraints |
|---|---|---|
| `GreatCircleExponential` | $e^{-t}$ | $c > 0$ |
| `GreatCirclePoweredExponential` | $e^{-t^\alpha}$ | $c > 0$, $\alpha \in (0, 1]$ |
| `GreatCircleCauchy` | $(1 + t^\alpha)^{-\tau/\alpha}$ | $c > 0$, $\alpha \in (0, 1]$, $\tau > 0$ |
| `GreatCircleSpherical` | $(1 + t/2)(1 - t)_+^2$ | $c \in (0, \pi]$ |
| `GreatCircleAskey` | $(1 - t)_+^\tau$ | $c \in (0, \pi]$, $\tau \ge 2$ |
| `GreatCircleWendland(order=2)` | $(1 + \tau t)(1 - t)_+^\tau$ | $c \in (0, \pi]$, $\tau \ge 4$ |
| `GreatCircleWendland(order=4)` | $(1 + \tau t + (\tau^2 - 1)t^2/3)(1 - t)_+^\tau$ | $c \in (0, \pi]$, $\tau \ge 6$ |

**Why not RBF on great-circle distance?** A kernel that is positive definite
on $\mathbb{R}^3$ stays so on the sphere when fed the *chordal* distance, but
not when fed the great-circle distance: $\theta$ is not a Euclidean distance.
For $\psi(\theta)$ to be positive definite on $S^2$, its Legendre coefficients
must all be non-negative, and for the Gaussian $e^{-\theta^2 / 2c^2}$ and the
Matérn with $\nu > \tfrac12$ some are negative (Gneiting 2013; Huang, Zhang &
Robeson 2011). The failure is not academic: on 100 Fibonacci points the Gram of
$e^{-\theta^2/2}$ ($c = 1$ rad) has an eigenvalue of about $-4 \times 10^{-3}$,
so a GP with it can report negative variances. Use one of the kernels above, or
a Euclidean kernel of the chordal distance.

::: kernellib.AbstractGreatCircleKernel

::: kernellib.GreatCircleExponential

::: kernellib.GreatCirclePoweredExponential

::: kernellib.GreatCircleCauchy

::: kernellib.GreatCircleSpherical

::: kernellib.GreatCircleAskey

::: kernellib.GreatCircleWendland

## Neighbours and bandwidths on the sphere

`nearest_neighbors`, `radius_neighbors`, `knn_graph`, `radius_graph` and
`estimate_lengthscale` take `metric="great_circle"` or `"chordal"` for
`(lon, lat)` inputs, with `radius` (the sphere's; `sphere_radius` in the two
radius-search functions, whose `radius` is the search radius) and `degrees`.
Distances, heat-kernel bandwidths and lengthscales then come back in units of
the sphere radius, km with `EARTH_RADIUS_KM`.

```python
import kernellib as kl

R = kl.EARTH_RADIUS_KM
knn = kl.nearest_neighbors(X, 10, metric="great_circle", radius=R)  # km
near = kl.radius_neighbors(
    X, 250.0, max_neighbors=64, metric="great_circle", sphere_radius=R
)
graph = kl.knn_graph(X, 10, weighting="heat", metric="great_circle", radius=R)
ell = kl.estimate_lengthscale(X, "median", metric="great_circle", radius=R)
```

The search needs no new code: the chordal distance $2R\sin(\theta/2)$ is
monotone in the great-circle angle $\theta$, so a Euclidean search on the 3-D
unit vectors (any backend) returns exactly the great-circle neighbours, with
no dateline or pole artefacts. The distances of the neighbours found are then
recomputed in the chosen metric.

## Geostatistics models

The standard covariance models of gstools, scikit-gstat and R's gstat, as
stationary kernels $k(x, x') = \sigma^2 \psi(r)$ with
$r = \|(x - x')/\ell\|$. For the compact models $\ell$ is the **range**:
$\psi = 0$ for $r \ge 1$, so their Gram matrices are sparse. The models valid
only for $d \le 3$ raise on wider inputs. None registers a spectral density,
so random Fourier features do not apply to them.

| Model | $\psi(r)$ | Valid $d$ | Smoothness at 0 | Compact? |
|---|---|---|---|---|
| `Spherical` | $1 - \tfrac32 r + \tfrac12 r^3$ | $\le 3$ | $C^0$ | yes |
| `Cubic` | $1 - 7r^2 + \tfrac{35}{4}r^3 - \tfrac72 r^5 + \tfrac34 r^7$ | $\le 3$ | $C^2$ | yes |
| `Pentaspherical` | $1 - \tfrac{15}{8} r + \tfrac54 r^3 - \tfrac38 r^5$ | $\le 3$ | $C^0$ | yes |
| `HoleEffect` | $\sin(r)/r$ | $\le 3$ | $C^\infty$ | no |
| `Stable` | $\exp(-r^\alpha)$, $0 < \alpha \le 2$ | all | $C^0$ ($C^\infty$ at $\alpha = 2$) | no |
| `GeneralizedCauchy` | $(1 + r^\alpha)^{-\beta/\alpha}$, $0 < \alpha \le 2$, $\beta > 0$ | all | $C^0$ ($C^\infty$ at $\alpha = 2$) | no |
| `Wendland` (`order=2`) | $(1 - r)_+^4 (4r + 1)$ | $\le 3$ | $C^2$ | yes |
| `Wendland` (`order=4`) | $(1 - r)_+^6 (35r^2 + 18r + 3)/3$ | $\le 3$ | $C^4$ | yes |

`Stable(alpha=2)` is `RBF` with lengthscale $\ell/\sqrt2$, `Stable(alpha=1)`
is `Matern(nu=0.5)`, and `GeneralizedCauchy(alpha=2, beta=b)` is
`RationalQuadratic` with `alpha=b/2` and lengthscale $\ell/\sqrt b$.

::: kernellib.Spherical

::: kernellib.Cubic

::: kernellib.Pentaspherical

::: kernellib.HoleEffect

::: kernellib.Stable

::: kernellib.GeneralizedCauchy

::: kernellib.Wendland

::: kernellib.functional.spherical_kernel

::: kernellib.functional.cubic_kernel

::: kernellib.functional.pentaspherical_kernel

::: kernellib.functional.hole_effect_kernel

::: kernellib.functional.stable_kernel

::: kernellib.functional.generalized_cauchy_kernel

::: kernellib.functional.wendland_kernel

## Rivers and other tree networks

Data on a river network, or any rooted tree (drainage, sewer, feeder, airway
or dendrite networks), needs covariances on the path distance along the
network rather than straight-line distance. `TailUp` and `TailDown`, with
`RootedTree` and `TreeSites`, are on the [Graphs](graph.md#rooted-trees)
page.

## Anisotropy

`LinearTransform` evaluates a stationary kernel on a linearly mapped lag,
$k(x, x') = k_0(A(x - x'))$. `GeometricAnisotropy` builds $A$ from rotation
angles and minor/major axis ratios, $A = \operatorname{diag}(1, 1/a_1, \ldots)\,R^\top$:
the correlation contours become an ellipse (2-D) or ellipsoid (3-D) whose
major axis, at angle $\alpha$ counter-clockwise from the x-axis, carries the
base kernel's lengthscale $\ell$, and whose minor axes carry $a_i \ell$.
Unlike an ARD lengthscale, the axes need not be the coordinate axes. In 3-D
$R = R_z(\alpha) R_y(\beta) R_x(\gamma)$ (yaw, pitch, roll).

Both keep the spectral side in closed form,
$S_A(\omega) = |\det A|^{-1} S_0(A^{-\top}\omega)$, with frequencies
$\omega = A^\top \omega_0$, so `RandomFourierFeatures` and the RFF prior
paths accept them. `OrthogonalRandomFeatures` and `FastFoodFeatures` need an
isotropic density and refuse them.

```python
import jax.numpy as jnp
import kernellib as kl

# range 10 along a valley at 30°, 2.5 across it
k = kl.GeometricAnisotropy.from_angles(
    kl.Matern(nu=1.5, lengthscale=10.0), 30.0, 0.25, degrees=True
)
```

::: kernellib.LinearTransform

::: kernellib.GeometricAnisotropy

## Latitude-dependent kernels

Global fields are rarely isotropic: variance and correlation change with
latitude. Two constructions give valid covariances that do. Both take a base
kernel on ``(lon, lat)`` inputs that is valid on the sphere (`Chordal`,
`SphereMatern`).

**Amplitude modulation.** `LatitudeScaled` multiplies by a function of
latitude,

$$
k(x, y) = s(\phi_x)\,s(\phi_y)\,k_0(x, y),
$$

which is positive definite for every real $s$, since
$v^\top D K_0 D v = (Dv)^\top K_0 (Dv) \ge 0$ with
$D = \operatorname{diag}(s(\phi_i))$. It rescales the variance and keeps the
correlation.

**Axially symmetric (Jun & Stein 2008).** `JunStein` applies a
latitude-dependent first-order operator to an isotropic process
$Z_0 \sim \mathcal{GP}(0, k_0)$,

$$
Z(x) = a(\phi)\,\partial_\phi Z_0 + b(\phi)\,\partial_\lambda Z_0 + c(\phi)\,Z_0,
$$

$$
\operatorname{Cov}(Z(x), Z(y)) = \sum_{p, q \in \{\phi, \lambda, 1\}}
\alpha_p(\phi_x)\,\alpha_q(\phi_y)\,\partial_p^{(x)}\partial_q^{(y)} k_0(x, y),
\qquad (\alpha_\phi, \alpha_\lambda, \alpha_1) = (a, b, c),
$$

with $\lambda$ the longitude and $\phi$ the latitude, in radians. The
covariance depends on $\phi_x$, $\phi_y$ and $\lambda_x - \lambda_y$ only, so
it is invariant to rotating all longitudes by the same angle. It is a linear
operator applied to a Gaussian process, hence positive semi-definite, provided
$k_0$ is twice differentiable at the origin: `Chordal(Matern(nu >= 1.5))`,
`Chordal(RBF)` or `SphereMatern(nu > 1)`. Exponential, $\nu \le 1$ and
great-circle base kernels are rejected with a `ValueError`. The derivatives are
exact autodiff of ``kernel.pairwise``; the Gram costs $O(N^2)$ small Hessians.

At the poles $\partial_\phi$ has a direction that depends on $\lambda$, so
$Z$ is continuous there only if $a(\pm\pi/2) = 0$; $\partial_\lambda Z_0$
vanishes at the poles already. `LegendreLatitudeFn(weights, cos_factor=True)`
is $\cos\phi \sum_j w_j P_j(\sin\phi)$, which vanishes at the poles.

```python
import jax.numpy as jnp
import kernellib as kl

base = kl.Chordal(kl.Matern(nu=2.5, lengthscale=0.4))  # Chordal(RBF) also works
s = kl.LegendreLatitudeFn(jnp.array([1.0, -0.3, 0.2]))  # s(phi), phi in radians
k_amp = kl.LatitudeScaled(base, s)
k_axial = kl.JunStein(
    base,
    a=kl.LegendreLatitudeFn(jnp.array([0.3]), cos_factor=True),
    b=kl.LegendreLatitudeFn(jnp.array([0.2]), cos_factor=True),
    c=kl.LegendreLatitudeFn(jnp.array([1.0, 0.4])),
)
K = k_axial(X, X)  # (N, N), X is (N, 2) lon/lat in degrees
```

References: Jun & Stein (2008), *Nonstationary covariance models for global
data*, Ann. Appl. Stat. 2(4); Stein (2005), *J. Amer. Statist. Assoc.* 100;
Porcu, Alegria & Furrer (2018), *Int. Stat. Rev.* 86.

::: kernellib.LatitudeScaled

::: kernellib.JunStein

::: kernellib.LegendreLatitudeFn

## Variograms

The empirical semivariogram $\hat\gamma(h)$ is the first step of a
geostatistics workflow: it shows the nugget, sill and range of a field, and
fitting a stationary kernel to it gives a cheap initialiser for GP
hyperparameters. `empirical_variogram` bins the pairs by Euclidean or
great-circle distance (Matheron's or the robust Cressie–Hawkins estimator),
streaming row blocks so memory stays $O(\text{batch}\cdot N)$;
`fit_variogram` fits $\gamma(h) = \tau^2 + \sigma^2 - k(h)$ by weighted least
squares.

```python
import kernellib as kl

v = kl.empirical_variogram(X, y, bins=20, estimator="cressie")
kernel, nugget = kl.fit_variogram(v, kl.Matern(nu=1.5))

# (lon, lat) data: bin by great-circle distance in kilometres
v_km = kl.empirical_variogram(
    X_lonlat, y, metric="great_circle", radius=kl.EARTH_RADIUS_KM
)
```

::: kernellib.Variogram

::: kernellib.empirical_variogram

::: kernellib.fit_variogram

## Spherical-harmonic spectra

An isotropic kernel on $\mathbb{R}^3$ restricted to a sphere of radius $R$ is
zonal, $\kappa(t) = k(Ru, Rv)$ with $t = u \cdot v$, so the Funk–Hecke theorem
gives it one spectral coefficient per spherical-harmonic degree. Two
conventions are available:

- ``convention="funk_hecke"`` (default, as in pyrox-gp):
  $a_l = 2\pi \int_{-1}^{1} \kappa(t) P_l(t)\, dt$, the eigenvalue on each
  degree-$l$ harmonic, with $\kappa(t) = \sum_l \frac{2l + 1}{4\pi} a_l P_l(t)$;
- ``convention="legendre"``: $c_l = \frac{2l + 1}{4\pi} a_l$, the Legendre
  series coefficients, $\kappa(t) = \sum_l c_l P_l(t)$.

```python
a = kl.funk_hecke_coefficients(kl.Matern(nu=1.5, lengthscale=0.3), l_max=40)
```

::: kernellib.funk_hecke_coefficients

## Tapering

Covariance tapering (Furrer, Genton & Nychka 2006) multiplies a covariance
elementwise by a compactly supported taper $T$,
$K_{tap} = K \circ T$. By the Schur product theorem the result is positive
semidefinite whenever $K$ and $T$ are; it keeps $K$'s short-range behaviour,
which dominates kriging weights, and it is exactly zero beyond the taper's
range. `tapered_operator` stores only the non-zeros, about $n \bar m$ of them
for $\bar m$ neighbours per point, as a `gaussx_linalg.SparseOperator` that
`gaussx_linalg.SparseCholeskySolver` factorises for exact solves and
log-determinants.

The sparsity pattern comes from `radius_neighbors` on the host (so `X` must be
concrete); the values are traced and differentiable in the kernel's
hyperparameters. Pass the `pattern` of an earlier result to skip the search,
which also makes the call `jit`-compatible.

```python
import gaussx_linalg
import jax.numpy as jnp
import kernellib as kl

K = kl.tapered_operator(kl.Matern(lengthscale=0.2, nu=1.5), X, taper_range=0.3)
K = K.add_diagonal(jnp.full(X.shape[0], noise))  # same symmetric pattern
logdet = gaussx_linalg.SparseCholeskySolver().logdet(K)

# (lon, lat) stations: a great-circle Wendland taper, range in kilometres
K_geo = kl.tapered_operator(
    kl.GreatCircleExponential(lengthscale=500.0, radius=kl.EARTH_RADIUS_KM),
    X_lonlat,
    taper_range=1000.0,
    metric="great_circle",
    radius=kl.EARTH_RADIUS_KM,
)
```

!!! note "Choosing the taper"
    The taper should be at least as smooth at the origin as the covariance
    (Furrer et al. 2006, Thm 2.2 and §3). For a Matérn with smoothness $\nu$
    in $d \le 3$, use `taper="wendland2"` (Wendland C²) for $\nu \le 1.5$ and
    `taper="wendland4"` (C⁴) for $\nu \le 2.5$. The rule is documented, not
    enforced. On the sphere the taper is `GreatCircleWendland`, which needs
    `taper_range <= π · radius`.

A point with more than `max_neighbors` neighbours within `taper_range`
raises, naming the `max_neighbors` needed: silently dropping pairs would
break positive definiteness. The one- and two-taper likelihood bias
corrections (Kaufman, Schervish & Nychka 2008) are not included.

::: kernellib.Tapered

::: kernellib.tapered_operator

### Localisation tapers

An ensemble filter tapers a sample covariance the same way, to remove the
spurious long-range correlations of a small ensemble. Its tapers are functions
of a distance $r$ rather than kernels of coordinates, and
`localization_matrix` applies the Gaspari-Cohn one to the pairwise distance of
two point sets, state points against observation points for instance. The
result is dense.

```python
import functools

import kernellib as kl
from kernellib import functional as F

T = kl.localization_matrix(X_state, X_obs, c=0.3)  # Euclidean distance

metric = functools.partial(F.great_circle_distance, radius=kl.EARTH_RADIUS_KM)
T_geo = kl.localization_matrix(X_lonlat, X_lonlat, c=1000.0, metric=metric)
```

| Taper | Support | Parameter |
|---|---|---|
| `gaspari_cohn` | compact, $r < c$ | support radius $c$ |
| `gaussian_taper` | none | length scale $L$ |
| `soar_taper` | none | length scale $L$ |

::: kernellib.functional.gaspari_cohn

::: kernellib.functional.gaussian_taper

::: kernellib.functional.soar_taper

::: kernellib.localization_matrix

## Spectral kernels on the sphere

The intrinsic kernels on $S^2$ are functions of the Laplace–Beltrami
operator, whose eigenvalues are $\lambda_l = l(l+1)/R^2$ with multiplicity
$2l+1$. By the addition theorem such a kernel is a Legendre series in
$t = u \cdot v$,

$$
k(u, v) = \sum_{l=0}^{L} a_l\,P_l(u \cdot v), \qquad
a_l = \sigma^2\,\frac{(2l+1)\,\Phi(\lambda_l)}{\sum_{m=0}^{L}(2m+1)\,\Phi(\lambda_m)},
$$

so $k(u, u) = \sigma^2$. Non-negative $a_l$ make it positive definite for
every truncation $L$ (Schoenberg 1942): the truncated kernel is exactly
valid. `degree_spectrum()` returns the $a_l$ (the spherical-harmonic prior
variances, used by spherical-harmonic features), and the series is evaluated
by the Legendre recurrence (`functax.basis.polynomial.legendre_series`) in
$O(N_1 N_2 L)$ time and $O(N_1 N_2)$ memory. Inputs are ``(N, 2)``
``(lon, lat)``, or ``(N, 3)`` points in $\mathbb{R}^3$ (normalised to unit
length), so `funk_hecke_coefficients` recovers the $a_l$ (in its
``"legendre"`` convention) from these kernels too.

| Kernel | $\Phi(\lambda)$ |
|---|---|
| `SphereMatern` | $(2\nu/\ell^2 + \lambda)^{-(\nu + 1)}$ |
| `SphereHeat` | $\exp(-\ell^2 \lambda / 2)$ |
| `SphereSeries` | any user ``spectrum_fn`` |

!!! note "Two Matérn conventions"
    The sphere Matérn (Borovitskiy et al. 2020) uses the manifold exponent
    $-(\nu + d/2) = -(\nu + 1)$ on $S^2$, so $\nu$ is the usual smoothness and,
    for $\ell \ll R$, the kernel matches the Euclidean `Matern` with the same
    $\nu$ and $\ell$. The graph Matérn
    (`kernellib.functional.graph_matern_spectrum`, `matern_graph_kernel`) uses
    $(2\nu/\ell^2 + \lambda)^{-\nu}$, with no dimension: there $\nu$ plays the
    SPDE's $\alpha$. Unlike a Matérn of the great-circle distance (valid only
    for $\nu \le \tfrac12$), the sphere Matérn is valid for every $\nu > 0$.

```python
import kernellib as kl

k = kl.SphereMatern(
    lengthscale=1000.0, nu=1.5, radius=kl.EARTH_RADIUS_KM, max_degree=128
)
K = k(X_lonlat, X_lonlat)
k.truncation_tail()  # estimated fraction of the series beyond max_degree
a = k.degree_spectrum()  # (max_degree + 1,) coefficients a_l, summing to σ²
```

### Choosing `max_degree`

For the Matérn, $(2l+1)\Phi(\lambda_l) \sim l^{-2\nu - 1}$, so the relative
tail beyond $L$ is about $(1 + L(L+1)\,\ell^2 / 2\nu R^2)^{-\nu}$; for the
heat kernel it is about $\exp(-\ell^2 L(L+1)/2R^2)$. `truncation_tail`
computes the integral bound. The smallest $L$ with a tail below 1 %:

| $\ell / R$ | Matérn $\nu = \tfrac12$ | Matérn $\nu = \tfrac32$ | Matérn $\nu = \tfrac52$ | Heat |
|---|---|---|---|---|
| 0.5 | 191 | 15 | 10 | 6 |
| 0.2 | 497 | 39 | 26 | 15 |
| 0.1 | 998 | 78 | 52 | 30 |
| 0.05 | 1999 | 157 | 103 | 61 |
| 0.02 | 4999 | 393 | 258 | 152 |

Rough kernels at short lengthscales need many degrees: the cost is linear in
$L$, so a large $L$ is affordable for moderate $N$.

::: kernellib.AbstractSphereSeriesKernel

::: kernellib.SphereMatern

::: kernellib.SphereHeat

::: kernellib.SphereSeries

!!! warning "Deprecated: `kernellib.functional.legendre_series`"
    The Legendre series moved to functax. `kernellib.functional.legendre_series` still returns `functax.basis.polynomial.legendre_series`, with a `DeprecationWarning`, for one release; import it from functax instead.

## Spherical-harmonic features

`SphericalHarmonicFeatures` is the sphere's analogue of
`LaplaceEigenfunctionFeatures`: it turns a zonal kernel into $(L+1)^2$
weighted real spherical harmonics, $\phi_{lm}(u) = w_l\,Y_{lm}(u)$, with
$\Phi\Phi^\top$ equal to the kernel's Legendre series truncated at degree $L$.
By the addition theorem,
$\sum_m Y_{lm}(u) Y_{lm}(v) = \frac{2l+1}{4\pi} P_l(u \cdot v)$, so

| Kernel | Weights $w_l$ | Error |
|---|---|---|
| `SphereMatern`, `SphereHeat`, `SphereSeries` | $\sqrt{4\pi a_l / (2l+1)}$, $a_l$ from `degree_spectrum` | none at the kernel's own `max_degree` |
| `Chordal`, or an isotropic kernel on $\mathbb{R}^3$ (``radius=``) | $\sqrt{a_l}$, $a_l$ from `funk_hecke_coefficients` | the tail $\sum_{l > L} \frac{2l+1}{4\pi} a_l$ |

Anisotropic and non-zonal kernels (ARD lengthscales, `GeometricAnisotropy`,
great-circle kernels, `ActiveDims`, ...) are rejected. ``max_degree`` defaults
to a sphere-series kernel's own; other kernels need it.

```python
k = kl.SphereMatern(lengthscale=0.2, nu=1.5, max_degree=64)
sh = kl.SphericalHarmonicFeatures().fit(k, X_lonlat)
Phi = sh(X_lonlat)  # (N, 4225)
K_low = sh.operator(X_lonlat)  # Phi Phi^T as a gaussx LowRankUpdate

chordal = kl.Chordal(kl.Matern(nu=2.5, lengthscale=0.3))
sh = kl.SphericalHarmonicFeatures(max_degree=40).fit(chordal, X_lonlat)
```

!!! tip "Features or the dense kernel?"
    Features cost $O(N (L+1)^2)$ and a GP on them is Bayesian linear
    regression with $(L+1)^2$ weights: $O(N (L+1)^4)$ to fit instead of
    $O(N^3)$. Use them when $N \gg (L+1)^2$, i.e. dense global data and a
    field smooth enough for a moderate $L$ (see "Choosing `max_degree`"
    above). A short lengthscale or a rough kernel needs a large $L$, and the
    feature count grows as $L^2$ ($L = 64$ gives 4225, $L = 200$ about
    40 000); then the dense kernel, or Nyström / sparse methods on it, is
    cheaper.

::: kernellib.SphericalHarmonicFeatures

## Slepian features

For data on one region of the globe, `SlepianFeatures` approximates a zonal
kernel with the Slepian functions of a spherical cap (Simons, Dahlen &
Wieczorek 2006): the band-limited combinations $g(u) = Y(Ru)\,C$ of real
spherical harmonics of degree $\le L$ that are best concentrated in the cap.
About the Shannon number $N \approx (L+1)^2 A / 4\pi$ of them are well
concentrated, against $(L+1)^2$ global harmonics. With the kernel's
Funk–Hecke spectrum $a$ (repeated over the orders $m$), the map is the
inducing-feature projection onto their span,

$$
K_{uu} = C^\top \mathrm{diag}(a)\, C, \qquad
\phi(x) = L^{-1} C^\top \mathrm{diag}(a)\, Y(Rx)^\top, \qquad
L L^\top = K_{uu} + \epsilon I,
$$

exact when all $(L+1)^2$ modes are kept and accurate inside the cap with the
default Shannon-number truncation. The basis is functax's `SlepianCapBasis`,
built once by `fit`; the spectrum is recomputed at call time, so gradients
reach the kernel's hyperparameters. Inputs are `(lon, lat)`; `cap_radius` is
in radians, `cap_centre` follows `degrees`.

```python
import math
import kernellib as kl

k = kl.Chordal(kl.Matern(nu=2.5, lengthscale=0.5))
sf = kl.SlepianFeatures(
    l_max=12, cap_radius=math.radians(30.0), cap_centre=(20.0, -10.0)
)
Phi = sf.fit(k, X_lonlat)(X_lonlat)  # (N, 11)
```

::: kernellib.SlepianFeatures

## Seasonal and diurnal cycles

`Periodic` has no spectral density, so random Fourier features do not apply,
but it has an exact Fourier series. With $z = 1/\ell^2$ and $\omega = 2\pi/p$,
the Jacobi–Anger expansion gives (Solin & Särkkä, 2014)

$$
k(\tau) = \sigma^2 e^{-z} e^{z \cos\omega\tau}
= q_0 + \sum_{k \ge 1} q_k \cos(k\omega\tau),
\qquad q_0 = \sigma^2 \tilde I_0(z),\quad q_k = 2\sigma^2 \tilde I_k(z),
$$

with $\tilde I_k(z) = e^{-z} I_k(z)$ the exponentially scaled modified Bessel
functions. `PeriodicFeatures(K)` truncates it at $K$ harmonics: $2K + 1$
deterministic features $[\sqrt{q_0}, \sqrt{q_k}\cos k\omega x,
\sqrt{q_k}\sin k\omega x]$, so the periodic part of a model on $N$ points costs
$O(NK)$. `truncation_tail()` is the relative variance dropped,
$1 - \sum_{k \le K} q_k / \sigma^2$; a short lengthscale needs
$K \approx 7/\ell$ for a tail below $10^{-12}$ (table in the class
docstring). Inputs are 1-D only; for multi-dimensional periodicity use
`Periodised`.

```python
k = kl.Periodic(lengthscale=0.5, period=365.25)  # annual cycle, t in days
T = einx.id("n -> n 1", t)
pf = kl.PeriodicFeatures(n_harmonics=20).fit(k, T)
pf.truncation_tail()  # ~2e-15
Phi = pf(T)  # (N, 41)
```

::: kernellib.PeriodicFeatures

## Space–time

`Gneiting` is the non-separable space–time covariance of Gneiting (2002),
eq. (14). Inputs are ``(N, space_dims + 1)``: the spatial coordinates, then
the time. For a spatial lag $h \in \mathbb{R}^d$ and a time lag
$u \in \mathbb{R}$,

$$
C(h, u) = \frac{\sigma^2}{\psi(u)^{\tau}}
\exp\!\left(-\frac{c\,\lVert h\rVert^{2\gamma}}{\psi(u)^{\beta\gamma}}\right),
\qquad \psi(u) = a|u|^{2\alpha} + 1,
$$

with $c = \ell_s^{-2\gamma}$, $a = \ell_t^{-2\alpha}$, and positive
definiteness for $\alpha, \gamma \in (0, 1]$, $\beta \in [0, 1]$,
$\tau \ge d/2$ (the default $\tau$).

The separability $\beta$ is the space–time interaction: the effective spatial
range at time lag $u$ is $\ell_s\,\psi(u)^{\beta/2}$, so the spatial
correlation decays more slowly between distant times. $\beta = 0$ is the
separable product of a spatial `Stable` and a temporal `GeneralizedCauchy`:

```python
sep = kl.Product(
    kl.ActiveDims(kl.Stable(alpha=2 * gamma, lengthscale=ls), dims=(0, 1)),
    kl.ActiveDims(
        kl.GeneralizedCauchy(alpha=2 * alpha, beta=2 * alpha * tau, lengthscale=lt),
        dims=(2,),
    ),
)  # == kl.Gneiting(space_dims=2, beta=0.0, ...)
```

`beta` is a trainable array (`alpha`, `gamma` and `tau` are static); keep it
in $[0, 1]$ while optimising with a reparameterisation such as
`beta = jax.nn.sigmoid(z)`. For global data, map ``(lon, lat)`` to 3-D
points (`kl.functional.lonlat_to_unit`, times the radius) and use
``space_dims=3``: a kernel valid on $\mathbb{R}^3 \times \mathbb{R}$ stays
valid restricted to the sphere, with the chordal distance as $\lVert h\rVert$.
The version on great-circle distance (Porcu, Bevilacqua & Genton 2016) has
its own validity conditions and is not implemented.

```python
k = kl.Gneiting(space_dims=2, space_lengthscale=50.0, time_lengthscale=3.0, beta=0.7)
K = k(X, X)  # X: (N, 3) of (x_km, y_km, t_days)
```

::: kernellib.Gneiting

## Transport

Tracers carried by the wind or a current (a methane plume, smoke, a dye
patch) are correlated *along the flow*: an observation downwind and later is
close to an earlier one upwind. The transport kernels take space–time inputs
`[space (D) | time (1)]` and lags $h = x - x'$, $u = t - t'$.

`Advected(k_s, v)` is the frozen-field ("Taylor hypothesis") kernel: a
spatial field $Z_0 \sim \mathcal{GP}(0, k_s)$ moving at a constant, learnable
velocity $v$, $Z(x, t) = Z_0(x - vt)$, so

$$
k\bigl((x, t), (x', t')\bigr) = k_s(h - v u).
$$

It is `Warped` with the linear warp $w(x, t) = x - vt$, so it is PSD for any
stationary $k_s$, and its frequencies $(\omega_0, -v^\top\omega_0)$ come from
$k_s$'s: `RandomFourierFeatures` and `draw_rff_cosine_basis` accept it (its
space–time spectral measure is singular, so `spectral_density` does not
exist). Pure transport never forgets; multiply by a kernel on the time column
for decay, `Advected(Matern(...), v) * Matern(...).select((D,))`.

When the wind itself is uncertain, $V \sim \mathcal N(\mu, \Sigma_V)$,
`RandomAdvectionRBF` is the frozen-field RBF averaged over it, in closed form
(Cox & Isham, 1988; Schlather, 2010):

$$
C(h, u) = \sigma^2 \bigl|I + u^2 \Sigma_V / \ell^2\bigr|^{-1/2}
\exp\Bigl(-\tfrac12 (h - \mu u)^\top (\ell^2 I + u^2 \Sigma_V)^{-1}
(h - \mu u)\Bigr).
$$

The correlation still travels with the mean wind $\mu$, but spreads and
weakens with the time lag; $\Sigma_V \to 0$ recovers `Advected(RBF, μ)`.
$\Sigma_V$ is parametrised by its Cholesky factor `velocity_cov_tril`.

```python
import jax.numpy as jnp
import kernellib as kl

# plume in (x, y) km and t in hours; wind ~ 10 km/h east, uncertain by 3 km/h
wind = jnp.array([10.0, 0.0])
frozen = kl.Advected(kl.Matern(nu=1.5, lengthscale=2.0), wind)
decaying = frozen * kl.Matern(nu=0.5, lengthscale=6.0).select((2,))
uncertain = kl.RandomAdvectionRBF(wind, 3.0 * jnp.eye(2), lengthscale=2.0)
```

A deterministic wind that varies in space or time (true Lagrangian
trajectories) is out of scope; it belongs with plumax's forward models.

Not every wave moves at one speed. In a rotating ocean the long Rossby waves
outrun the short ones, and two layers pass energy to each other.
`LinearModelKernel` starts from the step of a linear model with random pushes,

$$
x_{t + \Delta}(\kappa) = F(\kappa)\, x_t(\kappa) + \eta_t(\kappa),
\qquad \eta_t(\kappa) \sim \mathcal N\bigl(0, \Sigma_\eta(\kappa)\bigr),
$$

one small matrix $F$ per wavenumber $\kappa$, and gives the covariance that
the pushes sustain. Mapping points with it equals running a Kalman smoother
with that model. The physics is the choice of $F$:

| Physics | Parts of the state | $F(\kappa)$ over $\Delta$ |
| --- | --- | --- |
| nothing moves, memory $T$ | 1 | $e^{-\Delta / T}$ |
| one wave rule $\omega(\kappa)$ | 1 | $e^{-\Delta / T - \mathrm i \omega \Delta}$ |
| a rule, and pushes that last | 2 | the rule, and the memory of the push |
| a linearised layered model | its layers | the matrix exponential of the model |

```python
import jax.numpy as jnp
import kernellib as kl

# half of the wavenumbers of a periodic box of 1000 km, down to 100 km
one_way = 2 * jnp.pi / 1000.0 * jnp.arange(-10, 11)
kx, ky = (a.ravel() for a in jnp.meshgrid(one_way, one_way))
half = (ky > 0) | ((ky == 0) & (kx > 0))
waves = jnp.stack([kx, ky], axis=1)[half]  # rad / km
size = jnp.sum(waves**2, axis=1)

# Rossby waves: ω = −β κ_x / (|κ|² + 1/L²), with a memory of 25 days
omega = -1.5e-3 * waves[:, 0] / (size + 30.0**-2)
spectrum = jnp.exp(-0.5 * 60.0**2 * size)
variances = 0.01 * spectrum / jnp.sum(spectrum)  # (10 cm)² in all
rossby = kl.LinearModelKernel.from_rates(waves, -1 / 25.0 - 1j * omega, variances)

# the same field with pushes that last for five days
keep, lasts = jnp.exp(-1 / 25.0 - 1j * omega), jnp.full(len(waves), jnp.exp(-1 / 5.0))
zero, one = jnp.zeros(len(waves)), jnp.ones(len(waves))
step = jnp.stack([jnp.stack([keep, one], 1), jnp.stack([zero, lasts], 1)], 1)
push = jnp.stack([jnp.stack([zero, zero], 1), jnp.stack([zero, spectrum], 1)], 1)
pushed = kl.LinearModelKernel.from_step(waves, step, push, one)
pushed = pushed * (0.01 / pushed.diag(jnp.zeros((1, 3)))[0])  # (10 cm)² again
```

Use `from_rates` for waves faster than half a turn per step, such as tides
under a daily model.

::: kernellib.Advected

::: kernellib.RandomAdvectionRBF

::: kernellib.LinearModelKernel

## Kernels on a triangle mesh

For a field on a domain that is neither a box nor the sphere (an ocean basin
bounded by a coastline, a lake, terrain), `MeshMatern` and `MeshHeat` build the
intrinsic kernel from a triangle mesh of the domain (Borovitskiy et al. 2020,
§4). With the P1 stiffness $G$ and lumped mass $C$ of `mesh_fem_matrices`,
the generalised eigenproblem $G\varphi = \lambda C\varphi$ is solved once, at
construction, through $S = C^{-1/2} G C^{-1/2}$, giving
$C$-orthonormal eigenvectors ($\varphi^\top C \varphi = I$). The kernel is

$$
k(v, w) = \frac{\sigma^2}{Z} \sum_{j \le M} \Phi(\lambda_j)\,
\varphi_j(v)\,\varphi_j(w), \qquad Z = \frac{1}{A}\sum_{j \le M} \Phi(\lambda_j),
$$

with $A = \operatorname{tr} C$ the mesh area, so the area-weighted mean
variance is $\sigma^2$, and the spectra are those of the sphere kernels:
$(2\nu/\ell^2 + \lambda)^{-(\nu + 1)}$ (Matérn, $d = 2$) and
$\exp(-\ell^2\lambda/2)$ (heat). Open boundaries get natural (Neumann)
conditions from the FEM, so correlation flows around a peninsula, not across
it. Inputs are ``(N, 1)`` vertex indices, or ``(N, D)`` points on the mesh,
interpolated barycentrically with `mesh_fem_projector` (host point location,
so concrete points only).

- `method="dense"` runs `eigh` on the $V \times V$ matrix (up to a few
  thousand vertices); `method="lanczos"` runs residual-checked Lanczos,
  matrix-free in the sparse stiffness, as `laplacian_eigpairs` does.
- FEM eigenvalues converge as $O(h^2)$ in the mesh width: on a level-4
  icosphere the $l \le 4$ eigenvalues are within 1 % of $l(l+1)$, and
  `MeshMatern` is within 1 % (relative Frobenius) of `SphereMatern` at the
  same truncation.
- The eigenbasis is a constant of the kernel: gradients flow to
  `lengthscale` and `variance`, and `eqx.tree_at` on them never re-solves.

`MeshLaplaceFeatures` turns the expansion into $M$ deterministic features
$\sqrt{s_j}\,\varphi_j(x)$ (`spectral_weights`), exact at the kernel's own
`n_components`.

```python
import einx
import jax.numpy as jnp
import kernellib as kl

k = kl.MeshMatern(vertices, triangles, lengthscale=50.0, nu=1.5, n_components=200)
X = einx.id("n -> n 1", jnp.arange(vertices.shape[0]))  # vertex indices
K = k(X, X)
k_obs = k(obs_xy, obs_xy)  # points inside the mesh
Phi = kl.MeshLaplaceFeatures(inputs="points").fit(k, obs_xy)(obs_xy)  # (N, 200)
```

::: kernellib.AbstractMeshKernel

::: kernellib.MeshMatern

::: kernellib.MeshHeat

The two finite-element operators the kernels are built from are public:
`mesh_fem_matrices` returns the lumped mass and the stiffness, and
`mesh_fem_projector` the interpolation matrix from vertex values to points.
The entries come from `functax.geometry.p1_matrices` and `p1_interpolation`;
kernellib wraps them in a `lineax.DiagonalLinearOperator` and
`gaussx_linalg.SparseOperator`s.

::: kernellib.mesh_fem_matrices

::: kernellib.mesh_fem_projector

::: kernellib.MeshLaplaceFeatures

## Nonstationary

`Gibbs` and `PaciorekSchervish` let the correlation length, or the full local
anisotropy ellipse, vary with location: shorter ranges over rough terrain or
coastlines, longer over plains, or latitude-dependent ranges on the sphere when
applied to chordal coordinates. Both wrap a stationary isotropic correlation
$R$ chosen by `base` (`"rbf"`, `"matern12"`, `"matern32"`, `"matern52"` or
`"rq"`), and both are positive definite for *any* positive field, however
rough (Paciorek & Schervish 2006, Thm. 1):

$$
k(x, x') = \sigma^2\,|\Sigma_x|^{1/4}|\Sigma_{x'}|^{1/4}
\left|\tfrac{\Sigma_x + \Sigma_{x'}}{2}\right|^{-1/2} R\!\left(\sqrt{Q_{xx'}}\right),
\qquad Q_{xx'} = (x - x')^\top \left(\tfrac{\Sigma_x + \Sigma_{x'}}{2}\right)^{-1} (x - x').
$$

`Gibbs(lengthscale_fn)` is the case $\Sigma_x = \operatorname{diag}(\ell_d(x)^2)$
(`lengthscale_fn` returns a scalar or one value per dimension), in closed form
with no matrices. `PaciorekSchervish(cov_fn)` takes `cov_fn(x)` returning the
Cholesky factor of $\Sigma_x$. Either field is a plain callable or an
`equinox.Module` (a small MLP, a basis expansion), differentiable in its
parameters.

**Valid `base` rule.** $R$ must be PD in *every* dimension: those that are
Gaussian scale mixtures (RBF, any Matérn, rational quadratic). Compact or
$d \le 3$ models (Spherical, Wendland, Pentaspherical) are not valid, so they
are not offered. The field must be strictly positive (use a `softplus` or `exp`
output head); constant fields recover the stationary kernel exactly and the
diagonal is always $\sigma^2$. Determinants are taken through the Cholesky
factors in log space, one $D \times D$ factorisation per pair, which suits
$D \le 3$.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl

mlp = eqx.nn.MLP(2, "scalar", 16, 2, key=jax.random.key(0))
ell = lambda x: 0.05 + jax.nn.softplus(mlp(x))  # ℓ(x) > 0
k = kl.Gibbs(ell, base="matern32")
K = k(X, X)  # (N, N), PSD for any parameters
```

::: kernellib.Gibbs

::: kernellib.PaciorekSchervish

## Vector fields

Matrix-valued kernels $K(x, x') = \operatorname{cov}(F(x), F(x')) \in
\mathbb{R}^{D\times D}$ for a vector field $F : \mathbb{R}^D \to \mathbb{R}^D$,
built by autodiff from any twice-differentiable scalar kernel (closed form for
`RBF`). With $H = \nabla_x \nabla_{x'}^\top k$:

| Kernel | Field | $K(x, x')$ | Invariant |
|---|---|---|---|
| `CurlFree(k)` | $\nabla\Phi$, potential $\Phi \sim \mathcal{GP}(0, k)$ | $H$ | zero curl |
| `DivergenceFree(k)` | $R\nabla\Psi$ in 2-D, stream function $\Psi \sim \mathcal{GP}(0, k)$ | $R H R^\top = \operatorname{tr}(H) I - H^\top$ | zero divergence |
| `Helmholtz(k_Φ, k_Ψ)` | $\nabla\Phi + R\nabla\Psi$ (Berlinghieri et al. 2023) | sum of the two | — |

with $R$ the 90° rotation. Each is positive semidefinite because it is the
covariance of a linear operator applied to a GP, and every sample and
posterior mean satisfies the invariant exactly. The base must be
mean-square differentiable (`RBF`, `RationalQuadratic`, `Matern` with
$\nu \ge 3/2$); `Matern(nu=0.5)` and `White` raise.

**Layout.** As with `DerivativeIndexed`, each row is a location plus a
component index, ``[x, i]``, and the kernel is the scalar
$k([x, i], [x', j]) = K(x, x')_{ij}$. So the kernels keep the ``(N1, N2)``
Gram contract and go through `to_operator` (dense or ``implicit=True``),
noise and the gaussx solvers unchanged, and a component missing at some
location is simply a dropped row. `vector_inputs(X)` builds the point-major
rows (row ``n * D + i`` is component ``i`` at location ``n``), matching
``rearrange(F, "n i -> (n i)")`` of an ``(N, D)`` array of vectors;
`matrix_gram(X1, X2)` returns the ``(N1, N2, D, D)`` blocks directly.

**Drifters.** Ocean currents are nearly divergence-free at the surface, so a
`Helmholtz` prior lets drifter velocities separate the rotational part
(eddies, through $k_\Psi$) from the divergent part (upwelling and fronts,
through $k_\Phi$), each with its own lengthscale and variance:

```python
import gaussx_linalg
import kernellib as kl
from kernellib._einx import rearrange

k = kl.Helmholtz(
    potential=kl.RBF(lengthscale=20.0, variance=0.01),  # divergent part, km
    stream=kl.RBF(lengthscale=30.0, variance=1.0),  # rotational part
)
Xv = kl.vector_inputs(X)  # X: (N, 2) positions; rows (n i)
alpha = gaussx_linalg.solve(
    kl.to_operator(k, Xv, noise=1e-3), rearrange(UV, "n i -> (n i)")
)
UV_star = rearrange(k(kl.vector_inputs(X_star), Xv) @ alpha, "(n i) -> n i", i=2)
```

The cost is that of a GP on $N D$ scalar observations; for large drifter
sets use the implicit operator with a CG solver. Tangent vector fields on
the sphere (Hodge-type kernels on $S^2$) are a planned follow-up.

::: kernellib.CurlFree

::: kernellib.DivergenceFree

::: kernellib.Helmholtz

::: kernellib.vector_inputs

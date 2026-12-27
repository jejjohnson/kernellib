---
title: "2.4 · Start from features"
subtitle: "Kernel tutorials · build one"
short_title: "2.4 Start from features"
description: "Any list of functions makes a kernel. We build kernels from waves of a year, from sines on a box, from polynomials, and from three patterns that we learn from old temperature profiles. With these three patterns, two thermometers are enough to guess the whole warm layer of the sea off Nice."
label: "kern-basis"
date: "2026-12-27"
keywords: ["kernel", "basis functions", "features", "Mercer", "Hilbert space Gaussian process", "Fourier features", "Legendre polynomials", "empirical orthogonal functions", "EOF", "principal components", "finite rank", "Mediterranean", "DYFAMED", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  EOF: Empirical orthogonal function, a pattern learned from data
  DYFAMED: A station in the Ligurian Sea, visited by ships since 1991
---

+++ {"part": "abstract"}

Until now we always started with a kernel that somebody gave us. In this tutorial we start with a list of functions: some waves, some polynomials, or some patterns that we have seen in old data. Every such list makes a kernel, and it is always valid. We see how to choose the weights so that waves become the periodic kernel and sines become an RBF, and where this goes wrong. At the end we learn the functions from the data. Three patterns from 42 old profiles are enough to guess the temperature of the upper 400 m from only two thermometers, and they do it better than an RBF.

+++

(kern-basis-problem)=
## The problem

On [page 2.1](#kern-base-solved), the best forecast did not come from a kernel. It came from a constant and two waves a year, fitted with least squares. And on [the last page](#kern-input-solved), the simple rival for the depth was a straight line. In practice, many people work like this. They have some functions that they trust, for example harmonics for the tide, or patterns of the El Niño, and they fit one number for each. **What is the kernel of such a list of functions, and which list do we need for a kernel that we like?**

### Running example: Two thermometers on a mooring

We stay at the station off Nice [@marty2010]. The ship measures the whole profile of the temperature, but only once a month. A mooring could stay there all the time, but every thermometer on its cable costs money. Say that we can pay for two: one at 10 m and one at 50 m. What is the temperature at the other depths?

We take the ten depths from 10 to 400 m, learn from the cruises before 2002, and pretend that we only see 10 m and 50 m on the later cruises.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Profiles to learn from, 1998 to 2001 | $N$ | 42 | — |
| Later profiles, 2002 to 2007 |  | 51 | — |
| Depths of a profile, 10 to 400 m | $D$ | 10 | — |
| Depths that we see |  | 2 | — |

The mean profile alone is wrong by 1.01 °C at the hidden depths. A straight line between the two thermometers, over [doublings](#kern-input-step-2) of the depth, has 0.81 °C, if we keep the value of 50 m for everything below.

:::{dropdown} Code: download the profiles

It reads about 7 MB and needs the package `netCDF4`.

```python
import urllib.request

import netCDF4
import numpy as np

SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/"
z = np.array([10, 20, 30, 50, 75, 100, 150, 200, 300, 400])  # m

# one row per cast: the day, and the mean of the readings close to each depth
days, casts = [], []
for year in range(1998, 2008):
    link = SITE + f"OS_DYFAMED_{year}_TSOF.nc"
    raw = urllib.request.urlopen(link, timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
        good = lambda c: np.where(np.isin(get(f"{c}_QC"), (1, 2)), get(c), np.nan)
        for day, depth, degrees in zip(get("TIME"), good("PRES"), good("TEMP")):
            near = [
                (abs(depth - d) <= max(2, 0.01 * d)) & np.isfinite(degrees) for d in z
            ]
            days.append(day)
            casts.append([degrees[n].mean() if n.any() else np.nan for n in near])
order = np.argsort(days)
days, casts = np.array(days)[order], np.array(casts)[order]

# casts that are less than three days apart are one cruise
cruise = np.cumsum(np.r_[0, np.diff(days) > 3])


def mean(v):
    return v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan


count = range(cruise[-1] + 1)
profiles = np.array([[mean(v) for v in casts[cruise == c].T] for c in count])
when = np.array([1950 + days[cruise == c].mean() / 365.2422 - 2000 for c in count])

whole = np.isfinite(profiles).all(1)
old, new = profiles[whole & (when < 2)], profiles[whole & (when >= 2)]
print(old.shape, new.shape)  # (42, 10) (51, 10)
```
:::

(kern-basis-idea)=
## The idea

**ELI5: a sound from a few pipes.** An organ has some pipes, and each pipe has one tone. You decide how loud each pipe may be. Then somebody plays, and you hear a sound. If you only have three pipes, there are many sounds that you will never hear, whatever they play. If you have a thousand pipes, and you choose the loudness of each one well, you can make the organ sound like a violin.

The pipes are the features, the loudness is the weights, and the kernel is all sounds that this organ can make.

In formulas: take functions $\phi_1, \dots, \phi_R$, and add them up with random numbers $w_r$ in front:

$$
f(\vect{x}) = \sum_{r=1}^{R} w_r \, \phi_r(\vect{x}), \qquad \mathrm{cov}(w_r, w_q) = S_{rq}
$$ (kern-basis-eq-sum)

The covariance of this function is a kernel:

$$
k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \mat{S} \, \gvect{\phi}(\vect{x}')
$$ (kern-basis-eq-kernel)

**It is valid for every list of functions**, as long as $\mat{S}$ is a real covariance. This is the easiest way to make a new kernel, because you can't make a mistake.

:::{prf:algorithm} A kernel from features
**Input:** functions that you trust, or a kernel that you want.

1. Write the list $\phi_1, \dots, \phi_R$ ([Step 1](#kern-basis-step-1)).
2. Choose the weights $\mat{S}$. If you want a kernel that you know, there is a formula for them ([Step 2](#kern-basis-step-2) to [Step 4](#kern-basis-step-4)). If you have old data, learn both ([Step 5](#kern-basis-step-5)).
3. Use $k(\vect{x}, \vect{x}') = \gvect{\phi}(\vect{x})^\top \mat{S} \gvect{\phi}(\vect{x}')$ like every other kernel.

**Output:** a kernel of rank $R$, and a cheap solve if $R$ is smaller than $N$.
:::

(kern-basis-model)=
## The model

:::{prf:assumption} The list is long enough
:label: kern-basis-a1
:enumerator: A1

The true function is a sum of the functions on the list. What is not on the list doesn't exist for this kernel.
:::

:::{aside}
**A1 breaks** often, since our lists are short. The kernel doesn't tell you. It gives small error bars around a wrong curve.
:::

:::{prf:assumption} The new data look like the old
:label: kern-basis-a2
:enumerator: A2

If we learn the functions from old profiles, then the later profiles are made of the same patterns, with the same sizes.
:::

:::{aside}
**A2 breaks** when the climate changes, or when we take the patterns to another sea.
:::

(kern-basis-step-1)=
### Step 1: A short list

We begin with the time at 10 m, as on [page 2.1](#kern-base). The list is a constant, and a cosine and a sine for each wave: one wave a year, two waves a year, and so on up to $K$. This makes $R = 2K + 1$ features. If a cosine and its sine have the same weight $q_j$, the kernel is

$$
k(x, x') = \sum_{j=0}^{K} q_j \cos\left( 2 \pi j (x - x') \right)
$$ (kern-basis-eq-waves)

::::{figure}
:label: fig-kern-basis-weights

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "Four pictures of a kernel made of three waves a year. The curve has a peak each July and small ripples between, close to the dashed periodic kernel. The draws repeat each year, and the fit follows the cruises"
}
:::

Take one wave: every draw is a pure sine, and the fit is one too. Then add waves. The dashed line is the periodic kernel of page 2.1.
::::

**A short list is a strong opinion.** With one wave, the summer must be as wide as the winter, and no reading can change this. The matrix of the 43 cruises has 43 rows, but its rank is only $R$. After a few readings the kernel knows all its weights, and then it is sure about every day of every year.

With such a short list, the weights matter little. With a size of 3 °C and a noise of 0.95 °C, two waves a year have an error of 1.03 °C for the later cruises, with equal weights and also with those of a periodic kernel ($\ell$ = 0.5). The 43 readings decide. And if you make all weights very large, the penalty goes away, and what is left is the least squares fit of page 2.1.

(kern-basis-step-2)=
### Step 2: The weights for a kernel that you want

With a long list this changes. With 12 waves and equal weights, the error of the later cruises goes up to 1.31 °C, because now the fit may wiggle every month as much as it likes. A long list needs weights that get smaller.

Which ones? If you know the kernel that you want, there is an answer. A periodic kernel is a sum of cosines, and its weights are known [@solin2014periodic]:

$$
q_0 = e^{-1/\ell^2} I_0(1/\ell^2), \qquad q_j = 2 \, e^{-1/\ell^2} I_j(1/\ell^2)
$$ (kern-basis-eq-bessel)

$I_j$ is the modified Bessel function, which you find in every library. The weights fall quickly with $j$. So the list never ends, but soon the rest is too small to see:

| Length $\ell$ of the periodic kernel | 2 waves | 3 waves | 6 waves |
|:--|--:|--:|--:|
| 0.5 | 0.20 | 0.078 | 0.002 |
| 1 | 0.019 | 0.002 | < 0.001 |
| 2 | < 0.001 | < 0.001 | < 0.001 |

The table gives the largest error of the similarity, which is 1 at most. **The smoother the kernel, the shorter the list.** This is also why two waves a year were so good on page 2.1. They are nearly a periodic kernel with a long length.

:::{dropdown} Code: waves of a year as features

```python
import functax.basis.polynomial as polynomial
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
from functax.basis.eigen import eof_basis

jax.config.update("jax_enable_x64", True)

rms = lambda v: float(jnp.sqrt((v**2).mean()))
largest = lambda a, b: float(abs(a - b).max())

# by hand: a list of functions, times the square root of their weights
j = jnp.array([0, 1, 1, 2, 2])
q = jnp.array([0.4, 0.4, 0.4, 0.2, 0.2])


def waves(x):
    a = 2 * jnp.pi * x[0]
    f = jnp.array([1, jnp.cos(a), jnp.sin(a), jnp.cos(2 * a), jnp.sin(2 * a)])
    return jnp.sqrt(q) * f


t = jnp.linspace(0, 1, 101)[:, None]
short = kl.FeatureKernel(waves)
print(jnp.linalg.matrix_rank(short(t, t)))  # 5

# with the weights of the periodic kernel
periodic = kl.Periodic(lengthscale=0.5, period=1.0)
for K in (2, 3, 6):
    features = kl.PeriodicFeatures(K).fit(periodic, t)
    print(K, largest(kl.FeatureKernel(features)(t, t), periodic(t, t)))
# 0.20, 0.078, 0.002
```
:::

(kern-basis-step-3)=
### Step 3: Sines on a box

The RBF and the Matérns don't repeat, so waves of one year can't make them. But we can take a trick from physics: put the function on a string. A string that is fixed at both ends, at $-L$ and $L$, can only swing in sines:

$$
\phi_j(x) = \frac{1}{\sqrt{L}} \sin\left( \omega_j (x + L) \right), \qquad \omega_j = \frac{\pi j}{2 L}
$$ (kern-basis-eq-sines)

The weight of each sine is the {term}`spectral density` of the kernel at its frequency, $S(\omega_j)$. For an RBF of size one this is $\sqrt{2 \pi} \, \ell \exp(-\omega^2 \ell^2 / 2)$. [The next page](#kern-spectrum) is all about it. This method works for every stationary kernel that has such a density, and you find it in many programs as "Hilbert space" or HSGP [@solin2020hilbert].

::::{figure}
:label: fig-kern-basis-edge

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "On the left the kernel around the place 0.8. The blue curve from 25 sines goes to zero at the wall at 1, while the dashed RBF goes on. On the right the similarity of each place to itself: one in the middle, zero at both walls"
}
:::

The data are in the grey part, and the box ends at the orange lines. First add sines. Then make the box wider.
::::

**More sines don't help at the wall.** The string is fixed there, so every sine is zero, and so is the kernel. With the box just around the data, the largest error stays at 1.0 with 5 sines and with 80. In the middle, 10 sines are enough (0.0015).

So make the box wider than your data, by about three lengths on each side. Here $\ell$ = 0.2, the data end at 1, and the box at 1.6. Then 20 sines have an error of 0.0001 everywhere. But a wider box needs more sines, since each of them now has to cover more space.

:::{dropdown} Code: sines on a box

```python
rbf = kl.RBF(lengthscale=0.2)
x = jnp.linspace(-1, 1, 101)[:, None]

for L in (1.0, 1.6):
    for M in (10, 20, 40):
        sines = kl.LaplaceEigenfunctionFeatures(M, L=L).fit(rbf, x)
        print(L, M, largest(kl.FeatureKernel(sines)(x, x), rbf(x, x)))
# 1.0: 1.0, 1.0, 1.0
# 1.6: 0.053, 0.0001, 0.0000
```
:::

(kern-basis-step-4)=
### Step 4: Any list, for any kernel

What if your functions are neither waves nor sines? Take the Legendre polynomials on $[-1, 1]$. They have length one and stand at right angles to each other, but they don't belong to the RBF in any way. We can still ask for the weights that come closest. We project the kernel on each pair of functions:

$$
S_{ij} = \iint \phi_i(x) \, k(x, x') \, \phi_j(x') \, \mathrm{d}x \, \mathrm{d}x'
$$ (kern-basis-eq-projection)

::::{figure}
:label: fig-kern-basis-project

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "project",
  "alt": "On the left the matrix of the weights for 12 polynomials, strong on the diagonal and with negative weights two steps beside it. On the right the kernel around 0.4: the curve from the polynomials lies on the dashed RBF"
}
:::

Now press "Only the diagonal".
::::

With 12 polynomials the largest error is 0.05, and with 20 it is below 0.001. But look at the matrix. **The weights are not independent any more.** If one polynomial gets a large number, its neighbour two steps away gets one with the other sign. If you throw these entries away and keep the diagonal, you still have a valid kernel, but not the one that you wanted: near the ends it is wrong by 5, for a kernel that should be 1.

For waves and the periodic kernel $\mat{S}$ was diagonal, because these two belong together. In fact, every continuous kernel on a closed interval has such a list of its own, with functions at right angles *and* independent weights. This is Mercer's theorem:

$$
k(x, x') = \sum_{j} s_j \, \phi_j(x) \, \phi_j(x'), \qquad s_j \ge 0
$$ (kern-basis-eq-mercer)

:::{dropdown} Code: project a kernel on polynomials

```python
nodes, w = np.polynomial.legendre.leggauss(200)  # points and weights for an integral


def legendre(x, R):
    """The first R polynomials, each with length one."""
    return polynomial.legendre_polynomials(x, R - 1) * jnp.sqrt(jnp.arange(R) + 0.5)


for R in (12, 20):
    P = legendre(jnp.asarray(nodes), R) * w[:, None]
    S = P.T @ rbf(nodes[:, None], nodes[:, None]) @ P
    F = legendre(x[:, 0], R)
    print(R, largest(F @ S @ F.T, rbf(x, x)))
    print(R, largest(F @ jnp.diag(jnp.diag(S)) @ F.T, rbf(x, x)))
# 12: 0.054 with all weights, 5.1 with the diagonal
# 20: 0.0008, and 5.3

# as a kernel: put the root of S into the features
root = jnp.linalg.cholesky(S)
k = kl.FeatureKernel(lambda p: legendre(p[0], 20) @ root)
```
:::

(kern-basis-step-5)=
### Step 5: Learn the list from old data

Now we turn it around. We have 42 old profiles, each with ten depths. We don't choose the functions, but ask the profiles: in which ways do you differ from your mean? The answer are the *eigenvectors* of their covariance. Oceanographers call them {term}`EOFs <EOF>`, and in statistics they are the principal components of [page 1.2](#kern-verbs):

$$
\frac{1}{N} \sum_n (\vect{y}_n - \bar{\vect{y}}) (\vect{y}_n - \bar{\vect{y}})^\top = \sum_r s_r \, \gvect{\phi}_r \gvect{\phi}_r^\top
$$ (kern-basis-eq-eof)

This is Mercer's formula again, at ten depths and with the kernel that the data show. We keep the first $R$ patterns. What is left over, we call noise, with the same size at each depth [@tipping1999].

::::{figure}
:label: fig-kern-basis-modes

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "modes",
  "alt": "On the left three patterns against depth. The first is warm at 10 metres and fades until 50. The second is warm at 10 metres and cold at 20 and 30. The third is warm at 30 and 50 metres. On the right the matrix of correlations between the depths, strong between neighbours in the upper part and close to zero for the others"
}
:::

Take away one pattern after the other.
::::

You can read the three patterns like a story:

- The **first** one is the summer. Everything down to 30 m gets warmer, most of all at the top. It holds 90 % of the variance.
- The **second** one is how sharp the layer is: a warm surface over cold water at 20 and 30 m, or, with the other sign, the same heat mixed down by the wind.
- The **third** one is a layer that goes deeper, with warm water at 30 and 50 m. This is the late autumn.

Together they hold 99.3 % of the variance, and 0.14 °C is left as noise.

No one told this kernel about doublings of the depth, or that the deep water is quiet. **It is not stationary, and we didn't have to say how.** The price is that it only knows these ten depths, and it knows nothing about a place where nobody measured before.

(kern-basis-step-6)=
### Step 6: Other features, the same kernel

One warning, before you read too much into a pattern. The features of a kernel are not unique. Turn them by any angle, $\gvect{\phi} \to \mat{Q} \gvect{\phi}$ with $\mat{Q}^\top \mat{Q} = \mat{I}$, and the kernel stays the same:

$$
(\mat{Q} \gvect{\phi}(\vect{x}))^\top (\mat{Q} \gvect{\phi}(\vect{x}')) = \gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')
$$ (kern-basis-eq-turn)

::::{figure}
:label: fig-kern-basis-rotate

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "rotate",
  "alt": "On the left two features, two curves over a year that change with the angle. On the right their kernel, a curve that stays the same"
}
:::

Turn the two features. The left picture changes, and the right one doesn't.
::::

So the fit, the forecast and the error bars can't tell you which features are "the true ones". Our three patterns are special only because we asked for right angles and for the largest one first. Nature has not promised to follow this rule.

What *is* unique? For a stationary and continuous kernel it is the spectrum, and this is where [the next page](#kern-spectrum) starts.

(kern-basis-solved)=
### Running example: The whole profile from two thermometers

Now we use the patterns. For each later cruise we see 10 m and 50 m, solve a system with two unknowns, and get the other eight depths.

::::{figure}
:label: fig-kern-basis-profile

:::{anywidget} figures/basis.mjs
:css: figures/start.css

{
  "figure": "profile",
  "alt": "Temperature against depth on a cruise in October 2003. Two black dots at 10 and 50 metres are seen, eight open circles are hidden. The blue curve from three patterns passes closer to the hidden readings at 20 and 30 metres than the orange curve of the RBF"
}
:::

Go through all 51 cruises. In some of them, both methods miss the warm layer.
::::

| Method | Error at the eight hidden depths |
|:--|--:|
| The mean profile | 1.01 °C |
| A straight line over doublings, constant below 50 m | 0.81 |
| RBF over doublings | 0.70 |
| RBF over doublings, with an amplitude that fades | 0.71 |
| 1 pattern | 0.79 |
| 2 patterns | 0.66 |
| 3 patterns | **0.61** |
| 5 patterns | 0.61 |

**Three patterns are better than the RBF**, on 32 of 51 cruises. They have seen what usually lies between 10 and 50 m. The RBF only knows that near depths are alike.

**But two thermometers are not many.** Almost all of the error is at 20 and 30 m, where the lower edge of the warm layer goes up and down. Look at late September 2004: at 20 m it was still nearly as warm as at the top, and neither method could know. A third thermometer at 20 m would help: the error of the other seven depths goes from 0.41 to 0.32 °C.

**How many patterns?** We can ask without looking at the later cruises. Leave out one old profile, learn the patterns from the others, and guess it: 0.61, 0.56, 0.55, 0.54 °C for one to four patterns, and then nothing changes any more. So take three or four, and don't worry.

:::{dropdown} Code: patterns, and a profile from two depths

```python
R, seen = 3, jnp.array([0, 3])  # 10 m and 50 m
hidden = jnp.setdiff1d(jnp.arange(10), seen)
middle = old.mean(0)

# by hand: eigenvectors of the covariance of the profiles
_, d, shape = jnp.linalg.svd(old - middle, full_matrices=False)
variance = d**2 / len(old)
noise = variance[R:].mean()
K = (shape[:R].T * (variance[:R] - noise)) @ shape[:R]
print(100 * variance[:R].sum() / variance.sum(), jnp.sqrt(noise))  # 99.3 %, 0.14 °C

A = K[jnp.ix_(seen, seen)] + noise * jnp.eye(2)
guess = middle + (K[:, seen] @ jnp.linalg.solve(A, (new - middle)[:, seen].T)).T
print(rms((guess - new)[:, hidden]))  # 0.61

# today (functax and kernellib): the input is the number of the depth
patterns, _ = eof_basis(jnp.asarray(old - middle), R)
root = jnp.sqrt(variance[:R] - noise)
k = kl.FeatureKernel(lambda i: patterns[i[0].astype(int)] * root)
depth = jnp.arange(10.0)[:, None]
A = kl.to_operator(k, depth[seen], noise=noise)
solve = jax.vmap(lambda v: gaussx_linalg.solve(A, v))
same = middle + solve(jnp.asarray((new - middle)[:, seen])) @ k(depth[seen], depth)
print(largest(same, guess) < 1e-9)  # True
```
:::

(kern-basis-cost)=
## What it costs

A kernel with $R$ features has a matrix $\mat{K} = \mat{\Phi} \mat{\Phi}^\top$ of rank $R$. We never have to build it. We solve for the $R$ weights instead of the $N$ readings, which costs $N R^2 + R^3 / 3$ operations and not $N^3 / 3$. **Numbers check.** For a million readings and 100 features, this is $10^{10}$ operations and not $3 \times 10^{17}$ ✓.

This is why people use sines even if they really want an RBF. In one dimension a few dozens are enough. In $d$ dimensions you need all combinations, so 20 sines on each axis become 400 in two dimensions and 8,000 in three.

(kern-basis-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-basis-a1), the list is long enough | the function does something that is not on the list | tiny error bars, and residuals with a clear shape | more features, or add a short [Matérn](#kern-combine-step-1) for the rest |
| The box is wide enough | data are close to the wall | the fit goes to the mean at the edge | move the wall by three lengths |
| [A2](#kern-basis-a2), new data look like the old | another place, or another climate | some later profiles are bad, all with the same sign | learn the patterns again, or go back to a general kernel |

(kern-basis-which)=
## Which list to use

| You have | Use | Weights | In kernellib and functax |
|:--|:--|:--|:--|
| a period that you know: tide, day, year | waves | Bessel, or your own | `PeriodicFeatures` |
| a stationary kernel, one or two dimensions, many readings | sines on a wide box | the spectral density | `LaplaceEigenfunctionFeatures` |
| functions from a theory: polynomials, normal modes | these functions | the projection, with all entries | `FeatureKernel`, `functax.basis` |
| many old examples of the same thing | their patterns | their variances | `eof_basis` + `FeatureKernel` |
| a stationary kernel in many dimensions | waves with random frequencies | all equal | `RandomFourierFeatures`, on [the next page](#kern-spectrum) |

(kern-basis-chapter)=
## The rest of the chapter

The sines needed a weight for each frequency, and we took it from a formula. [The next page](#kern-spectrum) starts from this side. We put weights on frequencies, as we like, and look at which kernel comes out: one spike, one bump, many bumps, or a long tail.

(kern-basis-reference)=
## Words and symbols

{term}`Stationary`, {term}`periodic kernel` and {term}`Matérn` are explained on [page 2.1](#kern-base-reference). New here are:

:::{glossary}
Spectral density
: How much of a stationary kernel sits at each frequency. High at slow frequencies for a smooth kernel.

EOF
: Empirical orthogonal function. An eigenvector of the covariance of old data, so a pattern in which the data often differ from their mean.

Rank
: The number of independent rows of a matrix. A kernel with $R$ features never has a matrix of a higher rank than $R$.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$, $R$ | old profiles, depths, features | — | — |
| $\gvect{\phi}$, $\mat{\Phi}$ | features, and their matrix for all readings | $\to \mathbb{R}^{R}$, $\mathbb{R}^{N \times R}$ | — |
| $w_r$, $\mat{S}$, $s_r$ | weights of a function, their covariance, their variances if they are independent | $\mathbb{R}$, $\mathbb{R}^{R \times R}$, $\mathbb{R}$ | °C, °C², °C² |
| $K$, $q_j$, $I_j$ | number of waves, weight of wave $j$, Bessel function | — | — |
| $L$, $\omega_j$, $S(\omega)$ | half of the box, frequency of sine $j$, spectral density | $\mathbb{R}$ | unit of $x$, 1/unit, unit |
| $\vect{y}_n$, $\bar{\vect{y}}$ | a profile, the mean profile | $\mathbb{R}^{D}$ | °C |
| $\mat{Q}$ | a rotation | $\mathbb{R}^{R \times R}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-three-patterns/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-three-patterns).

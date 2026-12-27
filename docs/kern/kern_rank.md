---
title: "3.2 · How much does it hold?"
subtitle: "Kernel tutorials · before you use it"
short_title: "3.2 How much does it hold?"
description: "A kernel matrix of 3,000 readings has 3,000 patterns, but most of them drown in the noise. We count the patterns that survive, see why smooth kernels have few of them and rough ones many, and use the count to make a world map with a fraction of the work."
label: "kern-rank"
date: "2026-12-27"
keywords: ["kernel", "eigenvalues", "effective dimension", "degrees of freedom", "rank", "Nyström", "low rank", "leverage", "sea surface temperature", "ERSST", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  ERSST: Extended Reconstructed Sea Surface Temperature, a monthly world map made by NOAA from ships and buoys
  EOF: Empirical orthogonal function, a pattern learned from many maps
---

+++ {"part": "abstract"}

In this tutorial we count how much a kernel can hold. We read the sea temperature at 3,000 places, with noise, and make a world map with three different kernels. The three maps are equally good. But one kernel uses 260 patterns for it, and another one 909. We see where these numbers come from: the eigenvalues of the matrix, compared with the noise. The count tells us how many of our readings are really new information, how wide the error bars are, and how much of the matrix we can throw away.

+++

(kern-rank-problem)=
## The problem

A kernel matrix is large. With 3,000 readings it has 9 million numbers, and to solve with it takes $N^3/3$ = 9 billion operations. With 30,000 readings it is a thousand times more. But neighbours tell us nearly the same, so there can't be 3,000 different things in it. **How many are there?**

### Running example: The sea in December, read by ships

We take the world map from [page 3.1](#kern-valid), how much warmer or colder than normal the sea was in December [@huang2017ersst]. Now we have more places, up to 3,000, and each reading is wrong by 0.5 °C. We add this noise ourselves. It is between what a drifting buoy and a ship would give.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings | $N$ | 100 to 3,000 | — |
| Noise of one reading | $\sigma_\varepsilon$ | 0.5 | °C |
| Cells of the sea |  | 10,988 | — |
| Decembers to choose the kernel, 2001 to 2010 |  | 10 | — |
| Decembers to test, 2011 to 2020 |  | 10 | — |

We use three kernels, and all of them get the points in space, so they are valid. For each one we choose the length $\ell$ and the size $s$ that give the best maps in the first ten years, from 1,000 readings:

| Kernel | Length | Size | Error with 3,000 readings |
|:--|--:|--:|--:|
| RBF | 1,000 km | 0.5 °C | 0.222 °C |
| Matérn 3/2 | 2,000 km | 0.8 °C | 0.218 °C |
| Matérn 1/2 | 5,000 km | 1.2 °C | 0.221 °C |

::::{figure}
:label: fig-kern-rank-maps

:::{anywidget} figures/rank.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A world map of the sea in December 2015 with a warm tongue along the equator in the Pacific, made by the RBF from 3,000 readings. The error is 0.22 degrees, and the kernel holds 260 patterns"
}
:::

December 2015. Go through the three kernels. The first two look nearly the same, and the last one is a bit rougher.
::::

By the error alone we can't say which one is better. But below the map you see another number, and there they are very different.

:::{dropdown} Code: download the map and read it at 3,000 places

It reads less than 1 MB and needs no login.

```python
import io
import urllib.request

import numpy as np

SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.csvp"
WHAT = "?ssta%5B(2015-12-15)%5D%5B(0.0)%5D%5B(-88):(88)%5D%5B(0):(358)%5D"
text = urllib.request.urlopen(SITE + WHAT, timeout=300).read().decode()
lat, lon, warmer = np.genfromtxt(
    io.StringIO(text), delimiter=",", skip_header=1, usecols=(2, 3, 4)
).T
sea = np.isfinite(warmer)
places, warmer = np.c_[lon, lat][sea], warmer[sea]  # longitude first
area = np.cos(np.deg2rad(places[:, 1]))
area = area / area.sum()

N, noise = 3000, 0.5
rng = np.random.default_rng(2015)
seen = rng.choice(len(places), N, replace=False, p=area)
read = warmer[seen] + noise * rng.normal(size=N)
print(len(places), read.std())
```
:::

(kern-rank-idea)=
## The idea

**ELI5: a choir in a loud room.** A choir has 3,000 singers, but they sing in a few voices. Some voices are loud and some are very soft. If somebody runs a machine in the same room, you only hear the voices that are louder than the machine. If you want to know how rich the music is, don't count the singers. Count the voices that you can hear. And a voice that you hear only half counts for a half.

The voices are the patterns of the matrix, their loudness is the eigenvalue, and the machine is the noise.

:::{prf:algorithm} Count what a kernel holds
**Input:** a kernel matrix $\mat{K}$ of $N$ places, and the variance of the noise $\sigma_\varepsilon^2$.

1. Compute the eigenvalues $\gamma_1 \ge \gamma_2 \ge \ldots$ of $\mat{K}$.
2. For each one, compute how much of it the fit keeps: $\gamma_j / (\gamma_j + \sigma_\varepsilon^2)$. This is nearly one for a loud pattern, and nearly zero for a soft one.
3. Add them up. This is the {term}`effective dimension` $d$.

**Output:** the number of patterns that the kernel holds. It is never more than $N$.
:::

(kern-rank-model)=
## What we assume

:::{prf:assumption} The noise is the same everywhere
:label: kern-rank-a1
:enumerator: A1

Each reading is wrong by the same amount $\sigma_\varepsilon$, and all errors are independent.
:::

:::{aside}
**A1 breaks** when a ship has a thermometer that always reads 0.3 °C too warm. Then its 100 readings share one error, and count for less.
:::

:::{prf:assumption} The kernel fits
:label: kern-rank-a2
:enumerator: A2

Length and size are about right for this sea.
:::

:::{aside}
**A2 breaks** without a warning. The count only knows the kernel, the places and the noise. It never looks at the readings.
:::

(kern-rank-step-1)=
### Step 1: A matrix is a sum of patterns

On [page 1.2](#kern-verbs-step-3) we split a matrix into its eigenvectors, and saw what the solve does with them. It is the same here, without taking the means out:

$$
\mat{K} = \sum_{j=1}^{N} \gamma_j \, \vect{u}_j \vect{u}_j^\top, \qquad
\hat{\vect{f}} = \sum_{j=1}^{N} \frac{\gamma_j}{\gamma_j + \sigma_\varepsilon^2} \, \vect{u}_j \, (\vect{u}_j^\top \vect{y})
$$ (kern-rank-eq-solve)

Each $\vect{u}_j$ has one number for each reading, and with the kernel we can continue it to all cells: $\phi_j(\vect{x}) = \vect{k}(\vect{x})^\top \vect{u}_j / \gamma_j$. So a pattern is a map.

::::{figure}
:label: fig-kern-rank-pattern

:::{anywidget} figures/rank.mjs
:css: figures/start.css

{
  "figure": "pattern",
  "alt": "The first pattern of the Matérn 3/2 kernel as a world map: one large blob over the whole Pacific. Its eigenvalue is 108, and the fit keeps all of it"
}
:::

Patterns of the Matérn 3/2, from 3,000 places. Go to higher numbers and see how they get finer.
::::

The first pattern is the whole Pacific. Number 10 has some blobs, and number 300 is a fine mosaic. **The kernel puts large patterns first and small ones last.** This is all it does: it says that the sea likes to be warmer or colder over large areas.

These are not EOFs. An EOF is learned from many maps, like NOAA's December maps, and would know El Niño. On [page 2.4](#kern-basis) we learned some from old profiles. These patterns here only know the shape of the sea and the kernel.

(kern-rank-step-2)=
### Step 2: Count the patterns that survive

The factor in front of each pattern says how much of it survives. We add them up [@zhang2005]:

$$
d = \sum_{j=1}^{N} \frac{\gamma_j}{\gamma_j + \sigma_\varepsilon^2} = \mathrm{tr} \big( \mat{K} (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \big)
$$ (kern-rank-eq-count)

In statistics it is called the *degrees of freedom* of a fit. With a line and its two numbers, it is two.

::::{figure}
:label: fig-kern-rank-fall

:::{anywidget} figures/rank.mjs
:css: figures/start.css

{
  "figure": "fall",
  "alt": "The eigenvalues of the three kernels, from large to small, on scales with powers of ten. The Matérn 1/2 starts highest and falls slowly, the RBF starts lowest and falls off a cliff after 200. A dashed line marks the noise"
}
:::

December 2015. Move the noise, and see where it cuts the three curves. Then take fewer readings.
::::

With 3,000 readings the RBF holds 260 patterns, the Matérn 3/2 holds 350, and the Matérn 1/2 holds 909.

This is not the same as the number of patterns above the dashed line. For the RBF there is nearly no difference, 257 and 260. But the Matérn 1/2 has only 512 patterns above it. The other 400 come from more than two thousand soft patterns, and each one of them gives a small part.

Now make the noise smaller. The RBF gets some more patterns, but not many, because its curve is so steep. For the Matérn 1/2 the number grows quickly. **There is no "rank of a kernel" without a noise.** In exact numbers all three matrices have all 3,000 patterns.

:::{dropdown} Code: count the patterns

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

R = 6.371  # radius of the Earth, 1,000 km
X, y = jnp.asarray(places[seen]), jnp.asarray(read)
kernels = {
    "RBF": 0.5**2 * kl.Chordal(kl.RBF(lengthscale=1.0), radius=R),
    "Matérn 3/2": 0.8**2 * kl.Chordal(kl.Matern(lengthscale=2.0, nu=1.5), radius=R),
    "Matérn 1/2": 1.2**2 * kl.Chordal(kl.Matern(lengthscale=5.0, nu=0.5), radius=R),
}
for name, k in kernels.items():
    gamma = jnp.linalg.eigvalsh(k(X, X))[::-1]
    print(name, float((gamma / (gamma + noise**2)).sum()))  # 260, 350, 909
```
:::

(kern-rank-step-3)=
### Step 3: The smoothness sets how fast they fall

Why are the three so different? We know it already from the [weights on the globe](#kern-valid-step-4). A wave of degree $n$ comes in $2n + 1$ versions, so up to degree $n$ there are about $n^2$ patterns. The pattern with number $j$ has a degree of about $\sqrt{j}$. And for a Matérn with smoothness $\nu$ the weight of each wave falls like $n^{-(2 \nu + 2)}$. Put together:

$$
\gamma_j \propto j^{-(\nu + 1)}
$$ (kern-rank-eq-fall)

The RBF falls faster than any power.

| Kernel | Theory | Measured, patterns 300 to 1,000 | Pattern 1,000 compared to pattern 300 |
|:--|--:|--:|--:|
| Matérn 1/2 | $j^{-1.5}$ | $j^{-1.4}$ | 5 times smaller |
| Matérn 3/2 | $j^{-2.5}$ | $j^{-2.5}$ | 20 times smaller |
| RBF | faster than any power | | 13,000 times smaller |

**Smooth kernels hold few patterns, and rough kernels hold many.** This is on a surface. For a time series the powers are $j^{-(2 \nu + 1)}$, so everything falls faster. With many inputs it is the other way around, and the eigenvalues fall very slowly.

(kern-rank-step-4)=
### Step 4: More readings, or more patterns?

What happens if we send more ships? Each new reading can do two things: it can show us a new pattern, or it can make the noise smaller for the patterns that we have already.

::::{figure}
:label: fig-kern-rank-grow

:::{anywidget} figures/rank.mjs
:css: figures/start.css

{
  "figure": "grow",
  "alt": "On the left the number of patterns against the number of readings for the three kernels, all below the dashed line of one pattern for each reading, and getting flatter. On the right the error of the map, which falls from 0.52 to 0.22 degrees in the same way for all three"
}
:::

The count is for December 2015, and the errors are the mean of ten Decembers. On the dashed line, each reading would be a new pattern.
::::

| Readings | RBF | Matérn 3/2 | Matérn 1/2 |
|--:|--:|--:|--:|
| 100 | 42 | 50 | 61 |
| 1,000 | 177 | 206 | 392 |
| 3,000 | 260 | 350 | 909 |

With 100 readings, about every second one is a new pattern. With 3,000 readings and the Matérn 3/2 only 12 % are new. The rest of the work goes into averaging. From 1,000 to 3,000 readings, the RBF gets 1.5 times more patterns, and the Matérn 1/2 gets 2.3 times more.

For the design of a network this ratio $d / N$ is useful. **If it is close to one, your stations are far apart, and each new one shows something new. If it is close to zero, a better thermometer helps as much as more stations.**

It also has a direct meaning for the error bars. The mean variance of the fit at the places of the readings is exactly

$$
\frac{1}{N} \sum_{n=1}^{N} v_n = \sigma_\varepsilon^2 \, \frac{d}{N}
$$ (kern-rank-eq-variance)

**Numbers check.** With 3,000 readings, over the ten Decembers:

| Kernel | $\sigma_\varepsilon \sqrt{d / N}$ | The real error there |
|:--|--:|--:|
| RBF | 0.15 °C | 0.21 °C |
| Matérn 3/2 | 0.17 °C | 0.20 °C |
| Matérn 1/2 | 0.28 °C | 0.22 °C |

The real errors are nearly the same, but the kernels don't believe the same. The RBF is too sure of itself, because it doesn't know that there are fine patterns. The Matérn 1/2 is too careful, because it expects more of them than there are. The Matérn 3/2 is closest. So here is a difference between our three kernels after all. We can only see it because we know the true map.

(kern-rank-step-5)=
### Step 5: Throw the rest away

If only some hundred patterns survive, we don't need the other thousands. There are three ways to keep less:

1. **The largest patterns.** Compute all eigenvectors and keep the first $M$. This is the best summary of the matrix, but you had to compute all of them first.
2. **Bumps at some of the places.** Choose $M$ places, and only use functions that are sums of bumps there. All 3,000 readings are still used. This is called {term}`Nyström <Nyström method>` [@williams2001nystrom], and the cost grows with $N M^2$ instead of $N^3$.
3. **Some of the readings.** Just drop the others.

::::{figure}
:label: fig-kern-rank-less

:::{anywidget} figures/rank.mjs
:css: figures/start.css

{
  "figure": "less",
  "alt": "The error of the map against the number that we keep, for the Matérn 3/2. With the largest patterns the error reaches its final value of 0.22 at 300 to 500, with bumps at 500 to 1,000. With only some of the readings it falls slowly and is still at 0.29 with 1,000"
}
:::

The mean of ten Decembers. The vertical line is the count from Step 2. Compare the three kernels.
::::

| Matérn 3/2, error in °C | 100 | 300 | 500 | 1,000 | all |
|:--|--:|--:|--:|--:|--:|
| The largest patterns | 0.32 | 0.23 | 0.22 | 0.22 | 0.22 |
| Bumps at some places | 0.36 | 0.26 | 0.23 | 0.22 | 0.22 |
| Only some readings | 0.53 | 0.41 | 0.35 | 0.29 | 0.22 |

**Keep all the readings, and few patterns.** The readings are what makes the noise smaller. With 500 readings the error is 0.35 °C, but with all readings and bumps at 500 places it is 0.23.

And how many do we need? With the largest patterns, $M = d$ is enough. With bumps at random places, take two to three times $d$ for the smooth kernels. For the Matérn 1/2, $M = d$ is already enough for the map, and even 300 patterns are not bad. It holds 909 patterns, but most of them are fine details that are not in this sea.

(kern-rank-solved)=
### Running example: The same map with less work

We make the map of 2015 again, with the Matérn 3/2, all 3,000 readings and bumps at 700 places. This is two times the count of 350.

:::{dropdown} Code: the map from 700 places

```python
every, truth = jnp.asarray(places), jnp.asarray(warmer)
k, middle = kernels["Matérn 3/2"], y.mean()


def error(guess):
    return float(jnp.sqrt((area * (guess - truth) ** 2).sum()))


# everything: 3,000 weights
A = kl.to_operator(k, X, noise=noise**2)
full = middle + k(every, X) @ gaussx_linalg.solve(A, y - middle)
print(error(full))  # 0.21

# 700 features, and the same solve in the small form: 700 x 700
features = kl.NystromFeatures(700, jax.random.key(0)).fit(k, X)
F = features(X)
B = F.T @ F + noise**2 * jnp.eye(700)
weights = jnp.linalg.solve(B, F.T @ (y - middle))
less = middle + features(every) @ weights
print(error(less))  # 0.23
print(float(jnp.sqrt((area * (less - full) ** 2).sum())))  # 0.07
print(float(jnp.abs(less - full).max()))  # 0.5
```
:::

The error is 0.21 °C with everything, and 0.23 °C with 700 places. The two maps differ by less than 0.1 °C on the mean, and in the worst cell by 0.5 °C.

**Numbers check.** All: $3000^3 / 3 = 9 \times 10^9$ operations. Less: the features and the small matrix take $N M^2$ each, so $2 \cdot 3000 \cdot 700^2 = 2.9 \times 10^9$ ✓. This is 3 times less. For 3,000 readings nobody needs that. But with 100,000 readings the first number grows 37,000 times. The second one grows much less. By Step 3 the count of a Matérn 3/2 grows about like $N^{0.4}$, so we need 4 times more places, and the cost grows about 500 times.

(kern-rank-cost)=
## What it costs

| What | Operations | $N$ = 3,000 |
|:--|:--|--:|
| All eigenvalues, for the count | $\tfrac{4}{3} N^3$ | $3.6 \times 10^{10}$ |
| Solve with everything | $\tfrac{1}{3} N^3$ | $9 \times 10^9$ |
| Bumps at $M$ = 700 places, with features | $2 N M^2 + \tfrac{2}{3} M^3$ | $3.2 \times 10^9$ |

So the count costs more than what you want to save! In practice you don't compute it exactly. Take some thousand readings, count, and use Step 3 to guess how it grows. Or increase $M$ until the map doesn't change any more.

(kern-rank-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-rank-a1), independent noise | one instrument, many readings | the count is too large, the error bars too narrow | give each instrument its own [offset](#kern-combine) |
| [A2](#kern-rank-a2), the kernel fits | a wrong length or smoothness | a count that is wrong, with no warning | compare the error bars with hidden readings |
| Patterns are large | a short length: a front, an eddy | the eigenvalues don't fall, and nothing can be thrown away | use what the short length gives you: most of the matrix is zero, or [neighbours](#kern-ch17) |
| The places are spread evenly | dense along ship tracks, empty in the south | random places are nearly all on the tracks | `selection="rpcholesky"` in `NystromFeatures` |

One more warning about our example. The true map is itself a product: NOAA makes it from a limited number of patterns, and it has no details below some hundred kilometres. The real sea has fronts and eddies, and there you would need many more patterns.

(kern-rank-which)=
## What to do with the count

| You see | It means | Do |
|:--|:--|:--|
| $d$ is close to $N$ | each reading is alone, or the noise is too small | check the length and the noise. A low-rank method will not help |
| $d$ is much smaller than $N$ | many readings say the same | [low rank](#kern-ch17), with $M$ of two or three times $d$ |
| $d$ is below 10 | a very stiff fit | perhaps a few [features](#kern-basis) by hand do the same |
| $d$ changes a lot with the noise | a rough kernel | don't choose $M$ by the count alone, look at the error |

(kern-rank-chapter)=
## The rest of the chapter

We know now if a kernel is valid and how much it holds. The length made the first one break, and together with the smoothness it sets the count on this page. We chose it with ten years of true maps. [The next page](#kern-ch3) asks what to do if you don't have them: how far does a kernel reach, and can we choose this without trying?

(kern-rank-reference)=
## Words and symbols

{term}`Kernel PCA` is explained on [page 1.2](#kern-verbs-reference), and {term}`EOF` and {term}`rank` on [page 2.4](#kern-basis-reference). New here are:

:::{glossary}
Effective dimension
: How many patterns of a kernel matrix survive the noise. It is also called the effective degrees of freedom, or the effective rank.

Nyström method
: A summary of a kernel matrix by the kernel at some chosen places. All readings are still used.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | readings, patterns or places that we keep | — | — |
| $\mat{K}$ | kernel matrix of the readings | $\mathbb{R}^{N \times N}$ | °C² |
| $\gamma_j$, $\vect{u}_j$ | eigenvalue and eigenvector number $j$ | $\mathbb{R}$, $\mathbb{R}^{N}$ | °C², — |
| $\phi_j$ | the pattern as a map | $\to \mathbb{R}$ | — |
| $\sigma_\varepsilon$ | noise of one reading | $\mathbb{R}$ | °C |
| $d$ | effective dimension | $[0, N]$ | — |
| $v_n$ | variance of the fit at reading $n$ | $\mathbb{R}$ | °C² |
| $\nu$ | smoothness of a Matérn | $\mathbb{R}$ | — |
| $n$ | degree of a wave on the globe | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-ocean-patterns/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-ocean-patterns).

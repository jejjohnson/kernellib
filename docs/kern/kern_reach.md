---
title: "3.3 · How far does it reach?"
subtitle: "Kernel tutorials · before you use it"
short_title: "3.3 How far does it reach?"
description: "The length is the one number of a kernel that matters most. There are quick rules that take it from the places alone, and scores that also look at the readings. On a world map of the sea temperature, the most popular rule loses most of what a kernel can give. We see why, when the rules work, and what to do with a different length for each column."
label: "kern-reach"
date: "2026-12-27"
keywords: ["kernel", "lengthscale", "bandwidth", "median heuristic", "Silverman", "kernel alignment", "leave-one-out", "ARD", "sea surface temperature", "ERSST", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  ERSST: Extended Reconstructed Sea Surface Temperature, a monthly world map made by NOAA from ships and buoys
  ARD: Automatic relevance determination, one length for each column of the input
---

+++ {"part": "abstract"}

In this tutorial we choose the length of a kernel without fitting a model. We read the sea temperature at 1,000 places and want the map in between. First we try the quick rules, which only look at where the places are. The most popular one, the median distance, gives a length of 8,900 km and a very bad map. Others are good, but some of them only by luck. Then we look at the readings, too: with the alignment, which costs almost nothing, and by leaving each reading out. At the end we crowd most readings into one corner, and give each direction its own length.

+++

(kern-reach-problem)=
## The problem

Every kernel of the last pages had a length, and we chose it by hand, by the evidence, or even with ten years of true maps. The length says how far a reading reaches. If it is too short, the map falls back to the mean between the ships. If it is too long, everything is smeared out. Many programs choose it for you with a rule, and don't even tell you. **What do these rules do, and can we trust them?**

### Running example: The sea in December, once more

We take the same world map as on [page 3.1](#kern-valid) and [page 3.2](#kern-rank): how much warmer or colder than normal the sea was in December [@huang2017ersst]. Each reading has a noise of 0.5 °C, which we add ourselves.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings | $N$ | 100, 300, 1,000 | — |
| Noise of one reading | $\sigma_\varepsilon$ | 0.5 | °C |
| Decembers, 2011 to 2020 |  | 10 | — |
| Lengths that we try | $\ell$ | 25, from 200 to 16,000 | km |

All kernels use the points in space, so they are valid. For the size of the kernel we take the simplest choice, the variance of the readings minus the noise, $s^2 = \mathrm{Var}[y] - \sigma_\varepsilon^2$.

::::{figure}
:label: fig-kern-reach-map

:::{anywidget} figures/reach.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A world map of the sea in December 2015 from 300 readings with the RBF and a length of 8,700 km. It is a pale blur with one warm half and one cold half. The error is 0.58 degrees"
}
:::

December 2015, with 300 readings. This is about the length that the median rule gives. Make it shorter and shorter, and watch when El Niño appears and when it breaks into spots. It computes when you let the slider go.
::::

:::{dropdown} Code: download the map and read it at 1,000 places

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

N, noise = 1000, 0.5
rng = np.random.default_rng(2015)
seen = rng.choice(len(places), N, replace=False, p=area)
read = warmer[seen] + noise * rng.normal(size=N)
print(len(places), read.std())
```
:::

(kern-reach-idea)=
## The idea

**ELI5: how far can you hear a bell?** You want to know how far the sound of a village bell carries. One person takes a map, measures the distances between all houses, and says "the typical distance is 8 km, so the bell carries 8 km". This is quick, but this person has never listened to the bell. Another one goes from house to house and asks who can hear it. This takes longer, but it is an answer to your question.

The first person is a rule. The second one is a score.

:::{prf:algorithm} Choose a length
**Input:** places $\vect{x}_n$, readings $y_n$, a kernel.

1. Take a start value from a rule that looks at close neighbours ([Step 1](#kern-reach-step-1)).
2. Make a grid around it, from ten times shorter to ten times longer.
3. For each length, compute a score that looks at the readings ([Step 2](#kern-reach-step-2) or [Step 3](#kern-reach-step-3)).
4. Take the best one. If it is at the end of the grid, make the grid longer. If the curve is flat, any length there will do.

**Output:** a length, and how much it matters.
:::

(kern-reach-model)=
## What we assume

:::{prf:assumption} One length for the whole sea
:label: kern-reach-a1
:enumerator: A1

The sea reaches equally far everywhere and in all directions.
:::

:::{aside}
**A1 breaks** along the equator, where El Niño is long from east to west and thin from north to south. We look at this in [Step 5](#kern-reach-step-5).
:::

:::{prf:assumption} We know the noise
:label: kern-reach-a2
:enumerator: A2

We know $\sigma_\varepsilon$ before we start.
:::

:::{aside}
**A2 breaks** often. Then the noise has to be chosen together with the length, because a short length and a small noise can explain the same readings as a long length and a large noise.
:::

(kern-reach-step-1)=
### Step 1: Rules that look at the places

These are the common rules. None of them needs the readings.

| Rule | What it says | Made for |
|:--|:--|:--|
| Median distance | the median over all pairs of places | comparing two samples, with [kernel tests](#kern-verbs-step-1) |
| Nearest 1 % | for each place the distance to its neighbour number $N/100$, and then the median | local methods |
| Silverman, Scott | $\hat\sigma \, N^{-1/(D + 4)}$, with a constant close to one [@silverman1986] | the density of a normal distribution |

$\hat\sigma$ is the standard deviation of the inputs, and $D$ the number of columns. Here the columns are the three coordinates in space.

::::{figure}
:label: fig-kern-reach-rules

:::{anywidget} figures/reach.mjs
:css: figures/start.css

{
  "figure": "rules",
  "alt": "The error of the map against the length for the RBF, a valley with its lowest point of 0.30 degrees at 1,000 km. Three ways to choose the length are close to it. The median distance is far to the right, at 8,900 km, with an error of 0.53"
}
:::

The mean of ten Decembers. Compare the kernels, and then take fewer readings.
::::

| 1,000 readings | Length | Error, RBF | Error, Matérn 3/2 | Error, Matérn 1/2 |
|:--|--:|--:|--:|--:|
| Median distance | 8,900 km | 0.53 | 0.45 | 0.35 |
| Nearest 5 % | 2,600 km | 0.39 | 0.32 | 0.31 |
| Nearest 1 % | 1,100 km | 0.30 | 0.30 | 0.30 |
| Silverman | 1,300 km | 0.31 | 0.30 | 0.30 |
| The best one for the true map | 1,000 to 1,600 km | 0.30 | 0.30 | 0.30 |

**The median distance is a very bad choice here.** And we can see why. The median distance between two places on the sea is 8,900 km, because this is how large the Earth is. It has nothing to do with how far the temperature reaches. With 100 or 1,000 readings you get the same number. **The median measures your domain, and not your function.**

Silverman's rule is good, but this is luck. It also starts from the size of the Earth ($\hat\sigma$ is about 3,600 km), and then the power of $N$ makes it shorter. In another ocean with small eddies it would give the same 1,300 km, and there it would be wrong.

The nearest 1 % is a rule with some sense behind it: the length must reach some neighbours, or else we can't average. But if the places are spread evenly, it also measures the domain. **Numbers check.** The sea has 361 million km², and 1 % of it is a circle with a radius of $\sqrt{3.61 / \pi}$ = 1.07 thousand km ✓. So it says 1,100 km for any function on this sea. It fits our sea in December, and this is luck, too.

**Look at the kernels, too.** With the Matérn 1/2 the same bad length costs much less: 0.35 instead of 0.53. A rough kernel looks at its close neighbours even if the length is long. The smoother the kernel, the more the length matters. So if you have to use a rule and can't check it, don't use it with an RBF.

:::{dropdown} Code: the rules

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
from kernellib.functional import lonlat_to_unit

jax.config.update("jax_enable_x64", True)

R = 6.371  # radius of the Earth, 1,000 km
X, y = jnp.asarray(places[seen]), jnp.asarray(read)
points = R * lonlat_to_unit(X)

globe = dict(metric="chordal", radius=R)
print(float(kl.estimate_lengthscale(X, "median", **globe)))  # 8.9
print(float(kl.estimate_lengthscale(X, "median", percent=0.01, **globe)))  # 1.1
print(float(kl.estimate_lengthscale(points, "silverman")))  # 1.3
```
:::

(kern-reach-step-2)=
### Step 2: Ask the readings, the cheap way

A good kernel says that two places are similar when their readings are similar. We can measure this directly. For two readings we use the product $z_n z_m$, with $z_n = y_n - \bar{y}$: it is large if both are warm or both are cold. Then we compare the two tables like two vectors, with the angle between them. This is the {term}`alignment` [@cristianini2002]:

$$
A(\ell) = \frac{\langle \mat{K}, \, \vect{z} \vect{z}^\top \rangle}{\lVert \mat{K} \rVert \, \lVert \vect{z} \vect{z}^\top \rVert}
= \frac{\vect{z}^\top \mat{K} \vect{z}}{\lVert \mat{K} \rVert \, \lVert \vect{z} \rVert^2}
$$ (kern-reach-eq-align)

We need no solve and no noise, only sums. If you take out the means of the rows and columns of $\mat{K}$ first, it is called centred alignment, or CKA.

The number itself is small here, around 0.07 at its best with 1,000 readings. This is normal: $\vect{z} \vect{z}^\top$ is only one pattern plus a lot of noise. Only the place of the maximum counts.

(kern-reach-step-3)=
### Step 3: Ask the readings, the good way

What we really want is a good guess at a place that we have not seen. So hide a reading, guess it from the others, and do this for all of them. This is {term}`leave-one-out` from [page 2.1](#kern-base). We don't need $N$ fits for it, because one inverse gives all errors at once. In $\mat{K}$ is the size $s^2$ now, and we keep the mean and the size of all readings:

$$
y_n - \hat{f}_{-n}(\vect{x}_n) = \frac{\alpha_n}{\big[ (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \big]_{nn}}, \qquad
\vect{\alpha} = (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{z}
$$ (kern-reach-eq-loo)

::::{figure}
:label: fig-kern-reach-scores

:::{anywidget} figures/reach.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "On the left two valleys over the length: the error at the hidden cells and above it the leave-one-out error, with the lowest points at the same length of 1,000 km. On the right the two alignments, with a maximum a bit further to the right"
}
:::

The mean of ten Decembers. The dots are the best lengths. Try the crowded places after you have read Step 4.
::::

The leave-one-out error lies higher than the real one, because it compares with readings that have noise. **Numbers check.** $\sqrt{0.30^2 + 0.5^2}$ = 0.58 °C, and the lowest point is at 0.58 ✓. But the two valleys have their lowest points at the same length.

And now in each December alone, since you only have one:

| RBF, error in °C | 100 readings | 300 readings | 1,000 readings |
|:--|--:|--:|--:|
| Median distance | 0.574 | 0.552 | 0.534 |
| Nearest 1 % | **0.516** | **0.415** | 0.302 |
| Alignment | 0.538 | 0.425 | 0.310 |
| Alignment, centred | 0.547 | 0.432 | 0.325 |
| Leave one out | 0.542 | 0.417 | **0.301** |
| The best one for the true map | 0.512 | 0.413 | 0.301 |

**With many readings, leave one out.** With 1,000 the map is as good as with the length that is best for the true map. The alignment is a bit worse and costs less. In a single year it can be further away: in the code below, for 2015, it takes 2,000 km and leave-one-out 1,100.

**With 100 noisy readings, be careful.** Here the scores jump around: in one year leave-one-out takes 600 km, and in another one 9,300 km. The nearest 1 % wins, but only because its 1,000 km happen to fit here. If you know something about your sea, use it now. A score needs enough readings to have an opinion. If you have more Decembers, choose one length for all of them together.

:::{dropdown} Code: alignment and leave-one-out on a grid

```python
z = y - y.mean()
size2 = z.var() - noise**2
start = kl.estimate_lengthscale(X, "median", percent=0.01, **globe)
grid = kl.lengthscale_grid(start, decades=1.0, n_points=25)


def bell(ell):
    return kl.Chordal(kl.RBF(lengthscale=ell), radius=R)


def left_out(ell):
    A = kl.to_operator(size2 * bell(ell), X, noise=noise**2)
    inverse = gaussx_linalg.inv(A).as_matrix()
    return jnp.sqrt(jnp.mean((inverse @ z / jnp.diag(inverse)) ** 2))


Z = z[:, None]
aligned = [float(kl.kernel_alignment(bell(e), kl.Linear(), X, Z)) for e in grid]
centred = [float(kl.cka(bell(e), kl.Linear(), X, Z)) for e in grid]
wrong = [float(left_out(e)) for e in grid]
print(grid[int(np.argmax(aligned))])  # 2.0
print(grid[int(np.argmax(centred))])  # 2.9
print(grid[int(np.argmin(wrong))], min(wrong))  # 1.1, 0.61
```
:::

(kern-reach-step-4)=
### Step 4: Crowd the places

Our places were spread evenly. Real ones never are. So we now put 60 % of the 1,000 readings into the North Atlantic, and spread the others over the rest.

::::{figure}
:label: fig-kern-reach-crowded

:::{anywidget} figures/reach.mjs
:css: figures/start.css

{
  "figure": "crowded",
  "alt": "A world map with 1,000 dots. The North Atlantic is full of them, and the other oceans have only a few"
}
:::

December 2015. The lengths below are the median of ten Decembers, for the Matérn 3/2.
::::

| Matérn 3/2 | Even: length | Even: error | Crowded: length | Crowded: error |
|:--|--:|--:|--:|--:|
| Median distance | 8,900 km | 0.45 | 6,900 km | 0.46 |
| Nearest 1 % | 1,100 km | 0.30 | **440 km** | **0.45** |
| Silverman | 1,300 km | 0.30 | 1,100 km | 0.35 |
| Alignment | 1,200 km | 0.30 | 720 km | 0.39 |
| Leave one out | 1,200 km | 0.30 | 1,400 km | 0.35 |
| The best one for the true map | 1,400 km | 0.30 | 1,400 km | 0.35 |

The sea has not changed, so the best length is still about 1,400 km. But the rule of the nearest 1 %, our winner until now, only sees the crowd, and says 440 km. For the rest of the world this is much too short. The alignment has the same problem in a weaker form, since most of the close pairs are in the crowd.

**For the Matérn 3/2, leave-one-out still finds the right length.** For the RBF it takes 860 km instead of 1,100, with an error of 0.36 instead of 0.35. This is a small loss, but here Silverman's rule would have been a bit better. The kernel itself knows which readings are neighbours, so a crowd counts for less. But also here be careful: most readings that we leave out are in the crowd, with many neighbours. If the North Atlantic had another length than the other oceans, we would get the one of the North Atlantic.

(kern-reach-step-5)=
### Step 5: A length for each column

A kernel can have its own length for each column of the input. This is called ARD, and [page 2.3](#kern-input) has shown how it works. The rules can do this too: they take each column alone.

If the columns have different units, you need this. Depth in metres and time in days can't share a length. Then the rule for each column is a reasonable start.

But don't expect the rules to find out which direction is important. In our example the three columns are the coordinates in space, and the median rule gives 3,800, 3,600 and 3,600 km. So it says that all directions are the same. This is true for the *places*. For the temperature we stretch the Earth along its axis before we measure distances. A stretch of 2 means that the reach in this direction is half as long.

::::{figure}
:label: fig-kern-reach-stretch

:::{anywidget} figures/reach.mjs
:css: figures/start.css

{
  "figure": "stretch",
  "alt": "The error of the map against the stretch along the axis of the Earth. It falls from 0.317 at 0.5 to 0.290 at 2, and rises again to 0.306 at 4"
}
:::

The Matérn 3/2 with 1,000 even readings. For each stretch, the length is chosen by leave-one-out.
::::

The best stretch is between 1.5 and 2. So the sea reaches about 1.8 times further from east to west than from north to south, at least near the equator. It makes sense, because winds and currents go around the Earth. But the gain is small: from 0.297 to 0.290 °C. Each length more is one more thing that you have to choose. **Give a column its own length if the units are different, or if the gain is worth it.**

(kern-reach-solved)=
### Running example: Two maps

We make the map of 2015 two times, with 1,000 readings and the RBF. Once with the default of many programs, and once with our choice.

:::{dropdown} Code: two maps

```python
every, truth = jnp.asarray(places), jnp.asarray(warmer)


def error(ell):
    k = size2 * bell(ell)
    A = kl.to_operator(k, X, noise=noise**2)
    guess = y.mean() + k(every, X) @ gaussx_linalg.solve(A, z)
    return float(jnp.sqrt((area * (guess - truth) ** 2).sum()))


print(error(kl.estimate_lengthscale(X, "median", **globe)))  # 0.57
print(error(grid[int(np.argmin(wrong))]))  # 0.32
print(float(jnp.sqrt((area * (y.mean() - truth) ** 2).sum())))  # 0.77, the mean
```
:::

The mean of the readings alone has an error of 0.77 °C in this strong El Niño. With the median distance the kernel only gets to 0.57, and with leave-one-out to 0.32. The data, the kernel and the code are the same. **One number decides if the kernel is worth the trouble.**

(kern-reach-cost)=
## What it costs

| What | Operations | $N$ = 1,000, 25 lengths |
|:--|:--|--:|
| A rule from distances | $N^2 D$, once | $3 \times 10^6$ |
| Silverman | $N D$, once | $3 \times 10^3$ |
| Alignment | about $4 N^2$ for each length | $10^8$ |
| Leave one out | about $N^3$ for each length | $2.5 \times 10^{10}$ |

**Numbers check.** $25 \cdot 1000^3 = 2.5 \times 10^{10}$ ✓. It takes a few seconds. For 100,000 readings leave-one-out on everything is too much. Choose the length with a random sample of some thousand. In our example the best length for the RBF is about 1,000 km with 100, 300 and 1,000 readings.

(kern-reach-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-reach-a1), one length | fronts, coasts, depth | good in one region, bad in another one | change the [input](#kern-input) first, and then use one length |
| [A2](#kern-reach-a2), the noise is known | no information about the instrument | two valleys: short length with small noise, long length with large noise | a grid over both, or the [evidence](#kern-combine) |
| Many readings | $N$ = 100 with a lot of noise | the length jumps between years or samples | one length for many samples together |
| Errors are independent | a ship reads warm for a whole day | leave-one-out likes lengths that are too short | leave out whole ships or days |
| The best length is inside the grid | the score still gets better at the end | the longest or shortest length wins | a longer grid. If it still wins, perhaps you need no kernel there |

(kern-reach-which)=
## Which one to take

| You have | Take |
|:--|:--|
| some hundred readings or more, and a map to make | leave-one-out on a grid |
| only a test if two samples are different | the median distance. It was made for this |
| 100,000 readings and little time | alignment on a sample of them, and look at the crowd |
| very few or no readings | what you know: the size of an eddy, a storm, a season. Second best: a rule from close neighbours, with a rough kernel |
| columns with different units | one length for each column, starting from the rule |
| a model that you fit anyway | the [evidence](#kern-combine), which chooses length, size and noise together |

(kern-reach-chapter)=
## The whole chapter

Before you use a kernel, ask three questions:

| Question | Page | Quick test |
|:--|:--|:--|
| Is it valid? | [3.1](#kern-valid) | the smallest eigenvalue, and a proof from rules |
| How much does it hold? | [3.2](#kern-rank) | the effective dimension, compared to the number of readings |
| How far does it reach? | this page | the lowest point of the leave-one-out error |

They belong together. A long length makes fewer patterns, and on the globe it is also what makes a wrong kernel break. Now we know what a kernel is, how to build one, and how to check it. One thing is left in Part I: all these kernels start with a distance, and we never looked at it. This is the [next chapter](#kern-difference). After it, in [Part II](#kern-ch4), we use kernels, and turn the models that you know into kernel models.

(kern-reach-reference)=
## Words and symbols

{term}`Leave-one-out` and {term}`length` are explained on [page 2.1](#kern-base-reference), and {term}`evidence` on [page 2.2](#kern-combine). New here are:

:::{glossary}
Median heuristic
: Take the median distance between all pairs of points as the length.

Alignment
: How similar a kernel matrix is to the table of products of the readings, as the cosine of an angle.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | readings, columns of the input | — | — |
| $\vect{x}_n$ | a place in space | $\mathbb{R}^{3}$ | km |
| $y_n$, $\bar{y}$, $z_n$ | reading, their mean, the difference | $\mathbb{R}$ | °C |
| $\ell$, $s$ | length and size of the kernel | $\mathbb{R}_{> 0}$ | km, °C |
| $\sigma_\varepsilon$ | noise of one reading | $\mathbb{R}$ | °C |
| $\hat\sigma$ | standard deviation of the inputs | $\mathbb{R}$ | km |
| $\mat{K}$ | kernel matrix of the readings | $\mathbb{R}^{N \times N}$ | °C² |
| $A$ | alignment | $[0, 1]$ | — |
| $\vect{\alpha}$ | weights of the readings | $\mathbb{R}^{N}$ | 1/°C |
| $\hat{f}_{-n}$ | fit without reading $n$, with the mean and size of all | $\to \mathbb{R}$ | °C |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-ocean-reach/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-ocean-reach).

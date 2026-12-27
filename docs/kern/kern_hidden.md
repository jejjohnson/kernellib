---
title: "3b.3 · From distance to kernel and back"
subtitle: "Kernel tutorials · distances"
short_title: "3b.3 From distance to kernel and back"
description: "Every kernel hides a distance, and half of its square is the variogram. So we can read a distance from the data, and draw a map with it. The other way round is not always allowed: some distances break the kernel. We see how to test a distance before we use it, and how to repair the way by sea of the last page."
label: "kern-hidden"
date: "2026-12-27"
keywords: ["kernel", "distance", "variogram", "positive definite", "Schoenberg", "multidimensional scaling", "classical scaling", "Panama", "sea surface temperature", "OISST", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  OISST: Optimum Interpolation Sea Surface Temperature, a daily world map made by NOAA from satellites, ships and buoys
---

+++ {"part": "abstract"}

In this tutorial we go from the distance to the kernel, and back. Every kernel hides a distance, and it needs only one line to get it out. We do this for the sea on both sides of Panama, and get a map where two places are close if their temperatures go up and down together. Then we go the other way. Some distances give a valid kernel and others don't, and there is a test for it that needs no kernel at all. With the same tool we repair the way by sea from the last page. The repaired one is always valid, and the map is as good as before.

+++

(kern-hidden-problem)=
## The problem

On the [last page](#kern-panama) we put different distances into the same kernel. The way by sea was good, but nobody promised us that the kernel is valid, and for some lengths it wasn't. We only saw it because we computed the eigenvalues.

So there are two questions. **Which distances may go into a kernel? And which distance is already inside, if somebody gives us a kernel?** They look like two different questions, but the second one answers the first one.

```text
             put it into a bell:  exp(−d² / 2ℓ²)
             ───────── not always allowed ────────▶
  distance d                                          kernel k
             ◀──────────── always works ───────────
             take it out:  d² = k(x,x) + k(x′,x′) − 2k(x,x′)
```

### Running example: Twenty years around Panama

We stay on both sides of Panama. This time we take only 65 places, but 740 maps: every tenth day from 2001 to 2020 [@huang2021oisst]. From each map we take out what is normal for this date, and divide by the usual departure of the place. So a value of +1 means as warm as on a typical warm day *for this place*, and we compare only if two places go up and down together, and not how much.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Places, every 1.5° |  | 65 | — |
| Dates | $T$ | 740 | — |
| Usual departure from normal, Pacific side |  | 0.75 | °C |
| Usual departure from normal, Caribbean side |  | 0.51 | °C |

For the second half of the page we take the 2,266 cells of the last page again.

(kern-hidden-idea)=
## The idea

**ELI5: friends on a map.** You have a table of how well your friends get along. It is not a map, it is only numbers. But you can make a map from it: put two friends close together if they get along, and far apart if they don't. If the table makes sense, you will find a place for everybody. If Anna is close to Ben, and Ben is close to Carla, but Anna and Carla are said to be at different ends of the world, no such map exists. Then something is wrong with the table.

A distance is fine for a kernel if we can draw this map. It doesn't need to be flat. It may have as many directions as you like.

:::{prf:algorithm} Test and repair a distance
**Input:** a table of distances $d_{nm}$ between $N$ places.

1. Square it, take the mean out of the rows and columns, and multiply by $-\tfrac12$ ([Step 4](#kern-hidden-step-4)).
2. Compute the eigenvalues. If none is negative, the distance is fine for the RBF and every Matérn.
3. If some are negative, take the largest positive ones and use their eigenvectors as new coordinates ([Step 5](#kern-hidden-step-5)).
4. Use the straight distance between the new coordinates.

**Output:** coordinates, and with them a valid kernel. The kernel must only be valid for this number of coordinates, and the RBF and the Matérns are valid for every number.
:::

(kern-hidden-model)=
## What we assume

:::{prf:assumption} The mean and the size are known
:label: kern-hidden-a1
:enumerator: A1

We have already taken the normal temperature out and divided by the usual departure. So each place has the mean zero and the size one.
:::

:::{aside}
**A1 breaks** if one place is always warmer. Then half of the mean squared difference is larger than the variogram. We have twenty years, so we can take the mean out. And without the division, a quiet place looks close to everybody, only because its numbers are small.
:::

:::{prf:assumption} The places are given
:label: kern-hidden-a2
:enumerator: A2

We test and repair the distance on a fixed list of places. All places where we want a guess must be in the list.
:::

:::{aside}
**A2 breaks** if new places come later. Then you have to put them into the map afterwards, or make it again.
:::

(kern-hidden-step-1)=
### Step 1: Take the distance out

On [page 1.1](#kern-readings) we have seen that a kernel is a dot product of features, $k(\vect{x}, \vect{x}') = \vect{\phi}(\vect{x})^\top \vect{\phi}(\vect{x}')$. Features are only points in some large space. So between two of them there is a normal straight distance:

$$
d_k^2(\vect{x}, \vect{x}') = \lVert \vect{\phi}(\vect{x}) - \vect{\phi}(\vect{x}') \rVert^2
= k(\vect{x}, \vect{x}) + k(\vect{x}', \vect{x}') - 2 k(\vect{x}, \vect{x}')
$$ (kern-hidden-eq-hidden)

We multiplied it out, like $(a - b)^2 = a^2 + b^2 - 2ab$, and the features are gone. We only need the kernel. This is the {term}`kernel trick` once more. For the linear kernel $\vect{x}^\top \vect{x}'$ the hidden distance is the straight distance itself. For the others it is something new:

::::{figure}
:label: fig-kern-hidden-curves

:::{anywidget} figures/hidden.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "On the left the RBF falls from one to zero. On the right the distance that it hides: it starts as a straight line, bends, and stays at 1.41"
}
:::

Change the kernel and look at the start of the curve on the right, close to zero.
::::

**Far away, all places are equally far.** The kernel is zero there, so $d_k = \sqrt{1 + 1 - 0}$ = 1.41. It can't say more than "this is another part of the sea".

**Close by, the kernels differ.** For the RBF the hidden distance starts as a straight line, $d / \ell$. For the Matérn 1/2 it starts very steep, like $\sqrt{d}$. So even close neighbours are clearly different, and this is why its functions are rough.

**Numbers check.** For the RBF with 300 km, two places 100 km apart have $\sqrt{2 - 2 e^{-1/18}}$ = 0.33, and $100 / 300$ = 0.33 ✓.

(kern-hidden-step-2)=
### Step 2: Measure it

Now read the kernel as a covariance, as in a {term}`Gaussian process`. Then the hidden distance has a very simple meaning. With a mean of zero:

$$
d_k^2(\vect{x}, \vect{x}') = \mathbb{E} \big[ (f(\vect{x}) - f(\vect{x}'))^2 \big] = 2 \, \gamma(\vect{x}, \vect{x}')
$$ (kern-hidden-eq-variogram)

It is the mean squared difference between two places. Half of it is the {term}`variogram` $\gamma$ of geostatistics [@matheron1963principles]. So **the variogram is a squared distance**, and we can measure it from data without choosing a kernel first. We have 740 dates, so we do it for each pair of places.

::::{figure}
:label: fig-kern-hidden-cloud

:::{anywidget} figures/hidden.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "A cloud of dots, distance against half of the mean squared difference. The blue line for pairs in the same ocean rises from 0.27 to about 0.7. The orange line for pairs in different oceans is always above it, from 0.72 to 0.96"
}
:::

Every small dot is a pair of places. The lines are the mean in steps of 200 km.
::::

Zero means that two places always do the same, and one means that they have nothing to do with each other. For two places in the same ocean it is what we expect: the further apart, the more different. For one place in each ocean the line starts high. Pairs that are 200 to 400 km apart over land already have 0.72. In the same ocean the value for this distance is 0.40, and even places 1,300 km apart have only 0.66. **So the temperature says the same as the ship: the two sides of Panama are far apart.** Nobody told it about the land.

:::{dropdown} Code: the maps, and the hidden distance

It takes less than a minute and needs no login. The server is sometimes busy; then try again.

```python
import io
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from kernellib.functional import great_circle_distance

jax.config.update("jax_enable_x64", True)

SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csvp"
WHAT = (
    "?sst%5B({0}-01-05):10:({0}-12-31)%5D%5B(0.0)%5D"
    "%5B(3.875):6:(14.375)%5D%5B(-89.375):6:(-74.375)%5D"
)
tables = []
for year in range(2001, 2021):
    text = urllib.request.urlopen(SITE + WHAT.format(year), timeout=300).read()
    tables.append(
        np.genfromtxt(
            io.StringIO(text.decode()), delimiter=",", skip_header=1, usecols=(2, 3, 4)
        )
    )
lat, lon = np.unique(tables[0][:, 0]), np.unique(tables[0][:, 1])
sea = np.stack([t[:, 2].reshape(-1, len(lat), len(lon)) for t in tables])
warmer = sea - sea.mean(0)  # warmer than normal for this date
wet = np.isfinite(sea).all((0, 1))
row, col = np.nonzero(wet)
places = np.c_[lon[col], lat[row]]
warmer = warmer[:, :, wet].reshape(-1, len(places))
warmer = warmer / np.sqrt((warmer**2).mean(0))  # each place on its own scale

C = warmer.T @ warmer / len(warmer)  # a kernel matrix from the data
size = np.diag(C)
hidden2 = size[:, None] + size - 2 * C
by_hand = np.mean((warmer[:, 3] - warmer[:, 40]) ** 2)
print(warmer.shape, hidden2[3, 40], by_hand)  # the same number

# with one date only, the pairs of places have to replace the dates
one = kl.empirical_variogram(
    jnp.asarray(places),
    jnp.asarray(warmer[600]),
    bins=6,
    max_distance=1200.0,
    metric="great_circle",
    radius=6371.0,
)
print(one.bin_centers.round(), one.gamma.round(2))
```
:::

(kern-hidden-step-3)=
### Step 3: Draw the hidden map

We have a distance for each pair of places. So we can do what the ELI5 did, and look for a position for each place such that the straight lines between them have these lengths. This is {term}`classical scaling` [@torgerson1952]. It takes three lines. With $\mat{D}^2$ for the table of squared distances and $\mat{H} = \mat{I} - \tfrac1N \vect{1} \vect{1}^\top$, which takes out the means:

$$
\mat{B} = -\tfrac12 \mat{H} \mat{D}^2 \mat{H} = \sum_j \gamma_j \, \vect{u}_j \vect{u}_j^\top, \qquad
\text{coordinate } j \text{ of place } n = \sqrt{\gamma_j} \; u_{nj}
$$ (kern-hidden-eq-scaling)

$\gamma_j$ with an index is an eigenvalue here, and not the variogram. The matrix $\mat{B}$ is the kernel matrix again, only centred. So **this is {term}`kernel PCA`**, from [page 1.2](#kern-verbs), and we only started from the other side.

::::{figure}
:label: fig-kern-hidden-unfold

:::{anywidget} figures/hidden.mjs
:css: figures/start.css

{
  "figure": "unfold",
  "alt": "A map of 65 places in two oceans. With the slider the places move. In the end the two oceans are two separate groups, except for one Caribbean place"
}
:::

Move the slider from the real map to the hidden one. The second button belongs to Step 5.
::::

In the hidden map the two oceans move apart, and there is a gap between them. Only one place of the Caribbean lands on the side of the Pacific. It is at the coast of Colombia, close to Cartagena, and it does its own thing: its correlation with the next place in the same ocean is only 0.46, and 0.37 with some places in the Pacific. We don't know why. The typical hidden distance is 1.06 in the Pacific, 0.91 in the Caribbean and 1.27 from one to the other. The largest possible one for places with nothing in common is 1.41, as in Step 1.

But look at this map with care. Two coordinates hold only 40 % of the squared distances. The real hidden map has more directions than we can draw.

(kern-hidden-step-4)=
### Step 4: Which distances may go in

Now the other way. Take any table of distances and compute $\mat{B}$. If one of its eigenvalues is negative, its square root doesn't exist, so there is no map with these distances. This is the whole test, and Schoenberg has shown that it is exactly what a kernel needs [@schoenberg1938]:

:::{prf:theorem} Schoenberg
:label: kern-hidden-theorem

- $\exp(-d^2 / 2\ell^2)$ is valid for *every* length $\ell$ if, and only if, $d$ is a straight distance between features, so $\mat{B}$ from $d^2$ has no negative eigenvalue, for any set of places.
- $\exp(-d / \ell)$ is valid for *every* length $\ell$ if, and only if, the same is true for $\sqrt{d}$, so for $\mat{B}$ from $d$ instead of $d^2$.
:::

The second one is easier to pass. If $d$ is a straight distance, then $\sqrt{d}$ is one, too. But there are distances where only $\sqrt{d}$ is.

::::{figure}
:label: fig-kern-hidden-tested

:::{anywidget} figures/hidden.mjs
:css: figures/start.css

{
  "figure": "tested",
  "alt": "The smallest eigenvalue of a kernel matrix against the length. For the flat map both lines stay above zero. For the distance along the streets and along the surface of the globe the RBF goes far below zero, and the Matérn 1/2 stays above"
}
:::

300 places, 27 lengths. Below the black line the kernel is broken. "Along the streets" means only north-south and east-west, like a taxi in New York.
::::

| Distance | Negative part of $\mat{B}$ from $d^2$ | Worst eigenvalue, RBF | Worst eigenvalue, Matérn 1/2 |
|:--|--:|--:|--:|
| Flat map | 0 | 0 | above 0 |
| Through the Earth, whole globe | 0 | 0 | above 0 |
| Along the surface, small region | 0.04 % | −0.00004 | above 0 |
| By sea, Pacific side of Panama | 3.7 % | −0.13 | above 0 |
| Along the streets | 17 % | −2.98 | above 0 |
| Along the surface, whole globe | 26 % | −3.14 | above 0 |

The second column needs no kernel and no length. It is only the table of distances, and it already tells you if the RBF can break.

**The Matérn 1/2 survives everything here.** For the streets and for the globe this is proven. For the way by sea it is only true for these 300 places, and with other coasts it can break. **So if you must use a strange distance and can't check it, take the rough kernel.** The Matérn 3/2 is not rough enough. For *every* length it needs the same as the RBF, and it only breaks less strongly. On the last page it broke with the way by sea.

(kern-hidden-step-5)=
### Step 5: Repair a distance

If the distance fails the test, we don't have to throw it away. We compute the coordinates from [](#kern-hidden-eq-scaling), keep only the largest eigenvalues, and measure straight distances between the new coordinates. They are straight by construction, so every kernel that is valid on a flat map is valid now.

For the way by sea we keep two coordinates, because the sea is a surface. The figure above shows it with the second button. The coast unfolds: the Gulf of Panama and the bay on the other side of the peninsula move apart. The new distances differ from the way by sea by 16 km (Pacific) and 3 km (Caribbean), for distances of 624 and 435 km on average.

(kern-hidden-solved)=
### Running example: The repaired way by sea

We repeat the test of the last page, with 20 new random sets of places, ten years, and the Matérn 3/2. Between the two oceans the kernel is zero. "Close" are the cells with a reading from the other ocean within 250 km.

| Error in °C | 50 readings: everywhere | 50 readings: close | 100 readings: everywhere | 100 readings: close | Smallest eigenvalue at 192 km, all 2,266 cells |
|:--|--:|--:|--:|--:|--:|
| By sea | 0.70 | 1.01 | 0.48 | 0.72 | −0.08 |
| Two new coordinates | 0.70 | 0.97 | 0.48 | 0.69 | above 0 |
| Three new coordinates | 0.70 | 1.06 | 0.50 | 0.78 | above 0 |

**The repair costs nothing here.** Everywhere it is a tie. Close to the land bridge the mean error is a bit smaller, but it wins only in 8 of the 20 sets, so this is a tie, too. What we have gained is not a better map. It is a valid kernel: no variance can become negative, and we can draw random maps from it.

More coordinates are not better. With three, the new distances are closer to the way by sea (8 instead of 16 km in the Pacific), and still the error close to the land bridge is larger. With four and six it stays like this.

:::{dropdown} Code: test a distance and repair it

```python
def scaled(D2):
    H = np.eye(len(D2)) - 1 / len(D2)
    values, vectors = np.linalg.eigh(-0.5 * H @ D2 @ H)
    return values[::-1], vectors[:, ::-1]


def negative_part(d):
    values, _ = scaled(d**2)
    return -values[values < 0].sum() / np.abs(values).sum()


# 300 places on the whole globe: along the surface, and the repair
rng = np.random.default_rng(0)
z = rng.uniform(-1, 1, 300)
globe = np.c_[rng.uniform(-180, 180, 300), np.rad2deg(np.arcsin(z))]
d = np.asarray(great_circle_distance(globe, globe, radius=6371.0))
print(negative_part(d))  # 0.27: this breaks an RBF

values, vectors = scaled(d**2)
new = jnp.asarray(vectors[:, :3] * np.sqrt(values[:3]))
bell = kl.RBF(lengthscale=20000.0)
broken = np.asarray(bell.shape(jnp.asarray(d / 20000.0) ** 2))
print(np.linalg.eigvalsh(broken)[0], np.linalg.eigvalsh(bell(new, new))[0])

# the hidden distance of a kernel always passes the test
K = np.asarray(kl.Matern(nu=0.5, lengthscale=1000.0)(new, new))
own = np.sqrt(np.maximum(np.diag(K)[:, None] + np.diag(K) - 2 * K, 0))
print(negative_part(own))  # 0
```
:::

In the code we repair the way along the surface of the globe with three coordinates. You know the result already: it is a ball in space. The repair has found the tunnel through the Earth from [page 3.1](#kern-valid). The ball is about a third larger than the Earth, because the way along the surface is longer than the tunnel. This doesn't matter, the length of the kernel takes it up.

(kern-hidden-cost)=
## What it costs

| What | Operations | 65 places | 2,266 cells |
|:--|:--|--:|--:|
| Hidden distance from a kernel matrix | $3 N^2$ | $1.3 \times 10^4$ | $1.5 \times 10^7$ |
| The test, all eigenvalues | about $10 N^3$ | $2.7 \times 10^6$ | $1.2 \times 10^{11}$ |
| New coordinates for the largest two only | some $N^2$ | small | small |

**Numbers check.** 10 × 2,266³ = 1.2 × 10¹¹ ✓, some seconds. For 100,000 places don't do it. Test a random sample of a few hundred places. If the sample fails, the distance is broken. If it passes, you still know only something about the sample.

(kern-hidden-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-hidden-a1), the mean is known | one place is always warmer | the variogram never comes close to zero | take the mean out, or add a trend |
| [A2](#kern-hidden-a2), the places are given | new places after the repair | no coordinates for them | make the map with all places from the start |
| Enough dates | 65 places, but only 10 maps | hidden distances with a lot of noise | bins over many pairs, as in a normal variogram |
| Two coordinates are enough | many islands and long bays | the new distances are far from the old ones | look at the eigenvalues, or a [kernel on a mesh](#kern-ch14) |
| The sample shows the problem | a few bad places among many | a test that passes, and a solve that fails | a proof, or the repair |

(kern-hidden-which)=
## Which one to take

| You have | Do |
|:--|:--|
| a straight distance: flat map, chord, columns with lengths | nothing. The RBF and the Matérns always work. A few others, like the spherical kernel, only up to three coordinates |
| the way along the surface | the Matérn 1/2, or change to the chord |
| the way by sea, by road, or along a coast | the test. If it fails: two or three new coordinates |
| a kernel, and the question what it finds similar | take the distance out and look at the hidden map |
| many maps of the same places | measure the hidden distance directly |
| one map | a variogram with bins ([12.1](#kern-ch12)) |

(kern-hidden-chapter)=
## The chapter

| Page | Question |
|:--|:--|
| [3b.1](#kern-difference) | What is the difference, and what does the distance forget? |
| [3b.2](#kern-panama) | Which distance is the right one? |
| 3b.3, this page | Which distances give a kernel, and which distance is hidden in a kernel? |
| [3b.4](#kern-crowd) | How do we compute them for 100,000 points, and correctly? |

(kern-hidden-reference)=
## Words and symbols

{term}`Variogram` is explained on [page 2.1](#kern-base-reference), {term}`valid kernel` on [page 3.1](#kern-valid), {term}`kernel trick` on [page 1.1](#kern-readings), and {term}`kernel PCA` on [page 1.2](#kern-verbs). New here are:

:::{glossary}
Hidden distance
: The straight distance between the features of two inputs. It is also the typical difference between the two values of a function that has this kernel as its covariance. Others call it the canonical metric.

Classical scaling
: Find coordinates from a table of distances, with the eigenvalues of the centred table. Also known as multidimensional scaling, MDS.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $T$ | places, dates | — | — |
| $k$, $\ell$ | kernel and its length | — | —, km |
| $\vect{\phi}$ | features | — | — |
| $d$ | a distance that we put in | $\mathbb{R}_{\ge 0}$ | km |
| $d_k$ | the hidden distance of the kernel $k$ | $\mathbb{R}_{\ge 0}$ | — |
| $\gamma(\vect{x}, \vect{x}')$ | variogram | $\mathbb{R}_{\ge 0}$ | — |
| $\mat{D}^2$ | table of squared distances | $\mathbb{R}^{N \times N}$ | km² or — |
| $\mat{H}$ | takes out the mean of rows or columns | $\mathbb{R}^{N \times N}$ | — |
| $\mat{B}$, $\gamma_j$, $\vect{u}_j$ | centred table, its eigenvalues and eigenvectors | $\mathbb{R}^{N \times N}$, $\mathbb{R}$, $\mathbb{R}^{N}$ | km² or — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-hidden-distance/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-hidden-distance).

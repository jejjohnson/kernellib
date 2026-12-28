---
title: "3b.4 · Computing distances well"
subtitle: "Kernel tutorials · distances"
short_title: "3b.4 Computing distances well"
description: "A distance is one line of code, and three things can go wrong with it: the memory, the rounding and the slope at zero. With 97,679 readings of the sea level from six satellites we see how large each problem is, and what to do. In the end 80 neighbours are nearly as good as 320, and nobody needs all pairs."
label: "kern-crowd"
date: "2026-12-27"
keywords: ["kernel", "distance", "rounding", "float32", "catastrophic cancellation", "memory", "batches", "k-d tree", "nearest neighbours", "gradient", "altimetry", "sea level", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  RAM: The working memory of a computer
---

+++ {"part": "abstract"}

In this tutorial we compute distances for many points. On paper this is one line. On a computer three things can go wrong. All pairs of 100,000 points don't fit into the memory. In float32 the fast formula can't see that two satellites are 1 km apart. And the slope of a distance at zero is not a number, which breaks the learning. We measure all three with 97,679 readings of the sea level, and none of them is hard to repair. At the end we guess the readings of a hidden satellite, and it turns out that a few neighbours are enough.

+++

(kern-crowd-problem)=
## The problem

On the last three pages we had 65 places, or 2,266 cells. We could make a table with all distances and not think about it. Now we take the real thing: radar altimeters. They measure the height of the sea below the satellite, once per second, day and night. That is one reading every 6.4 km.

```text
   sat 1  · · · · · · · · · ·      6.4 km from one reading to the next
                    ·
   sat 2     · · · · · · · · ·     two tracks cross: sometimes less than 1 km apart
              ·
             ◀────────────────── thousands of km ──────────────────▶
```

So in one table we have distances of some hundred metres and of thousands of kilometres. **The small ones are the important ones**, because the neighbours know the most. And they are the ones that a computer gets wrong.

### Running example: Six satellites over the southwest Atlantic

We take 11 to 16 June 2022, between South America and 10° W, from 60° S to 20° S. This is where the warm Brazil Current meets the cold Malvinas Current, and the sea is full of eddies. The numbers are the height of the sea compared with a mean of many years, from [Copernicus Marine](https://data.marine.copernicus.eu/product/SEALEVEL_GLO_PHY_L3_MY_008_062/description).

::::{figure}
:label: fig-kern-crowd-tracks

:::{anywidget} figures/crowd.mjs
:css: figures/start.css

{
  "figure": "tracks",
  "alt": "Many thin lines of dots cross the southwest Atlantic. Most dots are pale. Around 40° south there are strong blue and orange pieces, the eddies"
}
:::

Six days of readings. The map shows each fourth one.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings | $N$ | 97,679 | — |
| From one reading to the next |  | 6.4 | km |
| Radius of the Earth | $R$ | 6,371 | km |
| Typical height |  | 11 | cm |

:::{dropdown} Code: get the readings

It needs `netCDF4`, no login, and about a minute.

```python
import re
import tempfile
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = (
    "native/SEALEVEL_GLO_PHY_L3_MY_008_062/"
    "cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2022/06/"
)
DAYS = [f"202206{day}" for day in range(11, 17)]
rows = []
for s, name in enumerate(["s6a-lr", "s3a", "s3b", "h2b", "c2n", "j3n"]):
    page = urllib.request.urlopen(f"{STORE}?list-type=2&prefix={FOLDER.format(name)}")
    for key in re.findall("<Key>(.*?)</Key>", page.read().decode()):
        if key.split("_")[-2] not in DAYS:
            continue
        with tempfile.NamedTemporaryFile(suffix=".nc") as file:
            file.write(urllib.request.urlopen(f"{STORE}/{key}").read())
            file.flush()
            with netCDF4.Dataset(file.name) as d:
                lat, lon, level = (
                    np.ma.filled(d[c][:].astype(float), np.nan)
                    for c in ("latitude", "longitude", "sla_filtered")
                )
        lon = (lon + 180) % 360 - 180
        here = (abs(lat + 40) < 20) & (abs(lon + 40) < 30) & np.isfinite(level)
        rows.append(np.c_[lon, lat, 100 * level, np.full(len(lat), s)][here])
rows = np.concatenate(rows)
places, level, satellite = rows[:, :2], rows[:, 2], rows[:, 3]

east, north = np.deg2rad(places).T
X = (
    6371
    * np.c_[np.cos(north) * np.cos(east), np.cos(north) * np.sin(east), np.sin(north)]
)
print(len(X), "readings, all pairs need", 8 * len(X) ** 2 / 1e9, "GB")
```
:::

(kern-crowd-idea)=
## The idea

**ELI5: how thick is a sheet of paper?** Measure your height with the paper under your feet, and once more without it. Then subtract. This doesn't work: the paper is 0.1 mm, and you can't read your height better than some millimetres. Both numbers are good, and their difference is nonsense. It is better to measure the paper alone.

The fast formula for a distance does the first thing. It takes two very large numbers, from the centre of the Earth, and subtracts them. The slow formula measures the paper.

:::{prf:algorithm} Distances for many points
**Input:** points $\vect{x}_1, \dots, \vect{x}_N$ and the number of neighbours $k$.

1. Never make the table of all pairs. Go through the rows in batches, or use a tree ([Step 1](#kern-crowd-step-1), [Step 4](#kern-crowd-step-4)).
2. Compute in float64. If you must use float32, subtract first and square later ([Step 2](#kern-crowd-step-2)).
3. Put $d^2$ into the kernel, and not $d$ ([Step 3](#kern-crowd-step-3)).
4. For each new place, use only the $k$ nearest points.

**Output:** a guess for each new place, from $k \times k$ tables.
:::

(kern-crowd-model)=
## What we assume

:::{prf:assumption} The sea stands still
:label: kern-crowd-a1
:enumerator: A1

We put six days together, as if all readings were made at the same moment.
:::

:::{aside}
**A1 breaks** if something moves fast. An eddy moves some km per day, so it is fine here. A tide or a storm is not.
:::

:::{prf:assumption} Only the near points matter
:label: kern-crowd-a2
:enumerator: A2

If the $k$ nearest readings are known, the others tell us nearly nothing new.
:::

:::{aside}
**A2 breaks** if the nearest readings are far away, or if all of them are on one line.
:::

(kern-crowd-step-1)=
### Step 1: The memory

A table with all pairs has $N^2$ numbers, and a number in float64 needs 8 bytes:

$$
\text{memory} = 8 N^2 \; \text{bytes}, \qquad N = 10^5: \quad 8 \times 10^{10} \; \text{bytes} = 80 \; \text{GB}
$$ (kern-crowd-eq-memory)

::::{figure}
:label: fig-kern-crowd-memory

:::{anywidget} figures/crowd.mjs
:css: figures/start.css

{
  "figure": "memory",
  "alt": "Bars for the memory with 100,000 points: all pairs in float64 80 gigabytes, in float32 40, one batch 819 megabytes, 20 neighbours 32 megabytes. A dashed line shows a laptop with 16 gigabytes"
}
:::

Move the slider. Every bar gets longer, but the two at the top get longer twice as fast.
::::

Float32 needs half of it, and this doesn't help much. With 43,000 points instead of 30,000 the gain is gone.

**But we don't need the table.** We need the neighbours, or a product of the kernel matrix with a vector. For both we can take 1,024 rows, compute, keep the result, and forget the rows. The number of operations is the same, and the memory is only $8 \times 1024 \times N$ bytes, so 0.8 GB. Such a piece is a {term}`batch of rows`.

**Numbers check.** $8 \times 1{,}024 \times 10^5$ = 8.2 × 10⁸ bytes = 0.82 GB ✓.

(kern-crowd-step-2)=
### Step 2: The rounding

There are two ways to compute the same distance:

$$
\underbrace{\lVert \vect{x} - \vect{x}' \rVert^2}_{\text{subtract first}} \; = \; \underbrace{\lVert \vect{x} \rVert^2 + \lVert \vect{x}' \rVert^2 - 2 \, \vect{x}^\top \vect{x}'}_{\text{multiplied out}}
$$ (kern-crowd-eq-two)

The right one is the favourite of many libraries. For all pairs, $\vect{x}^\top \vect{x}'$ is one matrix product, and computers are very fast in this. kernellib does it, too. On paper there is no difference.

Now put in the numbers. Our points are 6,371 km away from the centre of the Earth, so $\lVert \vect{x} \rVert^2$ is $4 \times 10^7$ km². Float32 keeps about seven digits. The last digit that it has here is about 4 km². For two readings with 1 km between them the answer should be 1 km². **The answer is smaller than the last digit.** This is {term}`cancellation` [@goldberg1991]: the large parts cancel, and only the rounding errors are left.

::::{figure}
:label: fig-kern-crowd-rounding

:::{anywidget} figures/crowd.mjs
:css: figures/start.css

{
  "figure": "rounding",
  "alt": "Error against the real distance, both on a log scale. In float32 the formula that is multiplied out is wrong by 100 percent for less than 3 km. The formula that subtracts first is always below 3 percent"
}
:::

How wrong is a distance? 19 of 20 pairs are below the line. "From the angle" is $R \arccos(\cdot)$, the formula for the great circle from the school book.
::::

| Way, in float32 | Error for the real neighbours at 6.4 km: root mean square | Largest |
|:--|--:|--:|
| Multiplied out | 0.39 km | 1.33 km |
| From the angle | 0.29 km | 1.17 km |
| Multiplied out, centred | 0.03 km | 0.27 km |
| Subtract first | 0.0001 km | 0.0006 km |

**Below 2 or 3 km the fast formula knows nothing.** Two different readings get the distance zero. You can see where it starts without any test. It is where $d^2$ is as small as the last digit of $R^2$:

$$
d_{\min} \approx R \sqrt{\varepsilon}, \qquad \varepsilon = 1.2 \times 10^{-7}: \quad 6{,}371 \times 0.00035 = 2.2 \; \text{km}
$$ (kern-crowd-eq-floor)

$\varepsilon$ is the {term}`machine epsilon`, the relative size of the last digit. In float64 it is $2.2 \times 10^{-16}$, and then $d_{\min}$ is 0.1 m. So:

- **Use float64.** In JAX this is one line, and it is not the default: `jax.config.update("jax_enable_x64", True)`.
- **Other units don't help.** In metres, or with $R = 1$, all numbers change together, and the lost digits are the same.
- **Taking the mean out helps if the region is small.** Here the points are 1,600 km away from their middle, instead of 6,371 from the centre of the Earth, so $d_{\min}$ is four times smaller. For the whole globe the mean is already in the centre, and we win nothing. gaussx does this in `stable_squared_distances`, and it also adds up in float64 if this is allowed.
- **For great circles**, don't use the arccos. kernellib's `great_circle_distance` uses a formula that is also good for small distances (Vincenty).

**Does it matter?** Sometimes. We take 400 readings in a row from one satellite and make an RBF matrix with 100 km. It is so smooth that the Cholesky decomposition always needs a small noise on the diagonal. How much? We try 10⁻¹⁶, 10⁻¹⁵ and so on, until it works:

| Way | Smallest eigenvalue, float32 | Noise, float32 | Noise, float64 |
|:--|--:|--:|--:|
| Multiplied out | −0.0027 | 10⁻² | 10⁻¹¹ |
| From the angle | −0.0012 | 10⁻² | 10⁻¹¹ |
| Multiplied out, centred | −0.0005 | 10⁻³ | 10⁻¹² |
| Subtract first | −0.0000003 | 10⁻⁶ | 10⁻¹⁴ |

Only the distances are in float32 here, and the rest is in float64. Many libraries add 10⁻⁶ in secret. This is enough if you subtract first, and far too little for the fast formula in float32. But if your readings have 1 % noise anyway, nothing happens. **This is why many people never see the problem, and others can't find it.**

(kern-crowd-step-3)=
### Step 3: The slope at zero

To learn a length, or to move a point, we need slopes. The slope of a distance is an arrow with length one. It points away from the other point:

$$
\frac{\partial d}{\partial \vect{x}} = \frac{\vect{x} - \vect{x}'}{d}, \qquad d = 0: \quad \frac{0}{0}
$$ (kern-crowd-eq-slope)

At the point itself there is no direction, and the computer says NaN. This always happens, because each point is on the diagonal of its own kernel matrix. And one NaN in a sum makes everything NaN.

```text
   d(x)  \    /                     d²(x)   \      /
          \  /    slope at 0:                \    /     slope at 0:
           \/     ? (NaN)                     ‾‾‾‾      0
```

The square has no such problem. Its slope is $2 (\vect{x} - \vect{x}')$, and at zero this is zero. The RBF only needs $d^2$, so it is always fine. For the Matérn 3/2, the kernel itself is smooth at zero:

$$
k = \Big(1 + \frac{\sqrt{3} d}{\ell}\Big) e^{-\sqrt{3} d / \ell}, \qquad
\frac{\partial k}{\partial \vect{x}} = -\frac{3}{\ell^2} \, e^{-\sqrt{3} d / \ell} \, (\vect{x} - \vect{x}')
$$ (kern-crowd-eq-matern)

The $d$ below the fraction line is gone. But the computer goes step by step, first through the square root, and there it gets infinity times zero. So you have to help it at this point. **kernellib does this for all its kernels that use a distance, and gives zero.** If you write your own kernel, test the slope at zero first.

For the Matérn 1/2 also the mathematics has no answer. It has a real corner at zero. kernellib gives zero there, which is the mean of the left and the right slope.

:::{dropdown} Code: rounding and slopes

```python
def expanded(a, b):
    d2 = (a * a).sum(-1) + (b * b).sum(-1) - 2 * (a * b).sum(-1)
    return np.sqrt(np.maximum(d2, 0))


true = np.linalg.norm(X[1:] - X[:-1], axis=1)
row = true < 8  # one reading and the next one of the same track
for kind in (np.float32, np.float64):
    Z = X.astype(kind)
    fast = expanded(Z[1:], Z[:-1])[row] - true[row]
    slow = np.linalg.norm(Z[1:] - Z[:-1], axis=1)[row] - true[row]
    print(kind.__name__, np.sqrt((fast**2).mean()), np.sqrt((slow**2).mean()), "km")

# two points, 1 km apart, and an RBF with 1 km: the answer is exp(-1/2) = 0.61
angle = 1 / 6371
two = 6371 * np.array([[1, 0, 0], [np.cos(angle), np.sin(angle), 0]])
for kind in (jnp.float32, jnp.float64):
    Z = jnp.asarray(two, kind)
    print(kind.__name__, kl.RBF(lengthscale=1.0)(Z, Z)[0, 1])


def mine(x, z):
    a = jnp.sqrt(3.0) * jnp.sqrt(jnp.sum((x - z) ** 2)) / 100
    return (1 + a) * jnp.exp(-a)


here = jnp.asarray(X[0])
matern = kl.Matern(nu=1.5, lengthscale=100.0)
print("mine", jax.grad(mine)(here, here))  # nan
print("kernellib", jax.grad(lambda x: matern(x[None], here[None])[0, 0])(here))  # 0
```

The second test is worth a look. Older versions of kernellib say 1 instead of 0.61 in float32. This was Step 2. Now kernellib subtracts first in up to four dimensions, and float32 gives 0.61 too.
:::

(kern-crowd-step-4)=
### Step 4: Only the neighbours

For the nearest neighbours of each point we could compute all distances in batches, and keep the 20 smallest. This fits into the memory, but it is still $N^2$ work. A {term}`k-d tree` is much better [@bentley1975]. It cuts the points into two halves, then each half again, and so on. If a box is further away than the neighbours that we already have, we never look into it.

| Points | All distances, in batches | Tree |
|--:|--:|--:|
| 1,000 | 0.005 s | 0.002 s |
| 10,000 | 0.7 s | 0.02 s |
| 30,000 | 6.1 s | 0.04 s |
| 97,679 | 71 s | 0.08 s |

These are the seconds for 20 neighbours of each point, on a computer with four cores and without a graphics card. For all readings the tree is more than 800 times faster, and it is not an approximation. It returns the same neighbours.

A tree needs few columns. We have three. With twenty columns or more, nearly all boxes are "close", and the tree has to look into all of them. Then take the batches, or a method that is allowed to miss some neighbours.

**A trap with satellites: neighbours on one line.** The next reading of the same satellite is only 6.4 km away, so the 20 nearest readings are often from only two or three passes. They all say the same. Look at it in the next figure.

(kern-crowd-solved)=
### Running example: The hidden satellite

Now we use it. We hide all readings of Sentinel-3B and guess them from the other five satellites. For each of 3,230 places we take the $k$ nearest readings and compute a small {term}`Gaussian process`, with a Matérn 3/2 and the straight distance through the Earth. The length (600 km) and the noise (0.003 of the variance) are chosen before, with HY-2B as the hidden satellite, and without looking at Sentinel-3B.

::::{figure}
:label: fig-kern-crowd-nearest

:::{anywidget} figures/crowd.mjs
:css: figures/start.css

{
  "figure": "nearest",
  "alt": "On the left the readings around one hidden place. The 20 nearest ones are on only three tracks. On the right the error against the number of neighbours: it falls from 4.8 to 3.7 cm"
}
:::

The cross is a hidden reading. Move the slider and look from how many tracks the neighbours come.
::::

| Neighbours | Passes, on average | How far away is the last one | Error |
|--:|--:|--:|--:|
| no reading, guess zero | — | — | 14.03 cm |
| 1 | 1.0 | 12 km | 4.83 cm |
| 5 | 1.3 | 18 km | 4.62 cm |
| 20 | 2.4 | 38 km | 4.11 cm |
| 40 | 3.3 | 55 km | 4.12 cm |
| 80 | 4.7 | 77 km | 3.81 cm |
| 320 | 9.6 | 153 km | 3.72 cm |

The error is the root mean square, so a few bad guesses in the eddies count a lot. With 80 neighbours, half of the guesses are better than 1.6 cm.

**The nearest reading does most of the work**, and brings us from 14.0 to 4.8 cm. After this it is slow. 320 neighbours are only 0.1 cm better than 80, and a table of 320 × 320 needs 64 times more work than one of 80 × 80. Between 20 and 40 we win nothing, and we don't know why.

So nobody needs the 80 GB. For each place we solve a problem of 80 × 80, which is 51 kB. What we lose is that the guesses don't fit together exactly. Two places next to each other can have different neighbours, so the map can have small jumps. The [neighbours page of the GP series](https://jejjohnson.github.io/pyrox/gp-vecchia/) shows how to do this properly.

:::{dropdown} Code: neighbours and the hidden satellite

```python
from scipy.spatial import cKDTree

kernel = kl.Matern(nu=1.5, lengthscale=600.0)
train = satellite != 2
new = np.flatnonzero(~train)[::5]
readings, heights = jnp.asarray(X[train]), jnp.asarray(level[train])


@jax.jit
@jax.vmap
def guess(place, near):
    A = readings[near]
    K = kernel(A, A) + 0.003 * jnp.eye(len(near))
    return kernel(place[None], A)[0] @ jnp.linalg.solve(K, heights[near])


tree = cKDTree(X[train])
for k in (5, 20, 80):
    _, near = tree.query(X[new], k)
    miss = guess(jnp.asarray(X[new]), jnp.asarray(near)) - level[new]
    print(k, "neighbours:", float(jnp.sqrt(jnp.mean(miss**2))), "cm")

# the same search inside kernellib: in batches of 1,024 rows, or with a tree
some = jnp.asarray(X[::20])
batches = kl.nearest_neighbors(some, 5)
trees = kl.nearest_neighbors(some, 5, backend="sklearn")
print(jnp.allclose(batches.distances, trees.distances, atol=1e-3))
```
:::

(kern-crowd-cost)=
## What it costs

| What | Operations | Memory | 97,679 points |
|:--|:--|:--|--:|
| All pairs | $N^2$ | $8N^2$ | 76 GB |
| All pairs, in batches of $B$ rows | $N^2$ | $8BN$ | 0.8 GB, 71 s |
| Tree, $k$ neighbours | about $N \log N$ | $16kN$ | 0.03 GB, 0.08 s |
| One small Gaussian process per place | $\tfrac13 k^3$ | $8k^2$ | 51 kB for $k = 80$ |

**Numbers check.** $8 \times 97{,}679^2$ = 7.6 × 10¹⁰ bytes = 76 GB ✓. $8 \times 80^2$ = 51,200 bytes ✓.

(kern-crowd-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-crowd-a1), the sea stands still | many days, or fast changes | two tracks cross and say different things | put the time into the distance, with its own length ([3b.2](#kern-panama)) |
| [A2](#kern-crowd-a2), only near points matter | long gaps, smooth functions | the error still falls with more neighbours | more neighbours, or [features](#kern-ch17) |
| Different directions | all neighbours on one track | error bars that are too good | some neighbours from each satellite |
| Few columns | 20 columns or more | the tree is as slow as the batches | batches, or approximate neighbours |
| Float64 is allowed | a graphics card, a phone | zero distances, a failed Cholesky | subtract first, or take the mean of the region out |

(kern-crowd-which)=
## Which one to take

| You have | Do |
|:--|:--|
| up to about 10,000 points | the full table in float64 (0.8 GB), and don't think about it |
| more points, and you need neighbours | a tree, `scipy.spatial.cKDTree` or `nearest_neighbors(backend="sklearn")` |
| more points, and you need all of them | batches, or an approximation ([part V](#kern-ch16)) |
| latitude and longitude | `great_circle_distance`, or points in space in float64 |
| only float32 | subtract first, never the multiplied-out formula |
| your own kernel | write it with $d^2$, and test the slope at zero |

(kern-crowd-chapter)=
## The chapter

| Page | Question | In one sentence |
|:--|:--|:--|
| [3b.1](#kern-difference) | What is the difference, and what does the distance forget? | The distance forgets the direction, and with waves you need it. |
| [3b.2](#kern-panama) | Which distance is the right one? | The one that the thing you measure has to travel. |
| [3b.3](#kern-hidden) | Which distances give a kernel, and which distance is hidden in a kernel? | Only distances that you can draw as a map, in as many directions as you like. |
| 3b.4, this page | How do we compute them for 100,000 points, and correctly? | In float64, for the neighbours only, and with $d^2$. |

(kern-crowd-reference)=
## Words and symbols

:::{glossary}
Batch of rows
: Some rows of a large matrix, which we compute, use and forget before the next ones.

Cancellation
: Two large numbers that are nearly equal are subtracted. The digits that are the same disappear, and the rounding errors stay.

Machine epsilon
: The relative distance from 1 to the next number that the computer knows. It is 1.2 × 10⁻⁷ for float32 and 2.2 × 10⁻¹⁶ for float64.

k-d tree
: Boxes in boxes, made by cutting the points into halves. It finds the nearest neighbours without looking at all points.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $k$, $B$ | readings, neighbours, rows in a batch | — | — |
| $\vect{x}$ | a place in space, from the centre of the Earth | $\mathbb{R}^{3}$ | km |
| $R$ | radius of the Earth | — | km |
| $d$ | straight distance | $\mathbb{R}_{\ge 0}$ | km |
| $\varepsilon$ | machine epsilon | — | — |
| $d_{\min}$ | smallest distance that the fast formula sees | — | km |
| $\ell$ | length of the kernel | — | km |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-many-points/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-many-points).

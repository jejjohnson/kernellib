---
title: "3.1 · Is it valid?"
subtitle: "Kernel tutorials · before you use it"
short_title: "3.1 Is it valid?"
description: "Not every formula for how alike two places are is a kernel. A bell over distances on the globe looks fine and breaks a world map of the sea temperature. We learn how to test a formula, how to prove that it is valid, how to repair it, and how to write your own kernel."
label: "kern-valid"
date: "2026-12-27"
keywords: ["kernel", "positive definite", "eigenvalues", "great-circle distance", "chordal distance", "sphere", "Schoenberg", "custom kernel", "sea surface temperature", "El Niño", "ERSST", "kernellib"]
abbreviations:
  RBF: Radial basis function, the kernel that looks like a bell
  ERSST: Extended Reconstructed Sea Surface Temperature, a monthly world map made by NOAA from ships and buoys
---

+++ {"part": "abstract"}

In chapter 2 we built kernels with safe rules. In this tutorial we write a formula of our own, and ask if it is a kernel at all. Our example is a very natural one: a bell over the distance on the globe. With a short length it works well, and nothing tells us that something is wrong. With a length of 8,000 km the same formula makes a world map of the sea temperature with an error of more than 100 °C, and with negative variances. We see why, how to find out before it happens, and how to repair it with one line. At the end we write our own kernels in kernellib, in three ways.

+++

(kern-valid-problem)=
## The problem

It is easy to write down how alike two things are. Two stations are alike if they are close. Two profiles are alike if they have the same shape. You have a number between zero and one, it looks sensible, so you put it into a matrix and solve. Often it works. And sometimes the computer says that the matrix is not positive definite, or worse, it says nothing and gives you nonsense. **Which formulas are kernels, and which ones only look like it?**

### Running example: The sea in December 2015

For this chapter we leave our station and look at the whole ocean. NOAA has a map for every month which says how much warmer or colder than normal the sea surface was, on a grid of 2 degrees [@huang2017ersst]. In December 2015 there was a strong El Niño, with a warm tongue along the equator in the Pacific.

We only see 300 places, spread evenly over the sea, and want the rest of the map.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Places that we see | $N$ | 300 | — |
| Cells of the sea |  | 10,988 | — |
| Decembers to choose the noise, 2001 to 2010 |  | 10 | — |
| Decembers to test, 2011 to 2020 |  | 10 | — |
| Radius of the Earth | $r$ | 6,371 | km |

If we take the mean of the 300 places everywhere, the error is 0.63 °C, as the mean of the ten test maps. With the nearest place it is 0.39 °C.

For a kernel we need the distance between two places. The natural one is the way of a ship, along the surface. So we take our favourite bell and put this distance in:

$$
k(\vect{x}, \vect{x}') = \exp\left( - \frac{d(\vect{x}, \vect{x}')^2}{2 \ell^2} \right), \qquad d = \text{distance along the surface}
$$ (kern-valid-eq-bell)

::::{figure}
:label: fig-kern-valid-world

:::{anywidget} figures/valid.mjs
:css: figures/start.css

{
  "figure": "world",
  "alt": "A world map of the sea, from 300 places, with the RBF along the surface and a length of 8,000 km. Large areas with the darkest orange and the darkest blue, that have nothing to do with the real sea"
}
:::

This is the bell with a length of 8,000 km. Look at the true map. Then make the length shorter, and compare with the other kernels.
::::

With 2,000 km the map is fine. With 8,000 km it is a disaster: the error is more than 100 °C, and many places have a negative variance. Nothing is wrong with the code. **The formula is not a kernel.**

:::{dropdown} Code: download the map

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

rng = np.random.default_rng(2015)
seen = rng.choice(len(places), 300, replace=False, p=area)
print(len(places), warmer.min(), warmer.max())  # 10988, -2.2, 3.6
```
:::

(kern-valid-idea)=
## The idea

**ELI5: three friends.** Anna says that she and Ben agree on nearly everything. Ben says that he and Carla agree on nearly everything. And then you hear that Anna and Carla agree on nothing. This can't be true. Each sentence alone is fine, but the three together contradict each other. A kernel is valid if it never tells you such a story, for any group of friends.

In formulas: a kernel is a covariance. Take any places $\vect{x}_n$ and any numbers $c_n$, and mix the values of the function, $\sum_n c_n f(\vect{x}_n)$. This mix is a random number, and its variance can't be negative:

$$
\mathrm{Var}\Big[ \sum_n c_n f(\vect{x}_n) \Big] = \sum_{n, m} c_n \, c_m \, k(\vect{x}_n, \vect{x}_m) = \vect{c}^\top \mat{K} \vect{c} \ge 0
$$ (kern-valid-eq-valid)

**A formula is a kernel if this holds for all places and all numbers.** For one set of places, it is the same as saying that no eigenvalue of $\mat{K}$ is negative.

:::{prf:algorithm} Is my formula a kernel?
**Input:** a formula $k(\vect{x}, \vect{x}')$.

1. Is it symmetric? If not, stop.
2. Compute $\mat{K}$ for some hundred places, with the longest length that you would ever use, and look at the smallest eigenvalue ([Step 2](#kern-valid-step-2)). If it is clearly negative, it is not a kernel.
3. If it is not, you know nothing yet. Look for a proof: build the formula from rules ([Step 3](#kern-valid-step-3)), or show that its weights are not negative ([Step 4](#kern-valid-step-4)).
4. No proof? Take a kernel that is close to it and valid ([Step 5](#kern-valid-step-5)).

**Output:** yes, with a proof, or no, with a counterexample.
:::

(kern-valid-model)=
## What we assume

:::{prf:assumption} The Earth is a sphere
:label: kern-valid-a1
:enumerator: A1

All distances are on a sphere with a radius of 6,371 km.
:::

:::{aside}
**A1 breaks** a little: the Earth is a bit flat, and distances are wrong by up to about 0.5 %. For maps of this size it doesn't matter.
:::

:::{prf:assumption} The sea is the same everywhere
:label: kern-valid-a2
:enumerator: A2

Only the distance counts, not the direction, the latitude, or the land between two places.
:::

:::{aside}
**A2 breaks** at Panama. The Pacific and the Atlantic are close there, and have nothing to do with each other.
:::

(kern-valid-step-1)=
### Step 1: The smallest contradiction

Two places can't contradict each other, as long as the similarity is between −1 and 1. With three places it is possible.

::::{figure}
:label: fig-kern-valid-three

:::{anywidget} figures/valid.mjs
:css: figures/start.css

{
  "figure": "three",
  "alt": "On the left three places A, B and C, with thick lines from A to B and from B to C, and a thin one from A to C. On the right the three eigenvalues of the matrix: one is negative"
}
:::

A and B are very similar, B and C too, but A and C are not. Make the last one larger until the orange bar is gone.
::::

With 0.9, 0.9 and 0.1, one eigenvalue is −0.22. For two similarities of 0.9, the third one has to be at least 0.62, and you can compute this: $2 \cdot 0.9^2 - 1$.

Now think of the simplest rule that people use for stations: "alike if they are closer than 1,000 km, and not alike otherwise". A is close to B, B is close to C, but A is too far from C. So we get 1, 1 and 0. **"Near or not near" is not a kernel.** It is a very popular way to write a covariance matrix, and it is wrong.

(kern-valid-step-2)=
### Step 2: Test it on your places

The test is one line: compute the matrix, and look at its smallest eigenvalue. We do this for our 300 places and some formulas that you may meet in papers:

| Formula | Smallest eigenvalue | |
|:--|--:|:--|
| one if closer than 1,000 km, else zero | −1.5 | not a kernel |
| $1 - d / 3000$ km, and zero after that | −0.07 | not a kernel |
| $\cos(2 \pi d / 10000$ km$)$ | −55 | not a kernel |
| $\tanh(2 \, \vect{x}^\top \vect{x}' - 1)$, on the unit sphere | −137 | not a kernel |
| RBF of the distance along the surface, 8,000 km | −0.15 | not a kernel |
| RBF of the distance through the Earth, 8,000 km | −0.00000000000002 | rounding |
| Matérn 1/2 of the distance along the surface, 8,000 km | 0.015 | passes |

**What is rounding, and what is not?** Your computer has 16 digits. The largest eigenvalue here is around 200, so errors of $10^{-14}$ to $10^{-13}$ are normal. A number like −0.15 or −0.0001 is not rounding.

**But passing the test is not a proof.** Look at the bell along the surface. With a length of 2,000 km the smallest eigenvalue is positive. At 3,000 km it is $-5 \times 10^{-11}$. This is tiny, but already some hundred times more than rounding. At 5,000 km it is −0.0004. So it depends on the length, and it also depends on the places. With 300 stations in Europe only, 5,000 km still passes, and at 8,000 km the smallest eigenvalue is −0.00000003. You would probably call this rounding, and then somebody uses your code for the globe.

This is why the test needs many places, spread far, and the longest length that you would use.

:::{dropdown} Code: the test

```python
import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
from kernellib.functional import great_circle_distance, lonlat_to_unit

jax.config.update("jax_enable_x64", True)

R = 6.371  # radius of the Earth, 1,000 km
smallest = lambda K: float(jnp.linalg.eigvalsh(K)[0])

X = jnp.asarray(places[seen])
d = great_circle_distance(X, X, radius=R)
u = lonlat_to_unit(X)

three = jnp.array([[1, 0.9, 0.1], [0.9, 1, 0.9], [0.1, 0.9, 1]])
print(smallest(three))  # -0.22
print(smallest(jnp.where(d <= 1, 1.0, 0.0)))  # -1.5
print(smallest(jnp.clip(1 - d / 3, 0)))  # -0.07
print(smallest(jnp.cos(2 * jnp.pi * d / 10)))  # -55
print(smallest(jnp.tanh(2 * u @ u.T - 1)))  # -137
for ell in (2.0, 5.0, 8.0):
    print(ell, smallest(jnp.exp(-0.5 * (d / ell) ** 2)))  # 0.0000, -0.0004, -0.15
print(smallest(jnp.exp(-d / 8)))  # 0.015
```
:::

(kern-valid-step-3)=
### Step 3: Prove it with rules

You don't have to be a mathematician to prove that a formula is valid. Most of the time you can build it from parts that you know. These are the rules, and we used all of them in chapter 2:

| Rule | Why | Where |
|:--|:--|:--|
| $k_1 + k_2$, and $a \, k$ with $a \ge 0$ | variances add up | [2.2](#kern-combine-step-1) |
| $k_1 \cdot k_2$ | the product of two independent functions has this covariance | [2.2](#kern-combine-step-2) |
| $a(\vect{x}) \, k(\vect{x}, \vect{x}') \, a(\vect{x}')$ | multiply the function with $a$ | [2.2](#kern-combine-step-3) |
| $k(w(\vect{x}), w(\vect{x}'))$ for any map $w$ | the same function, at other places | [2.3](#kern-input) |
| $\gvect{\phi}(\vect{x})^\top \gvect{\phi}(\vect{x}')$ | a sum of features with random weights | [2.4](#kern-basis) |
| weights on frequencies that are not negative | Bochner | [2.5](#kern-spectrum) |

What is *not* on the list is just as important: $k_1 - k_2$, $\max(k_1, k_2)$, "cut it off at some distance", and "replace the distance in a kernel by another distance".

The last one is our mistake. The RBF is a kernel of the *straight* distance between points in space. We took it, and put in another distance.

The rules also tell us how to repair it. Use the map rule. Each place on the globe is a point in three-dimensional space:

$$
w(\text{lon}, \text{lat}) = r \, \big( \cos \text{lat} \cos \text{lon}, \; \cos \text{lat} \sin \text{lon}, \; \sin \text{lat} \big)
$$ (kern-valid-eq-map)

In kernellib this is `Chordal`, from [page 2.3](#kern-input). Then the RBF of $w(\vect{x})$ and $w(\vect{x}')$ is valid, for every length. The distance in it is the straight way *through* the Earth, called the {term}`chord <Chord distance>`. For places that are close, the two distances are nearly the same: at 2,000 km the chord is 0.4 % shorter. On the other side of the Earth it is 12,742 km instead of 20,015 km.

(kern-valid-step-4)=
### Step 4: Look at the weights

On [page 2.5](#kern-spectrum-idea) we saw that a stationary kernel is valid if its weight on each frequency is not negative. The globe has frequencies, too. The slowest wave is a constant, the next one goes once around the Earth, then twice, and so on. For a kernel of the angle $\theta$ between two places, the weights are [@schoenberg1942positive]:

$$
a_n = \frac{2 n + 1}{2} \int_0^{\pi} k(\theta) \, P_n(\cos \theta) \, \sin \theta \; \mathrm{d}\theta
$$ (kern-valid-eq-weights)

$P_n$ is the Legendre polynomial of degree $n$. **The kernel is valid on the globe if no $a_n$ is negative, and only then.** This is a real proof, and it is for all places at once.

::::{figure}
:label: fig-kern-valid-weights

:::{anywidget} figures/valid.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "The weight on the first 21 degrees for the RBF along the surface with 8,000 km, on a scale with powers of ten to both sides. The first four are positive, and then every second one is negative"
}
:::

Find the length at which the first orange bar comes. Then try the other three kernels.
::::

The large negative weights come when the bell is still large on the other side of the Earth. There, at the opposite point, all ways meet, and a bell has a sharp corner instead of a flat end. A corner needs many fast waves with changing signs.

In theory the situation is even worse. For the RBF, and for every Matérn with $\nu > 1/2$, there are negative weights for *every* length [@gneiting2013spheres]. With a short length they are so small that no computer can see them. With a long one they destroy your map.

**The Matérn 1/2 is the exception.** $\exp(-d / \ell)$ is valid along the surface, for every length. So if you want to use the way of a ship, take this one.

:::{dropdown} Code: the weights on the globe

```python
c, w = np.polynomial.legendre.leggauss(4000)  # the cosine of the angle
P = np.polynomial.legendre.legvander(c, 20)
theta = np.arccos(c)


def weights(k):
    return (2 * np.arange(21) + 1) / 2 * (P.T @ (w * k(R * theta)))


for ell in (2, 5, 8):
    print(ell, weights(lambda d: np.exp(-0.5 * (d / ell) ** 2)).min())
# 2: 0.0000, 5: -0.00002, 8: -0.004
print(weights(lambda d: np.exp(-d / 8)).min() > 0)  # True
```
:::

(kern-valid-step-5)=
### Step 5: Repair it

You found a negative eigenvalue. What now?

1. **Take another kernel that is valid.** This is nearly always possible. For example, the chord instead of the way along the surface. Or a smooth cut instead of a hard one. The function $(1 - d/c)^4 \, (1 + 4 d / c)$ up to the distance $c$ and zero after it is a kernel if $d$ is the chord [@wendland1995]. With $c$ = 3,000 km its smallest eigenvalue is 0.007.
2. **Add noise.** If the noise variance is larger than the worst negative eigenvalue, the solve works again. For the bell with 8,000 km this needs 0.17, for a kernel of size one. But this noise has nothing to do with the real noise of the data, the map forgets most of what you measured, and with other places it may break again.
3. **Set the negative eigenvalues to zero.** This gives the closest valid matrix. But it is a matrix and not a kernel. It doesn't tell you what to do with a new place.

**Use 1.** The other two hide the problem.

(kern-valid-step-6)=
### Step 6: Write your own kernel

Now you have a formula, and you know that it is valid. In kernellib you write a small class. There are three to start from, and the choice decides what you get for free:

| You can write | Start from | You get |
|:--|:--|:--|
| only the whole matrix | `AbstractKernel` | sums, products, solves, ridge regression |
| $k$ for one pair of points | `AbstractPointwiseKernel` | the same, plus solves that never store the matrix, and derivatives |
| a function of $\lVert \vect{x} - \vect{x}' \rVert^2 / \ell^2$ | `AbstractStationaryKernel` | the same, plus a length for each column, and random features if you give the spectrum |

**Take the lowest row that fits.** Here is one example for each.

:::{dropdown} Code: three kernels of our own

```python
import equinox as eqx


# 1. the whole matrix: how much two histograms overlap. Valid, since min(a, b)
#    is a product of features: "is a above t?" times "is b above t?", summed over t
class Overlap(kl.AbstractKernel):
    def __call__(self, X1, X2):
        return jnp.minimum(X1[:, None, :], X2[None, :, :]).sum(-1)


# 2. one pair: the Matérn 1/2 along the surface, from longitude and latitude
class AlongTheSurface(kl.AbstractPointwiseKernel):
    lengthscale: jax.Array = eqx.field(converter=jnp.asarray)

    def pairwise(self, x, y):
        way = great_circle_distance(x[None], y[None], radius=R)[0, 0]
        return jnp.exp(-way / self.lengthscale)


# 3. a function of the scaled distance: the Cauchy kernel, 1 / (1 + d² / ℓ²)
class Cauchy(kl.AbstractStationaryKernel):
    lengthscale: jax.Array = eqx.field(default=1.0, converter=jnp.asarray)
    variance: jax.Array = eqx.field(default=1.0, converter=jnp.asarray)

    def shape(self, r2):
        return 1 / (1 + r2)

    def sample_unit_frequencies(self, key, shape, dtype=None):
        # a mix of RBFs: first draw how wide its bump is, then the frequency
        one, two = jax.random.split(key)
        wide = jax.random.exponential(one, (*shape[:-1], 1), dtype)
        return jnp.sqrt(2 * wide) * jax.random.normal(two, shape, dtype)


# the histograms: shares of 20 samples in 6 classes
shares = jax.random.dirichlet(jax.random.key(0), jnp.ones(6), (20,))
print(smallest(Overlap()(shares, shares)) > 0)  # True

# along the surface: the same matrix as before, and a solve without a matrix
own = AlongTheSurface(8.0)
print(abs(own(X, X) - jnp.exp(-d / 8)).max() < 1e-9)  # True
A = kl.to_operator(own, X, noise=0.01, implicit=True)
print(A.mv(jnp.ones(300)).shape)  # (300,)

# Cauchy: the same as a rational quadratic, and random features work
cauchy, x = Cauchy(lengthscale=0.7), jnp.linspace(0, 3, 50)[:, None]
known = kl.RationalQuadratic(lengthscale=0.7 / jnp.sqrt(2), alpha=1.0)
print(abs(cauchy(x, x) - known(x, x)).max() < 1e-12)  # True
F = kl.RandomFourierFeatures(20_000, jax.random.key(1)).fit(cauchy, x)(x)
print(abs(F @ F.T - cauchy(x, x)).max() < 0.03)  # True: the spectrum is right
```
:::

Three things that go wrong often:

- **The derivative at distance zero.** $\sqrt{d^2}$ has no derivative at zero, and you get `nan` when you learn a length. `great_circle_distance` and the kernels of kernellib take care of this. A square root in your own `shape` or `pairwise` doesn't, so compute it with `jnp.where` twice: once for the input of the root, and once for the result.
- **The test of the spectrum.** If you write down frequencies, compare $\gvect{\phi}^\top \gvect{\phi}$ with the kernel, like in the last line of the code. A factor of $2 \pi$ is lost quickly.
- **The property `is_psd`.** kernellib believes you that your kernel is valid, also when you put a kernel into the wrong place, like a cosine into `Chordal`. If you need a formula that is not, like `Tanh`, set `is_psd` to false. Then you get a warning when you try to solve with it.

(kern-valid-solved)=
### Running example: The whole map

Now all of it for ten Decembers, 2011 to 2020. Each time we see other 300 places. For each length we choose the noise on the ten Decembers before, between $10^{-8}$ and 0.3 for a kernel of size one. The last column is for a fixed noise of 0.01, as in the figure at the top.

| Kernel | Distance | 2,000 km | 5,000 km | 6,000 km | 8,000 km | 8,000 km, noise 0.01 |
|:--|:--|--:|--:|--:|--:|--:|
| RBF | along the surface | 0.35 | 0.49 | 0.52 | 0.59 | **14.4** |
| RBF | through the Earth | 0.35 | 0.41 | 0.41 | 0.41 | 0.50 |
| Matérn 3/2 | along the surface | 0.29 | 0.30 | 0.31 | 0.40 | 0.40 |
| Matérn 3/2 | through the Earth | 0.29 | 0.30 | 0.30 | 0.30 | 0.34 |
| Matérn 1/2 | along the surface | 0.31 | 0.31 | 0.31 | 0.31 | 0.31 |

(errors in °C; the mean of the 300 places has 0.63, and the nearest place 0.39)

**The bell along the surface is fine until it isn't.** At 2,000 km nobody would notice anything. At 5,000 km the map is still not terrible, but it is worse than through the Earth. At 8,000 km with a noise of 0.01 the mean error of the ten maps is 14 °C. This is mostly the map of 2015, with 117 °C. The others are "only" wrong by a few degrees.

**The noise hides it.** If the program may choose the noise, it takes 0.3, the largest value that we allow. So it says that the data are very noisy, only to survive the broken kernel. Then no number looks strange, but the error is 0.59 °C, and the simple mean has 0.63. If you find a noise that is much larger than you expect, look at the eigenvalues.

**The Matérn 3/2 breaks more quietly,** and this is more dangerous. At 8,000 km its error goes from 0.30 to 0.40 °C. You would think that the length is not good, and you would never look for a wrong kernel.

And who uses 8,000 km? The most popular [rule of thumb](#kern-reach-step-1) for the length is the median distance between the places. Here it is 9,860 km. So the default of many programs brings you exactly there.

:::{dropdown} Code: the map

```python
y, middle = jnp.asarray(warmer[seen]), warmer[seen].mean()
every, truth = jnp.asarray(places), jnp.asarray(warmer)


def error(K, across, noise=0.01):
    """Solve without Cholesky, since K may not be a covariance."""
    guess = middle + across @ jnp.linalg.solve(K + noise * jnp.eye(300), y - middle)
    return float(jnp.sqrt((area * (guess - truth) ** 2).sum()))


far = great_circle_distance(every, X, radius=R)
bell = lambda way: jnp.exp(-0.5 * (way / 8) ** 2)
print(error(bell(d), bell(far)))  # 116

k = kl.Chordal(kl.RBF(lengthscale=8.0), radius=R)
print(error(k(X, X), k(every, X)))  # 0.55

k = kl.Chordal(kl.Matern(lengthscale=2.0, nu=1.5), radius=R)
A = kl.to_operator(k, X, noise=0.01)
guess = middle + k(every, X) @ gaussx_linalg.solve(A, y - middle)
print(float(jnp.sqrt((area * (guess - truth) ** 2).sum())))  # 0.32
```
:::

(kern-valid-cost)=
## What it costs

The test needs the eigenvalues of one matrix, about $\tfrac{4}{3} N^3$ operations. **Numbers check.** For $N$ = 300 these are $3.6 \times 10^7$, which takes some milliseconds ✓. So put it into the tests of your code. There is no excuse.

The weights on the globe are one integral for each degree. For 20 degrees and 4,000 points this is nothing.

(kern-valid-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-valid-a1), a sphere | you need metres | nothing, on a map of 2 degrees | an ellipsoid, and again the points in space |
| [A2](#kern-valid-a2), only the distance counts | land between two seas, currents, latitude | errors along the coasts | a distance around the land is again not safe. [Graphs](#kern-ch12) can do it |
| The kernel is valid | another distance in a known kernel, a hard cut | Cholesky fails, negative variances, or just a bad map | [Step 5](#kern-valid-step-5) |
| The test is enough | few places, close together, short lengths | nothing, until somebody uses it elsewhere | a proof from [Step 3](#kern-valid-step-3) or [Step 4](#kern-valid-step-4) |

(kern-valid-which)=
## What to use for which distance

| Your inputs | Safe | Not safe |
|:--|:--|:--|
| places on the globe | RBF, Matérn, rational quadratic with the points in space (`Chordal`); Matérn 1/2 along the surface | RBF and Matérn 3/2, 5/2 along the surface |
| hours, months, angles | the same three, with the points on a circle (`Periodised`); `Periodic` | RBF of the shorter way around the circle |
| a line | every kernel of this series | a hard cut at some distance |
| two or more columns | RBF, Matérn, rational quadratic of the distance; products over the columns | `Cosine` and `Periodic` of the distance |
| ways along rivers or around land | [kernels on graphs](#kern-ch12) | any known kernel with the new distance in it |
| histograms | the overlap, or a kernel on their square roots | RBF of a distance that you found somewhere, without a proof |

(kern-valid-chapter)=
## The rest of the chapter

Now we know that our kernel is a kernel. [The next page](#kern-rank) asks how much it can hold: how many different patterns are there really in its matrix, and what does this mean for our 300 places?

(kern-valid-reference)=
## Words and symbols

{term}`Evidence` and {term}`amplitude` are explained on [page 2.2](#kern-combine), {term}`Matérn` on [page 2.1](#kern-base-reference), and {term}`spectral density` on [page 2.4](#kern-basis-reference). New here are:

:::{glossary}
Valid kernel
: A formula that is a covariance for every set of places. In the literature it is called *positive definite*, or *positive semidefinite*.

Chord distance
: The straight line between two places on the globe, through the Earth.

Great-circle distance
: The shortest way between two places along the surface of the globe.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | places that we see | — | — |
| $\vect{x}_n$ | a place: longitude and latitude | $\mathbb{R}^{2}$ | degrees |
| $w(\vect{x})$ | the same place in space | $\mathbb{R}^{3}$ | km |
| $\vect{c}$ | numbers of a mix | $\mathbb{R}^{N}$ | — |
| $d$, $\ell$ | distance, length of the kernel | $\mathbb{R}_{\ge 0}$ | km |
| $r$ | radius of the Earth | $\mathbb{R}$ | km |
| $\theta$ | angle between two places, seen from the middle of the Earth | $[0, \pi]$ | — |
| $a_n$, $P_n$ | weight on degree $n$, Legendre polynomial | $\mathbb{R}$, $\to \mathbb{R}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-world-map/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-world-map).

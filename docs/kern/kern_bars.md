---
title: "5.2 · Bayesian linear regression → Gaussian process"
subtitle: "Kernel tutorials · predict"
short_title: "5.2 Gaussian process"
description: "A Gaussian process has the same mean as kernel ridge regression, and adds two things: an error bar for each guess, and a score for each kernel. We compute both for a weather satellite and the buoys below it, and then we check if the bars are right, on new days and at the edge of the picture, where the process has never seen a buoy."
label: "kern-bars"
date: "2026-12-27"
keywords: ["kernel", "Gaussian process", "kernel ridge regression", "error bar", "marginal likelihood", "evidence", "calibration", "extrapolation", "sea surface temperature", "GOES-16", "kernellib"]
abbreviations:
  GOES: Geostationary Operational Environmental Satellite, the weather satellites of the United States
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

A Gaussian process says the same numbers as kernel ridge regression, to ten digits. But it also says how sure it is, and how well a kernel fits to the data. In this tutorial we add these two things to the solve from the last page, with a few lines of code. Then we ask if we can trust them. On new days, 96 % of the buoys are inside two bars, and it should be 95 %. This looks perfect, but the bars are too long in the middle of the picture, and everywhere a few errors are much larger than the bars allow. And where the process has never seen a buoy, its bars grow, but not enough: only 60 to 76 % are inside. They still help, because they tell us which guesses to throw away. But a plain distance does this just as well.

+++

(kern-bars-problem)=
## The problem

On the [last page](#kern-dials) we guessed the temperature of the sea from a weather satellite with kernel ridge regression. At the edge of the picture, where we had no buoys, one of our fits was 5 °C wrong, and nothing in its answer told us. **How can a method say "I don't know"?**

### Running example: The satellite and the buoys, once more

GOES-16 sees the sea about 6 °C too cold, because the damp air is in the way, and drifting buoys tell us the truth [@elipot2016]. We use the same thousand pixels as on the last page to choose a kernel. Then we guess all 3,568 pixels.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Clear pixels with a buoy | — | 3,568 | — |
| The ones that we learn from | $N$ | 1,000 | — |
| Columns: three from the infrared channels, and the slant of the view | $D$ | 4 | — |
| Error of a guess on a new day, on the last page | — | 0.7 | °C |

First again with 60 pixels and only one column, because then we can see everything.

::::{figure}
:label: fig-kern-bars-band

:::{anywidget} figures/bars.mjs
:css: figures/start.css

{
  "figure": "band",
  "alt": "Sixty pixels as dots and a smooth curve through them. A blue band around the curve is thin where there are many dots, and wide on both sides where there are none. A green band around it has the noise added"
}
:::

The guess with two error bars up and down. Blue is what we don't know about the curve, green is the noise of a single buoy. Turn the length down, and look where the blue band opens.
::::

:::{dropdown} Code: the table

The figures of [page 4.2](#kern-routes) carry the table with them, and we take it from there.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/routes.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])


def numbers(packed, by=1000, kind=np.int16):
    return np.frombuffer(base64.b64decode(packed), kind) / by


warm, to12, to8 = (numbers(v) for v in data["x"][:3])
slant = numbers(data["x"][3], 100)
X = np.c_[warm, to12, to8, slant]
y = warm + numbers(data["cold"])  # what the buoys measured
day = numbers(data["day"], 1, np.int8)
known = np.zeros(len(y), bool)
known[np.random.default_rng(0).permutation(len(y))[:1000]] = True
```
:::

(kern-bars-idea)=
## The idea

**ELI5: a map drawn from ships' logs.** Old sailors drew a coast where their ships had been, and wrote "unknown" where nobody had sailed. A Gaussian process does this with numbers. Close to a measurement, it is nearly as sure as the measurement. Between two of them it is a bit less sure. And far away it says: "I only know what I knew before the trip."

The trick is not to look for one curve, but to think of many. Before the data, all curves that the kernel likes are possible. Each pixel throws away the curves that don't pass near it. The ones that survive have a mean, and they have a spread. The mean is the guess, and the spread is the error bar.

:::{prf:algorithm} Gaussian process regression
**Input:** rows $\mat{X}$, targets $\vect{y}$, a new row $\vect{x}_*$, a kernel $k$, a ridge $c$.

1. Take the mean $m$ out of $\vect{y}$, and compute $\mat{L} \mat{L}^\top = \mat{K} + c \, \mat{I}$ (Cholesky).
2. The guess: $f_* = m + \vect{k}_*^\top \gvect{\alpha}$, with $\gvect{\alpha} = (\mat{K} + c \, \mat{I})^{-1} (\vect{y} - m)$. This is kernel ridge.
3. The size of the kernel: $s^2 = (\vect{y} - m)^\top \gvect{\alpha} / N$, and the noise: $\sigma_\varepsilon^2 = c \, s^2$.
4. The bar: $v_* = s^2 \, (k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1} \vect{k}_*)$, plus $\sigma_\varepsilon^2$ for a new buoy.
5. The score: $\log p(\vect{y})$, from the diagonal of $\mat{L}$.

**Output:** a guess, an error bar, and a score for the kernel.
:::

(kern-bars-model)=
## What we assume

:::{prf:assumption} The truth is one of the kernel's curves
:label: kern-bars-a1
:enumerator: A1

Before we see data, the truth is a random function with covariance $s^2 k(\vect{x}, \vect{x}')$. So we don't only say that it is smooth, we also say how smooth and how large.
:::

:::{aside}
**A1 breaks** when the kernel can't make a curve like the truth. Then the process is sure and wrong. See [step 5](#kern-bars-step-5).
:::

:::{prf:assumption} The noise is Gaussian, and has one size
:label: kern-bars-a2
:enumerator: A2

Each buoy differs from the curve by a random number with standard deviation $\sigma_\varepsilon$, the same for all pixels, and each on its own.
:::

:::{aside}
**A2 breaks** here: the edge of the picture is noisier than the middle. See [step 4](#kern-bars-step-4).
:::

:::{prf:assumption} The settings are known
:label: kern-bars-a3
:enumerator: A3

We choose one length and one ridge, and then act as if they were true. The bars don't know that we had to choose.
:::

:::{aside}
**A3 breaks** with few data. Then many settings are about as good, and we should [average over them](https://jejjohnson.github.io/pyrox/gp-unknowns/).
:::

(kern-bars-step-1)=
### Step 1: The same mean

On [page 1.1](#kern-readings) we saw that a kernel can be read as a covariance: how much two values move together, before we have measured anything. Bayesian linear regression does the same with weights. It says that the weights are random, and lets the data narrow them down. With a kernel in the place of the dot product, this is a {term}`Gaussian process`.

If all values are Gaussian together, then the best guess for a new one is a formula from the textbook:

$$
\begin{aligned}
f_* &= m + s^2 \vect{k}_*^\top (s^2 \mat{K} + \sigma_\varepsilon^2 \, \mat{I})^{-1} (\vect{y} - m) \\
&= m + \vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1} (\vect{y} - m), \qquad c = \sigma_\varepsilon^2 / s^2
\end{aligned}
$$ (kern-bars-eq-mean)

The second line is kernel ridge regression, without any change. With kernellib and with our own few lines, the two guesses differ by less than 0.000000001 °C. **So the ridge has a meaning now: it is the variance of the noise, divided by the variance of the signal.** And if you only want the guess, you don't need the word "Gaussian" at all.

(kern-bars-step-2)=
### Step 2: The bar

What is new is the variance around the guess:

$$
v_* = s^2 \Big( \underbrace{k(\vect{x}_*, \vect{x}_*)}_{\text{before the data}} - \underbrace{\vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1} \vect{k}_*}_{\text{what the data took away}} \Big)
$$ (kern-bars-eq-bar)

Read it from left to right. We begin with everything that we don't know. Then each pixel nearby takes a bit away. Far from all pixels, $\vect{k}_*$ is zero, nothing is taken away, and the bar is as large as at the start.

There is something odd in this formula: $\vect{y}$ is not in it. The bar only depends on *where* we have measured, and not on *what*. This is useful: once we have chosen the kernel, the noise and the size, we can compute the bars for a new buoy before we send it out. But it is also a warning. The data only choose these few settings. If one corner of the data is full of surprises, the bars there don't get longer than elsewhere.

A bar has two parts, and it matters which one you want. The square root of $v_*$ says where the curve is. If we want to know where the next buoy will be, we must add the noise, $v_* + \sigma_\varepsilon^2$. **More data make the first part small. The second part stays.**

Kernel ridge only needs the ratio $c$. But a bar has units, so now we also need the size $s$. For given $k$ and $c$ there is a formula for the best one, step 3 in the algorithm.

:::{dropdown} Code: the guess, the bar and the score

```python
def process(old, new, kernel, c):
    """Learn from the rows `old`: the guess, both variances, and the log evidence."""
    m, s, mean, n = X[old].mean(0), X[old].std(0), y[old].mean(), old.sum()
    A, B = jnp.asarray((X[old] - m) / s), jnp.asarray((X[new] - m) / s)
    z = jnp.asarray(y[old] - mean)
    L = jnp.linalg.cholesky(kernel(A, A) + c * jnp.eye(n))
    half = jax.scipy.linalg.solve_triangular(L, z, lower=True)
    size = half @ half / n  # the variance of the kernel with the most evidence
    V = jax.scipy.linalg.solve_triangular(L, kernel(A, B), lower=True)
    unknown = size * (kernel.diag(B) - (V**2).sum(0))
    score = -n / 2 * (1 + jnp.log(2 * jnp.pi * size)) - jnp.log(jnp.diag(L)).sum()
    return mean + np.asarray(V.T @ half), np.asarray(unknown), c * size, float(score)


rbf = kl.RBF(lengthscale=8.0)
f, unknown, noise, score = process(known, ~known, rbf, 1e-3)

# the same mean as kernel ridge
m, s = X[known].mean(0), X[known].std(0)
A, B = jnp.asarray((X[known] - m) / s), jnp.asarray((X[~known] - m) / s)
mean = y[known].mean()
ridge = kl.KRR(kernel=rbf, regularization=1e-3 / 1000).fit(
    A, jnp.asarray(y[known] - mean)
)
print(abs(mean + ridge.predict(B) - f).max())  # 8e-11
print(float(noise**0.5), unknown.min() ** 0.5, unknown.max() ** 0.5)  # 0.62 0.04 0.88
```
:::

(kern-bars-step-3)=
### Step 3: A score for the kernel

On the last page we chose the length and the ridge by leaving out pixels and days. A Gaussian process has another way. Since it says how likely each curve is, it can also say how likely our data were, before we saw them. This is the {term}`evidence`:

$$
\log p(\vect{y}) = \underbrace{-\tfrac{N}{2} \log (2 \pi \mathrm{e} \, \sigma_\varepsilon^2)}_{\text{how close the fit is}} \; \underbrace{- \tfrac12 \log \det (\mat{I} + \mat{K} / c)}_{\text{the price for freedom}}
$$ (kern-bars-eq-evidence)

This form holds for the best size $s$. The first part gets better when less noise is left. The second part gets worse when the kernel can make many different curves. A kernel that can do anything gives only a little probability to each possible set of data, also to ours.

::::{figure}
:label: fig-kern-bars-score

:::{anywidget} figures/bars.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "A table of 80 colored cells, 8 lengths by 10 ridges. The best score is at length 8 and ridge 0.001, and the good cells lie on a diagonal band. The fit alone is best at the lower left, the price alone is best at the right"
}
:::

How far each setting is below the best one, in nats. Look at "Only the fit" and "Only the price". One wants the lower left corner, the other one the right side.
::::

The evidence chooses a length of 8 and a ridge of 0.001. This is between the choices of the last page: with one pixel left out it was a length of 4, and with one day left out 16. All three have an error of 0.65 to 0.68 °C on a left-out day, so here it makes no difference.

We can also compare kernels that have nothing in common. For the same thousand pixels:

| Kernel, each with its best ridge | Log evidence, nats | Noise, °C |
|:--|--:|--:|
| Straight line | −1,150 | 0.75 |
| RBF, length 2 | −1,053 | 0.58 |
| Straight line + RBF, length 2 | −1,005 | 0.63 |
| RBF, length 8 | −998 | 0.62 |

The RBF with length 2 has the smallest noise, but it pays too much for it. The straight line is cheap, but it leaves too much noise. The last two are too close to call. In the sum, the line has a variance of 100 next to an RBF with 1. We chose this by hand, and with 1 and 1 the score is −997. Leaving things out and the evidence often agree. When they don't, ask what you need. **Leaving out days asks: how good is the guess on a new day? The evidence asks: is this story about the data likely?** The second question also sees the bars, but it believes A1 and A2.

:::{dropdown} Code: the score for some settings

```python
for length in 2.0, 4.0, 8.0, 16.0:
    k = kl.RBF(lengthscale=length)
    print(
        length, [round(process(known, known, k, c)[3]) for c in (1e-4, 1e-3, 1e-2, 0.1)]
    )
# 2.0 [-1308, -1144, -1053, -1112]
# 4.0 [-1068, -1016, -1002, -1088]
# 8.0 [-1011, -998, -1018, -1182]
# 16.0 [-1008, -1020, -1108, -1453]
```
:::

(kern-bars-step-4)=
### Step 4: Are the bars right?

A guess can be checked, and a bar can too. If the bars are right, 68 % of the buoys are inside one bar, and 95 % inside two. We test it on new days: each day is guessed from the thousand pixels, but only from those of the other days, and they also choose the length and the ridge.

::::{figure}
:label: fig-kern-bars-honest

:::{anywidget} figures/bars.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "Error and bar against the slant of the view. The bar is flat at about 0.63 °C. The error goes up from 0.3 °C in the middle of the picture to about 0.9 °C at the edge. The typical error only goes from 0.4 to 0.7 °C"
}
:::

The bar and the real error, for each slant of the view. The typical error is 1.48 times the median, so a few large errors don't count. For Gaussian errors, all three would be the same line.
::::

If we only look at the sum, it is very good: the error is 0.69 °C, the bar is 0.63 °C, and 96 % of the buoys are inside two bars. But look at the lines.

**In the middle of the picture the bars are too long.** Below 40° of slant, 87 % of the buoys are inside one bar, and it should be 68 %. The reason is A2. Nearly the whole bar is noise, because with a thousand pixels the curve itself is known to 0.1 °C. And we allowed only one size of noise. Straight below the satellite the way through the air is short, and the typical error is about 0.4 °C. At the edge it is 0.6 to 0.7 °C. The process can't tell us this, because we didn't let it.

**Everywhere, a few errors are far too large.** At the edge, 95 % of the buoys are inside two bars, just as they should be. But the ones outside are so far outside that the error goes up to 0.9 °C. Perhaps a cloud was hidden in these pixels. With a Gaussian, this would nearly never happen.

So a good total can hide two mistakes. To repair them, one needs [a noise that changes from place to place](https://jejjohnson.github.io/pyrox/gp-unknowns/), or [one with outliers](https://jejjohnson.github.io/pyrox/gp-sites/).

:::{dropdown} Code: check the bars on new days

Here we keep the length 8 and the ridge 0.001 for all days. The evidence chooses the same two on each of the twelve.

```python
off, bar = np.empty(len(y)), np.empty(len(y))
for t in range(12):
    new = day == t
    f, unknown, noise, _ = process(known & ~new, new, rbf, 1e-3)
    off[new], bar[new] = f - y[new], np.sqrt(unknown + noise)
print(np.sqrt(np.mean(off**2)), np.sqrt(np.mean(bar**2)))  # 0.69 0.63
print(np.mean(abs(off) < bar), np.mean(abs(off) < 1.96 * bar))  # 0.79 0.96
```
:::

(kern-bars-step-5)=
### Step 5: Where there are no data

Now the test that this page is about. As on the last page, we learn from the 2,015 pixels in the middle of the picture, and guess the 1,553 pixels at the edge. Does the process notice that it has never been there? The ridge of each kernel is the one with the most evidence in the middle. The length of 8 comes from step 3, where the pixels of the edge had a say, but the pixels of the middle alone choose the same one.

::::{figure}
:label: fig-kern-bars-edge

:::{anywidget} figures/bars.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "For the RBF with length 2, the error is about 0.5 °C up to 50 degrees and then goes up to 6.5 °C. The bar also goes up, but only to 1.3 °C"
}
:::

Error and bar for four kernels. The gray part was never seen.
::::

| Kernel | Error, °C | Bar, °C | Inside two bars |
|:--|--:|--:|--:|
| Straight line | 1.27 | 0.49 | 60 % |
| RBF, length 2 | 5.19 | 0.93 | 76 % |
| RBF, length 8 | 1.95 | 0.61 | 73 % |
| Straight line + RBF, length 2 | 1.25 | 0.60 | 69 % |

(The errors are a bit different from the last page, because now the evidence has chosen the ridge.) The bars of the RBF do grow at the edge. But they are far too short, and it should be 95 % in the last column. This is A1. The bar is right if the truth is one of the kernel's curves, with the size that we found in the middle. But at the edge the air does something that it doesn't do in the middle.

The straight line has the fewest buoys inside its bars, although its error is small. It thinks that it knows its five weights very well, so its bar doesn't grow at all. **A bar knows how far away the data are. It doesn't know that the model is wrong.** A stiff model is sure everywhere.

So are the bars useless? No. We can use them to sort.

::::{figure}
:label: fig-kern-bars-keep

:::{anywidget} figures/bars.mjs
:css: figures/start.css

{
  "figure": "keep",
  "alt": "Error at the edge against the share of guesses that we keep. For the RBF with length 2 the error falls from 5.2 °C with all of them to 1.5 °C with 80 percent and 1.0 °C with half. The line changes little"
}
:::

We throw away the guesses with the largest bars. The other two buttons are rules that need no Gaussian process.
::::

If we throw away a fifth of the guesses, the ones with the largest bars, the error of the short RBF goes from 5.2 to 1.5 °C. With the best half it is 1.0 °C. The size of the bars was wrong, but the order is useful.

Is this the merit of the process? We compare with two simple rules. The first one drops the pixels with the largest slant. For the short RBF this hardly helps: with half of them, the error is still 4.4 °C. The slant alone is not what makes a pixel strange. The second rule drops the pixels that are farthest from the mean of the known ones, in all four scaled columns together. This is as good as the bars, and even a bit better for the short RBF: 1.1 °C with 80 % of the guesses. **So here the bar is not much more than a distance to the data.** It has the right units, and it knows the kernel and where each pixel is. With one cloud of data, the distance to its middle says the same. With data in many separate groups, only the bar would know about the gaps between them.

(kern-bars-test)=
## Does it work?

| Question | Answer |
|:--|:--|
| Is the guess better than with kernel ridge? | No, it is the same number |
| Does the evidence choose good settings? | Yes, as good as leaving out pixels or days |
| Are the bars right on new days? | On average yes. Too long in the middle of the picture, and a few errors are far outside |
| Are the bars right where we have never been? | No, 60 to 76 % inside instead of 95 % |
| Do large bars mark bad guesses? | Yes for the RBF, but the distance to the mean of the data does it just as well |

(kern-bars-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Cholesky | $\tfrac13 N^3$ | $8 N^2$ bytes |
| One guess | $N$ | — |
| One bar | $N^2$ | — |
| The score | $N$, after the Cholesky | — |

**Numbers check.** With $N = 1{,}000$, the Cholesky needs $3 \times 10^8$ operations, and one bar $10^6$ ✓. So 333 bars cost as much as the whole fit. A guess for each of the 29 million pixels of one picture (5,424 × 5,424) would be $3 \times 10^{10}$ operations, and the bars $3 \times 10^{13}$. **The bars are the expensive part of a map,** and not the fit. That's why there are [shortcuts for them](https://jejjohnson.github.io/pyrox/gp-caches/).

All fits for this page took 22 seconds. The numbers for the full picture are computed from the formulas, not run.

(kern-bars-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-bars-a1), one of the kernel's curves | the kernel is too stiff, or the truth changes its behaviour | short bars and large errors on a region left out | a more flexible kernel, and use the bars only to sort |
| [A2](#kern-bars-a2), one Gaussian noise | some places are noisier, or there are outliers | the total is right, but not each group, or a few errors far outside | check the bars group by group, and look at the largest errors |
| [A3](#kern-bars-a3), known settings | few data | two settings with nearly the same score and different bars | average over the settings |
| Rows are independent | groups of rows share an error | the bar of the curve is too small | leave out whole groups to check |

(kern-bars-which)=
## Which one to take

| You need | Take |
|:--|:--|
| only the guess | [kernel ridge](#kern-dials), it is the same number |
| to choose a kernel, with many rows | days or regions left out |
| to choose a kernel, with few rows | the evidence, because each row that you leave out hurts |
| to know which guesses to drop, or where to measure next | the bar of the curve, $v_*$ |
| the range where the next measurement will be | the bar with the noise, after you have checked it on new days |

And if the plain Gaussian process is not enough, the [Gaussian process series](https://jejjohnson.github.io/pyrox/tutorials/) begins where this page ends:

| Your problem | Where to go |
|:--|:--|
| what a Gaussian process is, slowly | [the opening page](https://jejjohnson.github.io/pyrox/gp-start/) |
| a grid, a time series or a mesh | Part I, the four forms |
| too many data | Part II, starting with [three approximations](https://jejjohnson.github.io/pyrox/gp-approx/) |
| counts, classes or outliers | Part II, starting with [the zoo of likelihoods](https://jejjohnson.github.io/pyrox/gp-zoo/) |
| unknown settings, inputs or noise | Part III, starting with [every unknown](https://jejjohnson.github.io/pyrox/gp-unknowns/) |
| several outputs or layers | Part IV, starting with [many functions](https://jejjohnson.github.io/pyrox/gp-many/) |

(kern-bars-chapter)=
## The rest of the chapter

So far we have guessed a number. But often we want an answer like "cloud" or "no cloud". Can the same solve do this? This is page 5.3, [the kernel classifier](#kern-ch5).

(kern-bars-reference)=
## Words and symbols

{term}`Gaussian process` and {term}`kernel ridge regression` are explained on [page 1.1](#kern-readings), and {term}`evidence` on [page 2.2](#kern-combine). New here is:

:::{glossary}
Calibration
: How well the error bars agree with the real errors. If 95 % of the readings are inside the 95 % bars, the bars are calibrated.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | pixels that we learn from, columns | — | — |
| $\mat{X}$, $\vect{x}_*$ | the scaled table, and a new row | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{D}$ | — |
| $\vect{y}$, $m$ | temperature of the buoys, and its mean | $\mathbb{R}^{N}$, — | °C |
| $\mat{K}$, $\vect{k}_*$ | the kernel between the old rows, and between the new and the old rows | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\mat{L}$ | the Cholesky factor of $\mat{K} + c \, \mat{I}$ | $\mathbb{R}^{N \times N}$ | — |
| $\gvect{\alpha}$ | one weight for each row | $\mathbb{R}^{N}$ | °C |
| $f_*$ | the guess | — | °C |
| $v_*$ | variance of the curve around the guess | — | °C² |
| $s$ | size of the kernel | — | °C |
| $\sigma_\varepsilon$ | noise of a buoy | — | °C |
| $c = \sigma_\varepsilon^2 / s^2$ | the ridge | — | — |
| $\ell$ | the length, in standard deviations of the columns | — | — |
| $\log p(\vect{y})$ | the log evidence | — | nats |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-error-bars/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-error-bars).

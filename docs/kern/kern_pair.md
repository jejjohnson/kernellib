---
title: "6.2 · CCA → kernel CCA: what do two fields share?"
subtitle: "Kernel tutorials · find the structure"
short_title: "6.2 Kernel CCA"
description: "One map shows how warm the tropical Pacific is, another how much it rains. CCA finds the pairs of patterns that go together. With maps it always finds a correlation of 1, also with the rain of wrong years, so we need a penalty and new years. And we show when the kernel finds a pair that the straight method can't."
label: "kern-pair"
date: "2026-12-27"
keywords: ["kernel", "CCA", "canonical correlation analysis", "kernel CCA", "regularization", "El Niño", "sea surface temperature", "precipitation", "GPCP", "ERSST", "Pacific", "kernellib"]
abbreviations:
  CCA: Canonical correlation analysis
  PCA: Principal component analysis
  RBF: Radial basis function, the bell-shaped kernel
  GPCP: Global Precipitation Climatology Project, monthly rain from satellites and gauges
  ERSST: Extended Reconstructed Sea Surface Temperature, NOAA's monthly maps
  SVD: Singular value decomposition
---

+++ {"part": "abstract"}

PCA looks at one data set. CCA looks at two, and asks what they share. We use it for the tropical Pacific, with one map of the sea temperature and one map of the rain for each month. CCA with a kernel is short: a kernel PCA on each side, then divide each component by its size, and one SVD between the two. But there is a trap. With maps, the correlation on the months that we learn from is always 1, even if we take the rain of the wrong years. So we need a penalty, and new years for the test. With whole maps the kernel then brings no sure gain over the plain CCA. But if we describe the sea with a single number, the plain CCA has only one pair to find, and the kernel finds a second one that holds in new years: the rain doesn't follow the sea in a straight line.

+++

(kern-pair-problem)=
## The problem

On [page 6.1](#kern-bend) we had one data set, and asked how it varies. Now we have two, measured at the same times. We ask: **what do they have in common?**

One could do a PCA on each and compare the components. But the strongest pattern of the sea doesn't have to be the one that matters for the rain. CCA looks for both patterns at once [@hotelling1936cca]. It gives each month one score for the sea and one for the rain, and chooses the patterns such that the two scores are as similar as possible. Then it looks for a second pair that has nothing to do with the first, and so on.

### Running example: Sea and rain over the Pacific

Where the sea is warm, the air rises, and it rains. In a normal year, the warmest water and the most rain are in the west, near Indonesia. During El Niño, the warm water spreads to the east, and the rain follows it.

We take the sea temperature from ERSST [@huang2017ersst] and the rain from GPCP [@adler2018gpcp], between 20° S and 20° N. From each month we take away the mean of this calendar month. So we look at how much warmer, and how much wetter, it was than normal.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Months to learn from, 1979 to 2004 | $N$ | 312 | — |
| Months to choose the settings, 2005 to 2011 | — | 84 | — |
| Months for the test, 2012 to 2025 | — | 168 | — |
| Cells with a sea temperature, 2° wide | $D_x$ | 1,674 | — |
| Cells with rain, 2.5° wide | $D_y$ | 1,088 | — |

One month is much like the next, so these are not 312 independent samples. 26 years is closer to the truth.

::::{figure}
:label: fig-kern-pair-months

:::{anywidget} figures/pair.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Two maps of the tropical Pacific, one above the other. In December 1997 the sea is up to 5 °C warmer than normal along the equator in the east, and there is much more rain in the middle and the east"
}
:::

How much warmer and how much wetter it was than normal, for six months. In December 1988 it was the other way round, a La Niña.
::::

:::{dropdown} Code: the two data sets

The figures of this page carry a short version with them: each map as 40 numbers, its components on the 40 strongest patterns. In the years to learn, they hold 99.7 % of the variance of the sea and 80 % of the rain. So the results of the code are a bit different from the tables.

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
page = urllib.request.urlopen(HOME + "figures/pair.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
sea, rain = (
    np.frombuffer(base64.b64decode(data["patterns"][k]), np.int16).reshape(-1, 40) / 20
    for k in ("sea", "rain")
)
nino = np.array(data["nino"])[:, None]
old = slice(0, data["learn"])  # 1979 to 2004
new = slice(data["learn"] + data["choose"], None)  # 2012 to 2025
print(sea.shape, len(sea[old]), len(sea[new]))  # (564, 40) 312 168
```
:::

(kern-pair-idea)=
## The idea

**ELI5: two witnesses.** Two people saw the same accident, one from the street and one from a window. Each tells a long story, with many details that only they could see. You want to know what really happened. So you look for the parts on which both stories agree. That is CCA. But if the stories are long enough, and you are free to put the words together as you like, you will *always* find a version on which both agree, even if they saw two different accidents. So don't give yourself too much freedom, and ask both about another day.

:::{prf:algorithm} Kernel CCA
**Input:** two data sets $\mat{X}$ and $\mat{Y}$ with the same $N$ samples, a kernel for each, a penalty $\varepsilon$.

1. Do a kernel PCA of each side, with all components: $\mat{Z}_x$ with eigenvalues $\lambda^x_i$, and $\mat{Z}_y$ with $\lambda^y_j$.
2. Divide each component by $\sqrt{\lambda + \varepsilon}$.
3. Multiply the two tables, one number for each pair of components: $\mat{C} = \tilde{\mat{Z}}_x^\top \tilde{\mat{Z}}_y$.
4. Take the SVD, $\mat{C} = \mat{A} \gmat{\Sigma} \mat{B}^\top$. The scores of pair $m$ are $\tilde{\mat{Z}}_x \vect{a}_m$ and $\tilde{\mat{Z}}_y \vect{b}_m$.

**Output:** pairs of scores, also for new samples.
:::

With $k(\vect{x}, \vect{x}') = \vect{x}^\top \vect{x}'$ this is the plain CCA, with a penalty.

(kern-pair-model)=
## What we assume

:::{prf:assumption} What they share has few dimensions
:label: kern-pair-a1
:enumerator: A1

A few pairs of scores say most of what the two data sets have in common.
:::

:::{aside}
**A1 breaks** if each place in the sea has its own effect on the rain. Then make a map of regressions, one for each cell.
:::

:::{prf:assumption} It is the same in all years
:label: kern-pair-a2
:enumerator: A2

What we learn from 1979 to 2004 holds from 2012 on.
:::

:::{aside}
**A2 breaks** a bit, since the ocean gets warmer. A pattern that only follows the trend looks shared too, because both fields may have one.
:::

:::{prf:assumption} The samples are independent
:label: kern-pair-a3
:enumerator: A3

We don't use this for the fit, but we would need it to believe a correlation from the learned months.
:::

:::{aside}
**A3 breaks** here: an El Niño lasts about a year. So we test on whole new years, and draw whole years for the ranges.
:::

(kern-pair-step-1)=
### Step 1: From CCA to one SVD

Let $f$ be the score of the sea and $g$ the score of the rain. With kernels, both are weighted sums of kernels, so for the $N$ samples $\vect{f} = \tilde{\mat{K}}_x \gvect{\alpha}$ and $\vect{g} = \tilde{\mat{K}}_y \gvect{\beta}$. The kernel matrices are centred as on page 6.1. We want the two to be as similar as possible:

$$
\max_{\gvect{\alpha}, \gvect{\beta}} \;\; \gvect{\alpha}^\top \tilde{\mat{K}}_x \tilde{\mat{K}}_y \gvect{\beta}
\quad \text{with} \quad
\gvect{\alpha}^\top (\tilde{\mat{K}}_x^2 + \varepsilon \tilde{\mat{K}}_x) \gvect{\alpha} = 1,
\quad
\gvect{\beta}^\top (\tilde{\mat{K}}_y^2 + \varepsilon \tilde{\mat{K}}_y) \gvect{\beta} = 1
$$ (kern-pair-eq-problem)

The term with $\tilde{\mat{K}}^2$ is the size of the score, $\|\vect{f}\|^2$. Without it one could make the scores as large as one likes. The term with $\varepsilon$ is the penalty, $\varepsilon \|f\|_{\mathcal{H}}^2$, the same as in kernel ridge. We come to it in the next step.

Now we take the eigenvectors of the kernel matrix, $\tilde{\mat{K}}_x = \mat{U} \gmat{\Lambda} \mat{U}^\top$. The components of kernel PCA are $\mat{Z}_x = \mat{U} \gmat{\Lambda}^{1/2}$. We write $\gvect{\alpha}$ in a new way, $\gvect{\alpha} = \mat{U} \gmat{\Lambda}^{-1/2} (\gmat{\Lambda} + \varepsilon)^{-1/2} \vect{a}$. Then

$$
\begin{aligned}
\gvect{\alpha}^\top (\tilde{\mat{K}}_x^2 + \varepsilon \tilde{\mat{K}}_x) \gvect{\alpha} &= \vect{a}^\top \vect{a} = 1 \\
\vect{f} = \tilde{\mat{K}}_x \gvect{\alpha} &= \mat{Z}_x (\gmat{\Lambda} + \varepsilon)^{-1/2} \vect{a} = \tilde{\mat{Z}}_x \vect{a}
\end{aligned}
$$ (kern-pair-eq-white)

It is the same for the other side. What is left is $\max \vect{a}^\top \tilde{\mat{Z}}_x^\top \tilde{\mat{Z}}_y \vect{b}$ with two vectors of length one, and this is exactly what an SVD solves. **So kernel CCA is two kernel PCAs and one SVD** (the review of @hardoon2004cca has other ways to compute it).

The division has a simple meaning. PCA gives a strong component a large size. CCA doesn't care about the size, only about what is shared. So it makes all components equally large first, and this is called {term}`whitening`.

:::{dropdown} Code: CCA from two kernel PCAs

```python
def components(X, kernel, many):
    """Kernel PCA on the old months: the components of all months, and the eigenvalues."""
    pca = kl.KernelPCA(kernel, many).fit(jnp.asarray(X[old]))
    return np.asarray(pca.transform(jnp.asarray(X))), np.asarray(pca.eigenvalues)


def cca(first, second, penalty, pairs=2):
    """The scores of both sides for all months, learned from the old ones."""
    A, B = (Z / np.sqrt(v + penalty * v[0]) for Z, v in (first, second))
    U, _, V = np.linalg.svd(A[old].T @ B[old], full_matrices=False)
    return A @ U[:, :pairs], B @ V[:pairs].T


def correlation(P, Q):
    P, Q = P - P.mean(0), Q - Q.mean(0)
    return ((P * Q).sum(0) / np.sqrt((P**2).sum(0) * (Q**2).sum(0))).round(2)


linear = [components(X, kl.Linear(), 40) for X in (sea, rain)]
for penalty in (0.0, 0.01, 0.1):
    P, Q = cca(*linear, penalty)
    print(penalty, correlation(P[old], Q[old]), correlation(P[new], Q[new]))
# 0.0  [0.97 0.9 ] [0.92 0.76]
# 0.01 [0.97 0.87] [0.93 0.8 ]
# 0.1  [0.95 0.8 ] [0.91 0.74]
```
:::

(kern-pair-step-2)=
### Step 2: Why a correlation of 1 is a warning

Now we let it run, without any penalty. The first pair has a correlation of 1.00. Great? No. We did it again, but this time we gave each year of the sea the rain of *another* year. The correlation is again 1.00.

The reason is simple counting. We have 312 months and 1,674 cells. **With more cells than months, a weighted sum of the cells can hit any list of numbers that you like, one for each month.** (The only limit: each calendar month must have the mean zero, because we took its mean away. But that is true for the rain too.) So for any score of the rain there is a score of the sea that is equal to it. With an RBF this is always so, even with a single number as input, because it has endless features.

So the correlation on the learned months says nothing. Two things help:

- a **penalty** that forbids scores made of tiny components,
- and **new years** to test the pair.

::::{figure}
:label: fig-kern-pair-penalty

:::{anywidget} figures/pair.mjs
:css: figures/start.css

{
  "figure": "penalty",
  "alt": "Correlation of the first pair against the penalty. In the learned years it is 1 for a small penalty, for the right and for the wrong years. In new years it is 0.9 for the right years and about 0 or below for the wrong ones"
}
:::

The first pair, for each penalty. Solid: the right years. Dashed: the rain of wrong years, the mean of 20 shuffles. The penalty is given as a share of the largest eigenvalue of each side.
::::

Look at the solid orange line. In new years, the pair of the right years is good for all penalties: 0.89 with nearly none, and 0.91 with the one that we choose in step 3. The penalty helps, but it isn't what makes the pair real. El Niño is so strong that one can't miss it. The second pair is weaker, and needs more care.

And look at the green lines. A penalty of 0.01 leaves 0.98 for the right years and 0.85 for the wrong ones. If somebody shows you a correlation of 0.85 from a CCA of two maps, ask for the new years.

(kern-pair-step-3)=
### Step 3: What the sea and the rain share

We choose the penalty, and for the RBF also the two lengths, on the years 2005 to 2011. We take the settings with the best mean correlation of the first three pairs. Then we look at the years from 2012 on.

::::{figure}
:label: fig-kern-pair-pairs

:::{anywidget} figures/pair.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "The score of the rain against the score of the sea, a narrow cloud along the diagonal. Below it two maps: with the first pair, the sea is warmer in the middle and the east of the equator, and there is more rain in the same place"
}
:::

One dot is one month. The maps show the correlation of each cell with the score of its own side.
::::

- **The first pair is El Niño.** The sea is warmer from the date line to South America, and the rain is stronger there and weaker near Indonesia.
- **The second pair is about the place.** The warmest water is not in the east but near the date line, and the rain sits there too, a bit further to the west. This is often called the El Niño of the central Pacific.

| Correlation in new years | First pair | Second | Third |
|:--|--:|--:|--:|
| Linear kernel, so plain CCA with a penalty | 0.91 | 0.75 | 0.37 |
| … its range, if we draw the years again | 0.85 to 0.94 | 0.64 to 0.83 | 0.26 to 0.46 |
| RBF kernel | 0.88 | 0.75 | 0.56 |
| … its range | 0.75 to 0.92 | 0.63 to 0.84 | 0.31 to 0.71 |

**The RBF brings no sure gain here.** The first two pairs show nearly the same maps, and are equally good. The third pairs are two different patterns. That of the RBF holds a bit better, by 0.19, but the range of this difference goes from −0.06 to 0.39. With 14 new years we can't say more. And the third pair of the linear kernel partly follows the warming of the sea over the years, which is the trap of [A2](#kern-pair-a2).

This isn't so surprising. A weighted sum of 1,674 cells is already very free. It can take the difference of two places, or a pattern that is only there in strong years. So where is the kernel worth it?

:::{dropdown} Code: right years and wrong years

```python
def wide(X, factor):
    """An RBF with a length in typical distances."""
    X = jnp.asarray(X[old])
    return kl.RBF(lengthscale=factor * kl.estimate_lengthscale(X))


bent = [components(X, wide(X, 1.0), 250) for X in (sea, rain)]
wrong = rain.copy()
wrong[old] = np.roll(rain[old], 7 * 12, axis=0)  # the rain of seven years before
mixed = components(wrong, wide(wrong, 1.0), 250)
for name, side in {"right years": bent[1], "wrong years": mixed}.items():
    P, Q = cca(bent[0], side, 1e-4)
    print(name, correlation(P[old], Q[old]), correlation(P[new], Q[new]))
# right years [1. 1.] [0.93 0.82]
# wrong years [1. 1.] [-0.25  0.25]
```
:::

(kern-pair-step-4)=
### Step 4: Where the kernel finds more

People like to describe El Niño with one number: how much warmer the sea is than normal in a box in the middle of the Pacific, from 5° S to 5° N and 170° W to 120° W. This is **Niño 3.4**. So let us take this one number as the whole data set $\mat{X}$, and the map of the rain as $\mat{Y}$.

The plain CCA can make only one score from one number: the number itself. So **there is only one pair**, however many cells the rain has. The kernel can bend the number, so it can make a second score.

::::{figure}
:label: fig-kern-pair-one

:::{anywidget} figures/pair.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "Scores against Niño 3.4. The second score of the sea is a bowl: low near 0.5 °C, and high for very cold and very warm months. The scores of the rain in new years lie around it"
}
:::

The scores against Niño 3.4. The blue line is what the kernel makes of the number. The dots are the rain.
::::

The first pair always goes up, slowly on the cold side and fast on the warm side. It has 0.92 in new years, the same as plain CCA. The second pair is a **bowl**: high for the very cold and the very warm months, and low in between. In new years its correlation is **0.60** (0.45 to 0.74, if we draw the years again). It isn't perfect. In the warmest new months, the dots lie below the line.

What does it mean? We can see it in the rain itself, along the equator:

| Niño 3.4 is about … °C | −2 | −1.2 | −0.6 | 0 | 0.6 | 1.2 | 2 | 2.6 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Rain at 170° W to 120° W, mm a day more than normal | −1.7 | −1.3 | −0.9 | −0.6 | 0.0 | 1.7 | 4.7 | 7.1 |
| Rain at 150° E to 170° E | −3.5 | −2.3 | −0.9 | 0.5 | 1.5 | 1.1 | −0.1 | −0.4 |

In the first row, two degrees colder means 1 mm less, and two degrees warmer 5 mm more. That makes sense: where it hardly rains, it can't rain much less. In the second row it goes up and then down again, because a strong El Niño carries the rain past this place. **No straight line can do either of these.** The two pairs together describe the bend. The same has been found with neural networks [@hsieh2001nlcca].

:::{dropdown} Code: one number and a map

```python
one = components(nino, wide(nino, 2.0), 8)
P, Q = cca(one, bent[1], 0.003)
print(correlation(P[new], Q[new]))  # [0.92 0.65]
```
:::

(kern-pair-test)=
## Does it work?

| Question | Answer here |
|:--|:--|
| Do the sea and the rain share something? | yes: two pairs hold in new years, with 0.91 and 0.75 |
| Does the correlation on the learned months tell us? | no: it is 1.00 for the wrong years too |
| Does the penalty help? | a bit for the plain CCA: 0.91 with the penalty that we chose, 0.89 with nearly none. Not for the RBF, 0.88 with both |
| Is the RBF better with whole maps? | not surely. The first two pairs are equal |
| Is it better with one number? | yes: it finds a second pair, 0.60 in new years, where plain CCA has none |

(kern-pair-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Two kernel matrices | $N^2 (D_x + D_y)$ | $16 N^2$ bytes |
| Two kernel PCAs | about $20 N^3$ | $16 N^2$ bytes |
| The table between the components, and its SVD | about $20 N^3$ | $8 N^2$ bytes |
| A new penalty | only the last row again | — |

**Numbers check.** With $N = 312$: each matrix has 97,344 numbers, 0.8 MB. The work is about $40 \times 312^3 = 1.2 \times 10^9$ operations, less than a second ✓. The number of cells matters only for the kernel matrices. With covariances of the cells, plain CCA would need matrices with 1,674 and 1,088 rows. So for maps with many cells and few times, the kernel form is the cheaper one, also for the linear kernel.

All fits for this page took about 20 seconds, with the 20 shuffles.

(kern-pair-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-pair-a1), few pairs | everything is connected with everything | many pairs with middle correlations | regressions, or HSIC for one number that says how much ([page 8.1](#kern-link)) |
| [A2](#kern-pair-a2), the same in all years | both fields have a trend | a pair that is only the trend | take the trend away first, or test after taking it away |
| [A3](#kern-pair-a3), independent samples | always, for time series | ranges that are far too narrow | test on whole years, draw whole years |
| The penalty is large enough | more cells than samples | a correlation of 1 | choose it on years that you left out |

(kern-pair-which)=
## Which one to take

| You have | Take |
|:--|:--|
| one data set | PCA, or kernel PCA ([page 6.1](#kern-bend)) |
| two large sets of maps | plain CCA with a penalty, computed with the linear kernel |
| a few numbers on one side, and a relation that may bend | kernel CCA |
| two data sets, and one is clearly the target | a regression ([chapter 5](#kern-ch5)). CCA treats both sides the same |
| only the question *whether* they are related | HSIC and a test ([page 8.1](#kern-link)) |

In climate science, one often keeps only the first ten or so EOFs of each side and does CCA without a penalty. This is another way to give less freedom: a hard cut in the place of a soft one.

(kern-pair-reference)=
## Words and symbols

{term}`Kernel PCA` is explained on [page 1.2](#kern-verbs-reference), and centring on [page 6.1](#kern-bend-step-1). New here are:

:::{glossary}
Canonical correlation analysis
: Finds pairs of scores, one from each of two data sets, that are as strongly correlated as possible.

Whitening
: Scaling the components of a data set so that all have the same size and no two are correlated.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D_x$, $D_y$ | months, cells of the sea, cells of the rain | — | — |
| $\mat{X}$, $\mat{Y}$ | the two data sets | $\mathbb{R}^{N \times D_x}$, $\mathbb{R}^{N \times D_y}$ | °C, mm a day |
| $\tilde{\mat{K}}_x$, $\tilde{\mat{K}}_y$ | the centred kernel matrices | $\mathbb{R}^{N \times N}$ | — |
| $f$, $g$, $\vect{f}$, $\vect{g}$ | the scores as functions, and at the $N$ samples | —, $\mathbb{R}^{N}$ | — |
| $\gvect{\alpha}$, $\gvect{\beta}$ | one weight for each sample | $\mathbb{R}^{N}$ | — |
| $\varepsilon$ | the penalty | — | as $\lambda$ |
| $\mat{U}$, $\gmat{\Lambda}$, $\lambda_i$ | eigenvectors and eigenvalues of a centred kernel matrix | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M \times M}$, — | — |
| $\mat{Z}$, $\tilde{\mat{Z}}$ | the components of kernel PCA, and divided by $\sqrt{\lambda + \varepsilon}$ | $\mathbb{R}^{N \times M}$ | — |
| $\mat{C}$ | the table between the components of both sides | $\mathbb{R}^{M_x \times M_y}$ | — |
| $\mat{A}$, $\gmat{\Sigma}$, $\mat{B}$, $\vect{a}_m$, $\vect{b}_m$ | its SVD, and the weights of pair $m$ | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-sea-and-rain/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-sea-and-rain).

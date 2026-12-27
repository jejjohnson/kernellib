---
title: "5.4 · Local average → kernel smoothing"
subtitle: "Kernel tutorials · predict"
short_title: "5.4 Kernel smoothing"
description: "Kernel ridge regression solves for its weights. A kernel smoother only takes an average of the neighbours, with the kernel as the weight. We compare the two on a map of the sea temperature from 600 drifting buoys, and see where an average goes wrong, and how a small line through the neighbours repairs it."
label: "kern-smooth"
date: "2026-12-27"
keywords: ["kernel", "kernel smoothing", "Nadaraya-Watson", "local linear regression", "bandwidth", "boundary bias", "kernel ridge regression", "sea surface temperature", "drifting buoys", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  UTC: Coordinated universal time
---

+++ {"part": "abstract"}

The oldest way to guess a value between measurements is to take an average of the neighbours, where the close ones count more. A kernel is a good way to say "more". There is no matrix to solve, and nothing to fit. In this tutorial we make a map of the sea temperature from 600 drifting buoys, with such an average and with the solve from the last pages. With the same RBF kernel, the average is as good as the solve where a place has buoys all around it. But it is wrong where all the buoys are on one side: at the edge of the data it can't follow a slope. If we put a small line through the neighbours instead of a flat average, a good part of this goes away, and we still need no large matrix. The best map of all comes from the solve, but only with another kernel than the RBF.

+++

(kern-smooth-problem)=
## The problem

In this chapter, each guess began with a solve: we built the $N \times N$ matrix of the kernel, and solved for one weight per row. This is a lot of work, if all that we want is a value between some neighbours. **Can we skip the solve, and what do we lose?**

### Running example: One hour of drifting buoys

Drifting buoys float with the currents and send the temperature of the water around them each hour [@elipot2016]. On the last pages we used them to check a satellite. Now we use only the buoys. We take one hour in each month of 2021, and ask: how warm is the sea between them?

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Hours: 15:00 UTC on the 15th of each month | — | 12 | — |
| Buoys in one hour, on the side of the Earth that GOES-16 sees | $N$ | 519 to 612 | — |
| All readings together | — | 6,883 | — |
| Temperatures | $y_n$ | −1.9 to 31.2 | °C |
| Error if we always say the mean of the hour | — | 7.1 | °C |

::::{figure}
:label: fig-kern-smooth-gaps

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "A map of the Pacific and the Atlantic around the Americas, blue in the south and orange in the tropics, with 547 buoys as small circles. The buoys are dense in the North Atlantic and rare in the South Pacific"
}
:::

The sea on 15 September 2021, guessed from 547 buoys. Look at the South Pacific, where the buoys are rare: the average makes flat patches there, and the local line makes slopes.
::::

:::{dropdown} Code: the buoys

The figures of this page carry the buoys of one hour with them, and we take them from there.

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
page = urllib.request.urlopen(HOME + "figures/smooth.mjs", timeout=60).read().decode()
buoys = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["buoys"]


def numbers(packed, by=100, kind=np.int16):
    return np.frombuffer(base64.b64decode(packed), kind) / by


lat, lon, y = (numbers(buoys[k]) for k in ("lat", "lon", "y"))
group = numbers(buoys["fold"], 1, np.int8)  # five groups, to hide one at a time
a, b = np.radians(lat), np.radians(lon)
X = 6371 * np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]  # km
east = np.c_[-np.sin(b), np.cos(b), 0 * b]
north = np.c_[-np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a)]
print(len(y))  # 547
```
:::

(kern-smooth-idea)=
## The idea

**ELI5: ask the neighbours.** You want to know what a house costs. You ask people who sold a house nearby. The one next door counts a lot, the one ten streets away only a little. Then you take the average.

The kernel says how much each neighbour counts. This is a third way to use it. In kernel ridge it was a dot product, in the Gaussian process a covariance. Here it is just a weight.

But there is a trap. Suppose that your house is the last one before the sea, and houses get more expensive towards the sea. All your neighbours are on the land side, so all of them were cheaper, and the average is too low. **An average doesn't see that prices go up. It only sees the prices.** So don't take the average of the neighbours. Draw a line through them, and read it off at your door.

:::{prf:algorithm} Kernel smoothing, flat or with a line
**Input:** places $\vect{x}_n$ with values $y_n$, a new place $\vect{x}_*$, a kernel $k$ with a width $h$.

1. How much each neighbour counts: $k(\vect{x}_*, \vect{x}_n)$.
2. Divide by the sum, so that the shares $p_n$ add up to one.
3. **Average:** $f_* = \sum_n p_n y_n$.
4. **Local line:** fit $a + \vect{b}^\top (\vect{x}_n - \vect{x}_*)$ to the neighbours by least squares, where neighbour $n$ counts $p_n$, with a small ridge on $\vect{b}$. Then $f_* = a$.

**Output:** one guess. For the next place, start again.
:::

(kern-smooth-model)=
## What we assume

:::{prf:assumption} The truth is nearly flat inside the window
:label: kern-smooth-a1
:enumerator: A1

Over the width $h$, the values don't change much (average), or they change like a line (local line).
:::

:::{aside}
**A1 breaks** at the edge of the data and where the sea changes quickly. See [step 3](#kern-smooth-step-3).
:::

:::{prf:assumption} There are neighbours
:label: kern-smooth-a2
:enumerator: A2

Inside the width there are enough readings to average the noise away, and they are the same kind of thing as what we want to know.
:::

:::{aside}
**A2 breaks** in empty regions. The average then copies the nearest buoy, however far away it is.
:::

:::{prf:assumption} Each reading brings its own news
:label: kern-smooth-a3
:enumerator: A3

Ten buoys at one spot count ten times as much as one buoy. This is right only if they say ten different things.
:::

:::{aside}
**A3 breaks** where buoys drift in groups. See [step 5](#kern-smooth-step-5).
:::

(kern-smooth-step-1)=
### Step 1: The average

The formula is from 1964, by Nadaraya [@nadaraya1964] and by Watson [@watson1964], independently:

$$
f_* = \sum_n p_n \, y_n, \qquad p_n = \frac{k(\vect{x}_*, \vect{x}_n)}{\sum_m k(\vect{x}_*, \vect{x}_m)}
$$ (kern-smooth-eq-average)

This is {term}`kernel smoothing`. With the RBF, a buoy at the distance of one width counts 0.61 times as much as a buoy at the place itself. At two widths it is 0.14, and at three 0.01.

Now put it next to kernel ridge regression. For all new places at once, with $\mat{K}_*$ for the kernel between new and old places:

$$
\begin{aligned}
\text{average:} \quad & \vect{f}_* = \mat{D}^{-1} \mat{K}_* \, \vect{y} \\
\text{solve:} \quad & \vect{f}_* = \mat{K}_* \, (\mat{K} + c \, \mat{I})^{-1} \vect{y}
\end{aligned}
$$ (kern-smooth-eq-two)

(Here the solve is without the mean, to keep it short.) In both, the guess is a sum of the old values with some weights. $\mat{D}$ is diagonal and holds the sums of the rows of $\mat{K}_*$. So the average looks at each new place alone, and asks: who is near? The solve also looks at the matrix $\mat{K}$, and asks: which of the old places know each other? **That is all that we lose. But three things follow from it,** and they are the next steps.

One thing gets easier. On [page 3.1](#kern-valid) we saw that the solve needs a valid kernel, and that the RBF isn't one if we measure the distance along the surface of the Earth. For an average this doesn't matter. The shares only have to be positive and have a sum above zero. We tried it with a width of 200 km, and the error is the same, 1.21 °C.

:::{dropdown} Code: the average and the local line

```python
def average(old, new, kernel):
    w = np.array(kernel(jnp.asarray(X[new]), jnp.asarray(X[old])))
    w = w / w.sum(1, keepdims=True)
    return w @ y[old]


def local_line(old, new, kernel, small=0.01):
    w = np.array(kernel(jnp.asarray(X[new]), jnp.asarray(X[old])))
    w = w / w.sum(1, keepdims=True)
    h, guess = float(kernel.lengthscale), []
    for i, n in enumerate(np.flatnonzero(new)):
        # how far each buoy is to the east and to the north, in widths
        A = np.c_[np.ones(old.sum()), X[old] @ east[n] / h, X[old] @ north[n] / h]
        M = A.T * w[i] @ A + small * np.diag([0, 1, 1])  # a small ridge on the slopes
        guess.append(np.linalg.solve(M, A.T @ (w[i] * y[old]))[0])
    return np.array(guess)


def solve(old, new, kernel, c):
    n, mean = old.sum(), y[old].mean()
    fit = kl.KRR(kernel=kernel, regularization=c / n)
    fit = fit.fit(jnp.asarray(X[old]), jnp.asarray(y[old] - mean))
    return mean + np.asarray(fit.predict(jnp.asarray(X[new])))
```
:::

(kern-smooth-step-2)=
### Step 2: The width

The average has one setting, the width $h$, also called the bandwidth. If it is too small, we copy the nearest buoy with all its noise. If it is too large, we mix the tropics with the cold water. We hide a fifth of the buoys at a time, guess them from the others, and try twelve widths.

::::{figure}
:label: fig-kern-smooth-widths

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "Error against width. The average is best at 200 km with 1.21 °C, the local line at 300 km with 1.00 °C. The solve is best at 1,000 km with 1.04 °C, and very bad for short lengths"
}
:::

The error at hidden buoys, for all twelve hours together. The solve has a ridge of 0.01 here.
::::

Look at where the lowest points are. The average wants 200 km, the solve wants 1,000 km, with the same kernel. **The width of an average and the length of a solve are not the same number.** The width says over how many buoys we take the average. The length says how smooth the map is, and the solve finds out alone which buoys to use for it. So don't carry a length over from one to the other.

The two also fail differently. With a small width, the average becomes the nearest buoy, and this isn't a bad guess (1.33 °C). With a short length, the solve goes back to the mean of all buoys between the places where it has data. This is a very bad guess.

(kern-smooth-step-3)=
### Step 3: The edge

Here is the trap with the houses. We take the buoys in a strip of the North Atlantic, and look only at their latitude.

::::{figure}
:label: fig-kern-smooth-along

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "along",
  "alt": "Above, 82 buoys between 25 and 54 degrees north, and a curve that follows them, but stays about 3 °C too warm at the northern end. Below, how much each buoy counts for the guess at 55 degrees north: all of them are to the south"
}
:::

Above, the guess for each latitude. Below, how much each buoy counts for the place at the dashed line. Try the three buttons, and look at the northern end.
::::

At 55° N the average says 14.3 °C. But the last buoys before it have only 11 to 12 °C, and it gets colder to the north. The reason is in the lower picture. All buoys are to the south, and the centre of them, each counted with its share, is 3.6° south of our place. So the average is a good guess, but for another place.

We can write this down. If the truth is $f$ and we go along one direction, a Taylor series gives the error of the average without noise:

$$
\begin{aligned}
f_* - f(x_*) \approx {} & \underbrace{f'(x_*) \, (\bar{x} - x_*)}_{\text{one-sided neighbours}} \\
& + \underbrace{\tfrac12 f''(x_*) \sum_n p_n (x_n - x_*)^2}_{\text{curved truth}}, \\
\bar{x} = {} & \sum_n p_n x_n
\end{aligned}
$$ (kern-smooth-eq-bias)

The first part is a slope times the distance to the centre of the neighbours. If they are all around us, the centre is on our place, and this part is zero. The local line removes nearly all of it, because it fits the slope and takes it out [@fan1993]. At 55° N it says 10.6 °C, and the solve says 11.0 °C.

Look at the lower picture again, with the local line. **Some buoys now count less than nothing.** The far ones in the south get a negative weight. This is how a sum of old values can be lower than all of them. An average can't do that: its guess is always between the smallest and the largest value that it has seen.

(kern-smooth-step-4)=
### Step 4: How much does it matter on the map?

We sort the 6,883 hidden buoys by how one-sided their neighbours are. For each one we take the centre of its neighbours, for a width of 300 km, and measure how far away it is.

::::{figure}
:label: fig-kern-smooth-sided

:::{anywidget} figures/smooth.mjs
:css: figures/start.css

{
  "figure": "sided",
  "alt": "Five groups of three bars. For surrounded buoys, all three ways have an error of 0.7 °C. For the most one-sided fifth, the average has 1.97 °C, the local line 1.47 and the solve 1.62"
}
:::

The error of the three ways in five groups of buoys. Each hour uses the setting that was best in the eleven others.
::::

Where a buoy has neighbours all around it, the three ways are the same: 0.7 °C. With the RBF, the solve brings nothing there. Where the neighbours are on one side, the average is wrong by 2.0 °C and the local line by 1.5 °C. These buoys are also the lonely ones, and their next neighbour is 360 km away. So for all three the last group is harder than the first one, but the average loses the most.

(kern-smooth-step-5)=
### Step 5: Groups of buoys

Buoys drift together. If five of them float in one bay and one floats on the other side of our place, the average hears the bay five times. The solve doesn't have this problem. It knows through $\mat{K}$ that the five are close to each other, and lets them share one vote.

There is a simple repair for the average. We count how many neighbours each buoy has, $\sum_m k(\vect{x}_n, \vect{x}_m)$, and divide its share by this number. We expected that this helps a lot, but it doesn't. The error goes from 1.21 to 1.20 °C. It is a bit better in eleven of the twelve hours, but nobody would see it on the map. **With these data, the edges cost the average much more than the groups.** But be careful. We hide buoys at random, so most of the hidden ones are in the groups too. If you need a good map in the empty regions, test it there.

(kern-smooth-step-6)=
### Step 6: The shape of the bell

So far, all three used the RBF. The sea isn't as smooth as an RBF: it has fronts, where the temperature jumps by some degrees within a few kilometers. So we also try a kernel with a kink, the Matérn kernel with $\nu = 1/2$, $k = \exp(-d / h)$ (see [page 2.1](#kern-base)).

| Error at hidden buoys, °C | RBF | With a kink |
|:--|--:|--:|
| Nearest buoy | 1.33 | 1.33 |
| Average | 1.21 | 1.16 |
| Average, groups share a vote | 1.20 | — |
| Local line | 1.00 | 0.95 |
| Solve | 1.04 | **0.91** |

All three get better, and the solve gets better the most. With the RBF it lost against the local line, in eleven of twelve hours. With the kink it wins in all twelve. **An average is patient with a bad kernel, and a solve is not.** For the average, the kernel is only a weight. For the solve it is a statement about the truth, and if the statement is right, the solve gets more out of it.

Each hour uses the setting that was best in the other eleven. With the kink, this is 100 km for the average, 150 km for the local line, and 32,000 km with a ridge of 0.001 for the solve. That is the longest length that we tried, and it is longer than the Earth is wide. But if we choose the ridge again for each length, the length hardly matters: from 4,000 km on, the error stays between 0.91 and 0.92 °C.

:::{dropdown} Code: one hour, three ways, two kernels

This is only one of the twelve hours, so the numbers are a bit different from the table.

```python
def error(way, *settings):
    off = np.empty(len(y))
    for g in range(5):
        new = group == g
        off[new] = way(~new, new, *settings) - y[new]
    return round(float(np.sqrt(np.mean(off**2))), 2)


print(error(average, kl.RBF(lengthscale=200.0)))  # 1.19
print(error(local_line, kl.RBF(lengthscale=300.0)))  # 0.97
print(error(solve, kl.RBF(lengthscale=1000.0), 0.01))  # 1.0
print(error(average, kl.Matern(lengthscale=100.0, nu=0.5)))  # 1.15
print(error(local_line, kl.Matern(lengthscale=150.0, nu=0.5)))  # 0.96
print(error(solve, kl.Matern(lengthscale=32000.0, nu=0.5), 0.001))  # 0.9
```
:::

(kern-smooth-test)=
## Does it work?

| Question | Answer |
|:--|:--|
| Is the average better than the nearest buoy? | Yes, but not by much: 1.21 against 1.33 °C |
| Does the local line repair the edge? | A good part of it: 1.47 instead of 1.97 °C in the most one-sided group |
| Is a solve needed? | Not with the RBF. With the right kernel it is the best of all, 0.91 °C |
| Do groups of buoys hurt the average? | Hardly, in this test |

All these errors are pulled up by a few large ones. Half of the guesses of the average are closer than 0.40 °C, and half of those of the best solve closer than 0.31 °C. For the average, a twentieth of the guesses makes 64 % of the squared error. These buoys are often lonely: their next neighbour is 300 km away in the median, and for all buoys it is 160 km.

(kern-smooth-cost)=
## What it costs

| Step | Average | Local line | Solve |
|:--|:--|:--|:--|
| Before the first guess | nothing | nothing | $\tfrac13 N^3$, and $8 N^2$ bytes |
| One guess | $N$ | $N (D+1)^2$ | $N$ |
| A new buoy arrives | nothing | nothing | $N^2$, to update the Cholesky factor |
| Settings | the width | the width | the length and the ridge |

$D$ is the number of directions, here 2.

**Numbers check.** With $N = 600$, the solve needs $7 \times 10^7$ operations and 3 MB, once ✓. A map of a million places then needs $6 \times 10^8$ operations with the solve or with the average, and about ten times more with the local line. So for 600 buoys the solve is cheap, and the local line costs more. This changes with many data. For a million satellite pixels, the matrix alone would need 8,000 GB. The average only needs the pixels within three widths of each place, and [a tree finds them quickly](#kern-crowd). It is the same work for the thousandth new pixel as for the first one.

All fits for this page took about a minute and a half. The numbers for a million are computed from the formulas, not run.

(kern-smooth-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-smooth-a1), flat inside the window | edges, slopes, fronts | the map is too flat, and too warm at the cold end | a local line, or a smaller width |
| [A2](#kern-smooth-a2), there are neighbours | empty regions | flat patches with the value of the nearest buoy | a width that grows until it has enough neighbours, or a [Gaussian process](#kern-bars), which can say that it doesn't know |
| [A3](#kern-smooth-a3), each reading brings news | groups of readings | the map leans towards the group | divide by the number of neighbours, or solve |
| Enough neighbours for a line | a few buoys nearly on one line | a wild slope across the line | a small ridge on the slopes. We use 0.01 |

(kern-smooth-which)=
## Which one to take

| You have | Take |
|:--|:--|
| many data everywhere, and a quick look is enough | the average |
| edges, or slopes that matter | the local line |
| a new reading each second | the average or the local line, because there is nothing to fit again |
| some thousand readings with gaps, and a kernel that you believe in | the solve, [kernel ridge](#kern-dials) |
| the need for an error bar | the solve, as a [Gaussian process](#kern-bars) |
| a distance that gives no valid kernel | the average |

(kern-smooth-chapter)=
## The rest of the chapter

Here, "near" meant near on the Earth, and we chose this. But what if we let the data say what "near" means? Then the average becomes the attention of a neural network. That is [the next page](#kern-attention). The guide [Kernels to attention](../guide/kernels_to_attention.md) already shows this step on a cloudy satellite image.

(kern-smooth-reference)=
## Words and symbols

{term}`kernel ridge regression` and {term}`Gaussian process` are explained on [page 1.1](#kern-readings). New here are:

:::{glossary}
Kernel smoothing
: A guess that is an average of the known values, where the kernel says how much each one counts. Also called the Nadaraya–Watson estimator.

Local line
: A straight line, or a plane, that is fitted again for each new place, with the kernel as the weight of each reading. Also called local linear regression.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | buoys in one hour, directions | — | — |
| $\vect{x}_n$, $\vect{x}_*$ | the place of a buoy, and a new place | $\mathbb{R}^{D}$ | km |
| $y_n$, $\vect{y}$ | temperature of a buoy, and of all buoys | —, $\mathbb{R}^{N}$ | °C |
| $k$, $h$ | the kernel, and its width | — | —, km |
| $p_n$ | the share of a buoy | — | — |
| $a$, $\vect{b}$ | value and slope of the local line | —, $\mathbb{R}^{D}$ | °C, °C/km |
| $f_*$, $\vect{f}_*$ | the guess at one place, and at all new places | —, $\mathbb{R}^{N_*}$ | °C |
| $\mat{K}$, $\mat{K}_*$ | the kernel between the buoys, and between new places and buoys | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N_* \times N}$ | — |
| $\mat{D}$ | the sums of the rows of $\mat{K}_*$, on the diagonal | $\mathbb{R}^{N_* \times N_*}$ | — |
| $c$ | the ridge | — | — |
| $f$, $\bar{x}$ | the truth, and the centre of the neighbours | — | °C, km |
| $d$ | the distance between two places | — | km |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-buoy-map/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-buoy-map).

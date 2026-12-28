---
title: "9.1 · Don't know the lengths? Learn them"
subtitle: "Kernel tutorials · learn the kernel"
short_title: "9.1 Learn the lengths"
description: "How warm is the sea at 100 m under the tropical Pacific? 1,000 Argo profiles say it, and a kernel fills in the map. But how far does a profile reach? We let the data say it: we hide whole floats, and follow the gradient of the error through the solve. After about 15 steps, the answer is 3,600 km from east to west and 570 km from north to south, and the error falls from 1.44 to 1.16 °C. Two more dials, for the day and the hour, bring nothing, and with 50 profiles they do harm."
label: "kern-lengths"
date: "2026-12-28"
keywords: ["kernel", "lengthscale", "gradient", "automatic differentiation", "ARD", "leave-one-out", "cross-validation", "L-BFGS", "Argo", "tropical Pacific", "thermocline", "kernellib"]
abbreviations:
  ARD: Automatic relevance determination, one length for each column of the input
  L-BFGS: A method that goes downhill with gradients, and remembers the last few steps
---

+++ {"part": "abstract"}

Until now we chose the kernel. In this chapter we learn it, one piece at a time, and we start with the lengths. On [page 3.3](#kern-reach) we tried a list of lengths and took the best one. This works for one length. With five dials and ten values for each, the list has 100,000 lines. Here we do it with a gradient: the whole fit is a chain of simple operations, so we can ask in which direction each dial makes the held-out error smaller. The example is the temperature at 100 m under the tropical Pacific, where the sea is alike over thousands of kilometres from east to west, and only over hundreds from north to south.

+++

(kern-lengths-problem)=
## The problem

A kernel says how alike two places are, and the length says how far this goes. For one length, we can make a list and try each value. But often one length isn't enough. The ocean near the equator is made of long stripes: currents and winds blow along the equator and not across it. So we want one length from east to west and another one from north to south. Then one for time. Then the ridge. **How do we find five numbers at once, without 100,000 fits?**

### Running example: The Pacific at 100 m

An Argo float drifts with the sea. Every ten days it dives to 2,000 m, comes up, and sends a profile [@wong2020argo]. We take the temperature at 100 m from all floats between 20° S and 20° N, from Indonesia to America, in November and December 2023, during an El Niño.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Profiles, and floats | | 4,130 from 658 floats |
| Profiles that we learn from | $N$ | 1,000 |
| Floats that we hide | | 200 |
| Temperature at 100 m | $y$ | 23.3 ± 5.0 °C |
| Inputs: east, north, day, hour of the day | $\vect{x}$ | 4 numbers |
| Dials: four lengths and the ridge | $\vect{\theta}$ | 5 numbers |

The hour of the day is there on purpose. At 100 m, the sun can't be felt, so this input should be useless. We want to see if the data tell us.

::::{figure}
:label: fig-kern-lengths-maps

:::{anywidget} figures/lengths.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Map of the temperature at 100 metres under the tropical Pacific. With two lengths there are long stripes from east to west: warm at the equator, cold at 10 degrees north. With one length the stripes break up into patches"
}
:::

The map from 1,000 profiles, with the lengths that the data chose. The outline is one length.
::::

(kern-lengths-idea)=
## The idea

**ELI5: a radio with five knobs.** You look for a station on an old radio with five knobs. You could try all positions, one after the other, and that takes the whole night. Or you turn each knob a tiny bit and listen: louder or quieter? Then you turn all five at once in the direction that helps. After a few rounds you hear the music. A gradient does the listening for all knobs in one go.

:::{prf:algorithm} Learn the dials of a kernel
**Input:** samples, a kernel with dials $\vect{\theta}$, and groups that belong together (here: floats).

1. Start with a rough guess for the dials.
2. Fit, and predict each group from all the others.
3. Take the gradient of this error with respect to $\log \vect{\theta}$.
4. Step downhill, and go back to 2 until nothing changes.

**Output:** the dials.
:::

(kern-lengths-model)=
## What we assume

:::{prf:assumption} The same lengths everywhere
:label: kern-lengths-a1
:enumerator: A1

The sea is as stretched near Indonesia as it is near Peru, and the long direction is from east to west.
:::

:::{prf:assumption} What we hide is like what we want to know
:label: kern-lengths-a2
:enumerator: A2

The hidden samples are as far from the others as the places where we need the answer.
:::

:::{prf:assumption} More data than dials
:label: kern-lengths-a3
:enumerator: A3

There are many more independent samples than dials.
:::

(kern-lengths-step-1)=
### Step 1: An error that needs no extra fits

We must not judge the dials on the samples that we fit: with a length of zero, each sample is fitted perfectly, and the map is useless. So we leave samples out. Which ones? One float comes back with a profile every ten days, from nearly the same place. If we hide one of its profiles, the next one gives the answer away. So we hide **whole floats**.

We don't need a new fit for each float. With $\mat{A} = \mat{K} + c \mat{I}$ and $\gvect{\alpha} = \mat{A}^{-1} \vect{y}$, the errors of a float $b$, when we fit without it, are

$$
\vect{e}_b = \big( [\mat{A}^{-1}]_{bb} \big)^{-1} \gvect{\alpha}_b
$$ (kern-lengths-eq-out)

Here $[\mat{A}^{-1}]_{bb}$ is the small block of the inverse with the rows and columns of this float. For one sample, it is the formula of [page 3.3](#kern-reach) [@sundararajan2001]. So one inverse gives the errors of all floats. The number that we make small is their typical size, $E = \sqrt{\frac{1}{N} \sum_b \Vert \vect{e}_b \Vert^2}$.

Here $c$ is the ridge. As the mean of the profiles is taken away before the fit, and not again for each float, the formula is exact for the rest, and very nearly right for the mean.

(kern-lengths-step-2)=
### Step 2: A gradient through a solve

A small change of a dial changes the table $\mat{K}$, and with it the solution of the solve:

$$
\partial \gvect{\alpha} = -\mat{A}^{-1} \, (\partial \mat{A}) \, \gvect{\alpha}
$$ (kern-lengths-eq-slope)

So we need no new factorisation, only the one that we have. In JAX we don't write this down. `jax.grad` knows the rule for each step of the fit, and puts them together. **One gradient costs about as much as three fits, no matter how many dials there are.** In our example a fit with its errors takes 0.065 seconds, and one with the gradient takes 0.19.

We work with the logarithms of the dials. So they can't become negative, and a step from 100 to 200 km counts as much as one from 1,000 to 2,000 km.

:::{dropdown} Code: a gradient through `KRR`, on 800 of the profiles

Here we take the simplest held-out error: half of the floats learn, and the other half judge.

```python
import base64
import json
import re
import urllib.request

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/lengths.mjs", timeout=60).read().decode()
halves = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["page"]
numbers = lambda text, unit: np.frombuffer(base64.b64decode(text), "<i2") / unit


def read(half):
    east = (numbers(half["lon"], 100) - 210) * 0.1112  # 1000 km
    north = numbers(half["lat"], 100) * 0.1112  # 1000 km
    day = numbers(half["day"], 500)
    x = np.stack([east, north, day / 10, (day % 1) * 2.4], axis=1)
    return jnp.asarray(x), jnp.asarray(numbers(half["temperature"], 1000))


(X, y), (Xnew, ynew) = (read(half) for half in halves)  # (400, 4) and (400,)


def error(dials):
    kernel = kl.Matern(nu=1.5, lengthscale=jnp.exp(dials[:4]))
    model = kl.KRR(kernel, regularization=jnp.exp(dials[4]) / len(y))
    guess = model.fit(X, y - y.mean()).predict(Xnew) + y.mean()
    return jnp.sqrt(((guess - ynew) ** 2).mean())


both = jax.jit(jax.value_and_grad(error))
start = jnp.log(jnp.array([1.0, 1.0, 1.0, 1.0, 0.1]))
limits = [(np.log(0.02), np.log(400))] * 4 + [(np.log(1e-4), np.log(20))]
found = minimize(
    lambda d: [np.asarray(v) for v in both(jnp.asarray(d))],
    start,
    jac=True,
    method="L-BFGS-B",
    bounds=limits,
)
print(f"error at the start {error(start):.2f}, at the end {found.fun:.2f} °C")
print("lengths", np.exp(found.x[:4]).round(2), "ridge", np.exp(found.x[4]).round(2))
print("solves with a gradient:", found.nfev)
# error at the start 2.55, at the end 1.33 °C
# lengths [  6.93   0.87 121.19  79.73] ridge 0.01
# solves with a gradient: 27
```
:::

(kern-lengths-step-3)=
### Step 3: Go downhill

::::{figure}
:label: fig-kern-lengths-surface

:::{anywidget} figures/lengths.mjs
:css: figures/start.css

{
  "figure": "surface",
  "alt": "The held-out error over the length from east to west and the length from north to south, both from short to long. There is one flat valley, far below the line where both lengths are the same. From four starts, the gradient ends at the same place, 5,280 by 600 kilometres"
}
:::

The error over the two lengths, for the first of our five draws. The ridge stays fixed. On the dashed line both lengths are the same. That is all that a kernel with one length can reach.
::::

All four starts end in the same place, after about ten steps. We use L-BFGS [@liu1989lbfgs], which learns from the last steps how the surface is bent.

And the valley is **flat**. From 2,400 to 9,500 km from east to west, the error stays within 0.05 °C of the best. In our five draws, this length comes out anywhere between 2,500 and 5,300 km, and the maps are about equally good. So don't read a learned length as a law of nature. The direction is safe: in each draw, the sea is alike four to nine times as far along the equator as across it.

(kern-lengths-step-4)=
### Step 4: Against guessing

::::{figure}
:label: fig-kern-lengths-race

:::{anywidget} figures/lengths.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "The best held-out error so far against the work. The gradient reaches 1.27 degrees after the work of 18 to 35 solves, from each of five starts. Random guesses are at 1.32 degrees after 200"
}
:::

All five dials. We count a solve with its gradient as three solves.
::::

From each of five random starts, the gradient is at 1.27 °C after the work of 18 to 35 solves, and then it creeps down to 1.26. Random guesses are at 1.32 °C after 200. A full grid of ten values for each dial would take 100,000 solves, or nearly two hours. The gradient took five seconds.

For one dial, or two, a list is still fine, and it shows you the whole surface.

(kern-lengths-checks)=
## Does it work?

| Means of five draws | Lengths: east-west, north-south | Error that the fit reports | Error on hidden floats |
|:--|:--|--:|--:|
| The mean of the profiles | | | 4.94 °C |
| One length | 810 km | 1.52 °C | 1.44 °C |
| **Two lengths** | 3,570 and 570 km | 1.27 °C | **1.16 °C** |
| … and a length for the day | 2,920 and 520 km | 1.26 °C | 1.17 °C |
| … and one for the hour | 2,960 and 530 km | 1.26 °C | 1.17 °C |

- **The second length is worth a lot**: 1.44 against 1.16 °C, and it wins in each of the five draws.
- **The day hardly matters.** Its length comes out at 130 days or more, and we have only 61. For the sea at 100 m, two months are short.
- **The hour is found to be useless.** In four of five draws its length runs to the largest value that we allow, which means: every hour is like every other. This is called automatic relevance determination (ARD). But it isn't a proof: in the fifth draw the length stopped at 270 hours, which for a day of 24 hours means the same.

How much does it matter that we hide whole floats? We tried the other way, too, and hid one profile at a time. The dials are as good (1.17 °C on hidden floats), but the fit then promises 1.13 °C, where hiding floats promises 1.26. For these floats the difference is small. For [neighbouring looks of a satellite](#kern-link) it was not.

### How many dials can you afford?

::::{figure}
:label: fig-kern-lengths-counts

:::{anywidget} figures/lengths.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "Error on hidden floats against the number of profiles. With 50 profiles two lengths have 2.19 degrees and four lengths 2.49. From 100 profiles on both are alike. One length is always worse"
}
:::

Means of eight draws. Switch to what the fit itself reports.
::::

With 50 profiles, the kernel with four lengths reports the best error of all, 2.00 °C. On hidden floats it has 2.49 °C, and two lengths have 2.19. The dials have learned the accidents of 50 profiles. From 200 profiles on, the two extra dials do little harm and no good. **A held-out error that you make small is no longer a fair judge.** For the final number, keep samples that the gradient never saw.

(kern-lengths-cost)=
## What it costs

For $N$ samples and $T$ steps:

| Step | Work | Memory |
|:--|:--|:--|
| The table and its inverse | $N^3$ | $8 N^2$ bytes |
| The errors of all groups of size $m$ | $N m^2$ | |
| The gradient, for any number of dials | about 2 more solves | a few tables |
| All steps | about $3 T N^3$ | |

**Numbers check.** $N = 1{,}000$ and $T = 25$ give $7.5 \times 10^{10}$ operations. We measured 25 × 0.19 ≈ 5 seconds, so 15 billion operations a second ✓. With 10,000 profiles, one fit would take about 80 minutes. Then learn the lengths on a part of the data: the figure above says that 1,000 profiles are plenty.

All fits of this page took 8 minutes, most of them for the last figure.

(kern-lengths-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-lengths-a1), the same lengths everywhere | a front, a coast | good in one half of the map, bad in the other | lengths that change from place to place, in [chapter 12](#kern-ch12); a tilt, on [page 2.3](#kern-input) |
| [A2](#kern-lengths-a2), hide what you want to know | neighbours, repeated visits | an error that is too good | hide whole floats, days or regions |
| [A3](#kern-lengths-a3), more data than dials | few samples, many inputs | the fit reports a small error, new samples a large one | fewer dials, several starts, a longer list of hidden samples |
| … | a start far away | the gradient is zero: all samples alike, or none | start from a rule of [page 3.3](#kern-reach) |

(kern-lengths-which)=
## Which one to take

| You have | Take |
|:--|:--|
| one or two dials | a list, and look at the surface |
| three dials or more | the gradient, from a few starts |
| few samples | few dials |
| error bars to choose, too | the evidence, on [page 5.2](#kern-bars) and in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/) |

**Next.** The lengths say how fast "alike" fades. Some things fade and come back: the tide, the season, the day. On the [next page](#kern-tides) we learn the frequencies.

(kern-lengths-reference)=
## Words and symbols

New here are:

:::{glossary}
Dial
: A number in the kernel or the ridge that we choose before the solve. Other books say hyperparameter.

L-BFGS
: A method that goes downhill with gradients. It uses the last few gradients to guess how the surface is bent, so it needs few steps.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{x}_n$, $y_n$ | the inputs and the temperature of a profile | $\mathbb{R}^4$, scalar |
| $\vect{\theta}$ | the dials: four lengths and the ridge | $\mathbb{R}^5$ |
| $\mat{K}$, $c$, $\mat{A}$ | the kernel table, the ridge, and $\mat{K} + c\mat{I}$ | $\mathbb{R}^{N \times N}$, scalar, $\mathbb{R}^{N \times N}$ |
| $\gvect{\alpha}$ | the weights of the samples | $\mathbb{R}^N$ |
| $\vect{e}_b$ | the errors of float $b$ when we fit without it | $\mathbb{R}^{m}$ |
| $E$ | the held-out error | scalar |
:::

The kernel is a Matérn 3/2. The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-long-equator/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-long-equator). The profiles were collected and made freely available by the International Argo Program and the national programs that contribute to it.

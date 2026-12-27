---
title: "5.1 · Linear regression → kernel ridge"
subtitle: "Kernel tutorials · predict"
short_title: "5.1 Kernel ridge"
description: "Kernel ridge regression has two dials, the length and the ridge. We turn both on a thousand pixels of a weather satellite and the buoys below them. We see why an error of zero is a bad sign, how to test on left-out pixels without fitting again, how many free numbers a fit uses, and what it says where there are no data."
label: "kern-dials"
date: "2026-12-27"
keywords: ["kernel", "kernel ridge regression", "lengthscale", "regularization", "leave-one-out", "effective degrees of freedom", "extrapolation", "sea surface temperature", "GOES-16", "drifting buoys", "kernellib"]
abbreviations:
  GOES: Geostationary Operational Environmental Satellite, the weather satellites of the United States
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

Kernel ridge regression is a linear regression with another dot product. It has two dials: how far a data point reaches, and how much we distrust the data. In this tutorial we turn them. With one setting the fit goes through every buoy, with an error of 0.00 °C, and is then 3.3 °C wrong on a new day. With another it is 0.63 °C wrong on what it has seen, and 0.65 °C on a new day. We see how to find the good setting from a single matrix, without fitting again for each test. And we ask for a guess where we have no data at all. There the kernel with a short reach goes back to the mean, and is four times worse than a straight line.

+++

(kern-dials-problem)=
## The problem

On the [last page](#kern-routes) we bent a straight line with a kernel, and the bend helped. But we turned two dials quietly in the background, the length of the kernel and the ridge. **What do the two dials do, and how do we set them without fooling ourselves?**

### Running example: The same satellite, fewer pixels

We stay with the satellite GOES-16. It measures the temperature of the sea in the infrared, but the damp air is in the way, so it sees the sea about 6 °C too cold. Drifting buoys measure the real temperature [@elipot2016]. From four columns we want to guess what the buoy says. This time we take a thousand pixels at random, because then we can fit hundreds of times in a minute.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Clear pixels with a buoy, drawn from 3,568 | $N$ | 1,000 | — |
| Days, in 2021 | — | 12 | — |
| Columns: the temperature at 11.2 µm, how much warmer it is than at 12.3 and at 8.4 µm, and the slant of the view | $D$ | 4 | — |
| Error if we always say the mean of the buoys | — | 4.6 | °C |

To see what happens, we start even smaller: 60 pixels, and only one column.

::::{figure}
:label: fig-kern-dials-fit

:::{anywidget} figures/dials.mjs
:css: figures/start.css

{
  "figure": "fit",
  "alt": "Sixty pixels as dots: how much too cold the satellite is, against the difference of two channels. A smooth curve goes through them, and returns to the mean on both sides where there are no dots"
}
:::

Turn both dials. The curve is computed here, in your browser. Make the length small and look at the two errors below.
::::

:::{dropdown} Code: the table

The figures of the [last page](#kern-routes) carry the table with them, and we take it from there.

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

# a thousand of the 3,568 pixels
some = np.sort(np.random.default_rng(0).permutation(len(y))[:1000])
X, y, day, slant = X[some], y[some], day[some], slant[some]
```
:::

(kern-dials-idea)=
## The idea

**ELI5: asking around.** You want to know how warm the water is here, and you ask the people around you. The first dial says how far your question reaches. If it is only one metre, you hear one person, with all their mistakes. If it is a hundred kilometres, you hear everybody, also people at another sea. The second dial says how much you believe each person. If you believe everybody completely, you have to bend your answer until it fits even the thermometer that is broken.

Both dials make the answer smoother when you turn them up. But they do it in different ways.

:::{prf:algorithm} Kernel ridge regression
**Input:** rows $\mat{X}$, targets $\vect{y}$, a new row $\vect{x}_*$, a kernel $k$ with length $\ell$, a ridge $c$.

1. Scale the columns, and take the mean $m$ out of $\vect{y}$.
2. Fill the matrix $\mat{K}$ with $K_{nm} = k(\vect{x}_n, \vect{x}_m)$.
3. Solve $(\mat{K} + c \, \mat{I}) \, \gvect{\alpha} = \vect{y} - m$.
4. Say $f(\vect{x}_*) = m + \sum_n \alpha_n k(\vect{x}_*, \vect{x}_n)$.

**Output:** a guess for each new row.
:::

(kern-dials-model)=
## What we assume

:::{prf:assumption} Pixels that are alike have a similar answer
:label: kern-dials-a1
:enumerator: A1

If two rows are close, compared with the length $\ell$, then the temperatures of their buoys are close too.
:::

:::{aside}
**A1 breaks** if a column is missing. Two pixels can look the same to the satellite, and one has a thin cloud in it.
:::

:::{prf:assumption} All pixels are equally noisy
:label: kern-dials-a2
:enumerator: A2

One ridge $c$ is for all rows. What the kernel can't explain has the same size everywhere, and has nothing to do with the pixel next to it.
:::

:::{aside}
**A2 breaks** here a little: pixels of the same day share their weather. We see it in [step 3](#kern-dials-step-3).
:::

:::{prf:assumption} New rows are like the old ones
:label: kern-dials-a3
:enumerator: A3

We ask for guesses in the region where we have data.
:::

:::{aside}
**A3 breaks** when we learn from the middle of the picture and guess the edge. See [step 5](#kern-dials-step-5).
:::

(kern-dials-step-1)=
### Step 1: From the line to the kernel

Ridge regression looks for weights that make two things small, the errors and the weights themselves. On [page 4.1](#kern-spaces) we wrote it with one weight for each row, and on [page 4.2](#kern-routes) we saw that we may put a kernel in the place of the dot product. The result is:

$$
\begin{aligned}
f(\vect{x}_*) &= m + \vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1} (\vect{y} - m) \\
k(\vect{x}, \vect{x}') &= \mathrm{e}^{-{\Vert \vect{x} - \vect{x}' \Vert}^2 / 2 \ell^2}
\end{aligned}
$$ (kern-dials-eq-fit)

Here $\vect{k}_*$ holds the kernel between the new row and all old ones. In the figure above, press "The fit and its bells". Each pixel has one bell around it, with the height $\alpha_n$, up or down. **The fit is the sum of all bells.** The length is the width of the bells, and the ridge keeps their heights small.

:::{dropdown} Code: the fit with kernellib

`KRR` is the solve. Its `regularization` is our ridge divided by the number of rows, $\lambda = c / N$.

```python
def guess(old, new, kernel, c):
    """Learn from the rows `old`, guess the rows `new`; c is the ridge."""
    m, s, mean = X[old].mean(0), X[old].std(0), y[old].mean()
    model = kl.KRR(kernel=kernel, regularization=c / old.sum())
    model = model.fit(jnp.asarray((X[old] - m) / s), jnp.asarray(y[old] - mean))
    return mean + np.asarray(model.predict(jnp.asarray((X[new] - m) / s)))


rms = lambda v: float(np.sqrt(np.mean(v**2)))
all_rows = np.ones(len(y), bool)
print(rms(guess(all_rows, all_rows, kl.RBF(lengthscale=0.5), 1e-4) - y))  # 0.06
```
:::

(kern-dials-step-2)=
### Step 2: An error of zero is easy

Now the thousand pixels and all four columns. We try 8 lengths and 10 ridges, so 80 settings. The columns are scaled, so a length of 1 is one standard deviation. First we ask each fit about the pixels that it has seen.

::::{figure}
:label: fig-kern-dials-both

:::{anywidget} figures/dials.mjs
:css: figures/start.css

{
  "figure": "both",
  "alt": "A table of 80 colored cells, 8 lengths by 10 ridges. On the seen pixels the error is zero at the bottom left, with a short length and a tiny ridge. On left-out pixels the same corner has about 3 °C, and the best cells are at long lengths and small ridges, with 0.62 °C"
}
:::

The error for each setting, in °C. Start with the pixels that it has seen, and then press the other two buttons. Look at the lower left corner.
::::

In the lower left corner, with narrow bells and nearly no ridge, the error is 0.00 °C. This sounds wonderful, but it means nothing. With narrow bells, each pixel has a bell of its own, and it can go up to any value it likes. It also learns the errors of the buoys. If we ask the same fit about a pixel that it has not seen, the error is 3.0 °C.

On the other side, with a very large ridge, all heights become zero, and the fit says the mean for every pixel. The error is 4.6 °C, on the old and on the new ones.

**So the error on the seen pixels can't choose the dials.** It always wants the smallest length and the smallest ridge.

(kern-dials-step-3)=
### Step 3: Leave one out, without fitting again

We need pixels that the fit has not seen. The honest way is to leave out one pixel, fit on the other 999, guess the one, and do this a thousand times. This sounds like a thousand solves. But there is a formula that gives all thousand errors from one matrix. If $\mat{A} = \mat{K} + c \, \mat{I}$, then

$$
y_n - f_{-n}(\vect{x}_n) = \frac{\alpha_n}{[\mat{A}^{-1}]_{nn}}
$$ (kern-dials-eq-one-out)

where $f_{-n}$ is the fit that never saw pixel $n$. There is only one thing to look out for: the mean $m$ must not know pixel $n$ either, so we take the mean of the other 999, and the code does this with one more solve. Then nothing is approximate here. We checked it against fits where a row is really gone. (The columns are scaled once with all thousand rows. One pixel more or less doesn't change this scale much.)

We can read it. The error on a seen pixel is $c \, \alpha_n$. The formula divides $\alpha_n$ by a number that is small when the pixel is important for its own guess. So **the error grows most for the pixels that only listened to themselves.**

Now {term}`leave-one-out` chooses a length of 4 and a ridge of 0.0001, with an error of 0.62 °C. But is this the error that we will have on a new day? We test it: leave out one whole day, learn from the other eleven, and guess the day.

| Setting | Length | Ridge | Seen, °C | One pixel left out, °C | One day left out, °C |
|:--|--:|--:|--:|--:|--:|
| Nearly no smoothing | 0.25 | 10⁻⁶ | 0.00 | 3.04 | 3.33 |
| Best with one pixel left out | 4 | 0.0001 | 0.57 | 0.62 | 0.68 |
| Best with one day left out | 16 | 0.001 | 0.63 | 0.64 | 0.65 |
| Too much smoothing | 0.25 | 1,000 | 4.58 | 4.58 | 4.60 |

A new day is a bit harder than a new pixel, because pixels of the same day share their weather, and one can help the other. If you only leave out one pixel, its neighbours are still there. So the test is a bit too kind, and it chooses a shorter length than it should. The difference is small here, but this is the usual direction. **Leave out what will be missing later.** If you want to guess new days, leave out days.

:::{dropdown} Code: leave one out from one matrix

```python
def one_out(kernel, c):
    """The error on each pixel if it had been left out, from one inverse."""
    Z = jnp.asarray((X - X.mean(0)) / X.std(0))
    n = len(y)
    S = jnp.linalg.inv(kernel(Z, Z) + c * jnp.eye(n))
    others = (y.sum() - y) / (n - 1)  # the mean without this pixel
    return rms(np.asarray((S @ y - others * S.sum(1)) / jnp.diag(S)))


def left_days(kernel, c):
    off = [guess(day != t, day == t, kernel, c) - y[day == t] for t in range(12)]
    return rms(np.concatenate(off))


for length, c in (0.5, 1e-4), (4.0, 1e-4), (16.0, 1e-3):
    k = kl.RBF(lengthscale=length)
    print(length, c, round(one_out(k, c), 2), round(left_days(k, c), 2))
# 0.5 0.0001 2.32 2.81, 4.0 0.0001 0.62 0.68, 16.0 0.001 0.64 0.65
```

This takes about half a minute, nearly all of it for the days.
:::

(kern-dials-step-4)=
### Step 4: How many free numbers?

The two dials look different, but in the figure the good settings lie in a band. A longer length with a smaller ridge is as good as a shorter length with a larger one. Why?

Every kernel matrix has a list of patterns, its eigenvectors, from smooth to rough. Each has an eigenvalue $\gamma_i$, which says how much the kernel likes it. The fit takes the targets apart into these patterns and keeps a part of each:

$$
\text{keeps of pattern } i = \frac{\gamma_i}{\gamma_i + c}, \qquad d = \sum_i \frac{\gamma_i}{\gamma_i + c}
$$ (kern-dials-eq-free)

If $\gamma_i$ is much larger than the ridge, the pattern is kept. If it is much smaller, the pattern is gone. The sum $d$ is the {term}`effective dimension`: how many free numbers the kernel part of the fit really uses. (The mean $m$ is one more, and we don't count it.)

::::{figure}
:label: fig-kern-dials-keeps

:::{anywidget} figures/dials.mjs
:css: figures/start.css

{
  "figure": "keeps",
  "alt": "Sixty bars, one for each pattern. The first ones are at 100 percent, then they get smaller and smaller, and the last ones are near zero"
}
:::

The first 60 of the 1,000 patterns. The length decides how fast the bars fall, and the ridge where we cut.
::::

Both dials change this number. The length changes the $\gamma_i$, and the ridge changes $c$. The worst corner uses 1,000 free numbers for 1,000 pixels, and the best setting for a new day uses 14. A straight line on four columns has 5, one of them for its height.

Now we can read the band. Here are five settings with nearly the same number of free numbers:

| Length | Ridge | Free numbers | One day left out, °C |
|--:|--:|--:|--:|
| 2 | 10 | 12 | 1.46 |
| 4 | 1 | 12 | 0.76 |
| 8 | 0.01 | 17 | 0.66 |
| 16 | 0.001 | 14 | 0.65 |
| 32 | 0.0001 | 13 | 0.66 |

From a length of 8 on, the settings are twins. But the first one is much worse, with the same count. **The count tells us how much freedom a fit has, and not how well it is spent.** With length 2 there are many patterns, and the large ridge takes a bit away from each of them, also from the smooth ones that matter. With length 16 the smooth ones are kept whole, and the rough ones are gone. So if you want a smoother fit, first try a longer length, and not a larger ridge.

(kern-dials-step-5)=
### Step 5: Where there are no data

In the first figure, look at the curve far to the left and to the right of the pixels. It goes back to the mean. We can see why in [](#kern-dials-eq-fit): far away from all data, every $k(\vect{x}_*, \vect{x}_n)$ is zero, and only $m$ stays.

Let's do this with the real table. We learn from the 2,015 pixels in the middle of the picture, where the satellite looks down with less than 50° of slant. Then we guess the 1,553 pixels at the edge.

::::{figure}
:label: fig-kern-dials-beyond

:::{anywidget} figures/dials.mjs
:css: figures/start.css

{
  "figure": "beyond",
  "alt": "The mean of the guess minus the buoy against the slant. Up to 50 degrees all four methods are near zero. Beyond, the RBF with length 2 goes up to 2.5 °C, the line and the line plus the RBF go down to 2 °C, and the RBF with length 16 stays within 0.8 °C"
}
:::

The mean of guess minus buoy. The gray part was never seen. The curves show only the mean, the errors of single pixels are larger.
::::

How much of this comes from the edge itself, which is harder anyway? To see it, we also guess the same 1,553 pixels in the usual way, each day from the other days, with pixels from the edge among the known ones.

| Kernel | Edge never seen, °C | Edge seen on other days, °C |
|:--|--:|--:|
| Straight line | 1.27 | 0.96 |
| RBF, length 2 | 5.05 | 0.95 |
| RBF, length 16 | 1.24 | 0.84 |
| Straight line + RBF, length 2 | 1.39 | 0.85 |

When the edge was seen on other days, the straight line and the RBF with length 2 are equally good. When it was never seen, the RBF is four times worse. **A test on new days can't warn us,** because each day has pixels in the middle and at the edge.

There are two ways out. A long RBF still remembers the direction of the data when it leaves them, at least for a while. And we may add kernels, as on [page 2.2](#kern-combine): a line for the large trend, and a short RBF for the bends. Then the guess falls back to the line, and not to the mean. But no way is really good here. Even the best one is 1.5 times as wrong as when it knows the edge, because nobody can learn from the middle how the edge bends. And we helped it: its length and ridge were chosen on days that have an edge.

:::{dropdown} Code: guess the edge

```python
middle = slant < 50
line = kl.Linear(variance=100.0, bias=1.0)

for name, k, c in (
    ("line", line, 1.0),
    ("short", kl.RBF(lengthscale=2.0), 0.01),
    ("both", line + kl.RBF(lengthscale=2.0), 0.1),
):
    print(name, rms(guess(middle, ~middle, k, c) - y[~middle]))
```

It prints 1.3, 5.7 and 1.2 °C. The numbers are a bit different from the table, because here we only use our thousand pixels, and the table uses all of them.
:::

(kern-dials-test)=
## Does it work?

How many pixels do we need? We draw between 50 and 2,000 of them, five times each, and learn from the draw. Then we always guess all 3,568 pixels, each day from the pixels of the other days. The kernel has length 16 and ridge 0.001.

::::{figure}
:label: fig-kern-dials-enough

:::{anywidget} figures/dials.mjs
:css: figures/start.css

{
  "figure": "enough",
  "alt": "Error on left-out days against the number of known pixels, from 50 to 2,000. The straight line goes from 0.80 to 0.77 °C, and the kernel from 0.74 to 0.67 °C"
}
:::

Each dot is one draw. Both methods get the same pixels.
::::

The kernel is better than the line in all 30 draws, by 0.04 °C at least and 0.10 °C at most. With 50 pixels it is ahead by 0.06 °C, with 2,000 by 0.09 °C. A line has little to learn, so it stops early: from 200 pixels on, it only gets 0.01 °C better. The kernel can still use new pixels to find the bend, but it also slows down: from 1,000 to 2,000 it wins 0.003 °C.

So with this kernel more pixels won't help much. What is left, about 0.67 °C, is noise, or something that the four columns don't know.

One honest word on this test: we chose the length and the ridge on 1,000 of the same pixels, from the same days. So the kernel had a small advantage. On the [last page](#kern-routes-test), where each day had no say in its own settings, the difference was 0.76 against 0.67 °C, so it is real.

(kern-dials-cost)=
## What it costs

| Step | Work | Here |
|:--|:--|--:|
| Fill the matrix | $N^2 D$ | 4 × 10⁶ |
| Solve once | $\tfrac13 N^3$ | 3 × 10⁸ |
| All patterns of one length, for every ridge | about $9 N^3$ | 9 × 10⁹ |
| Leave one out, the slow way, for one setting | $\tfrac13 N^4$ | 3 × 10¹¹ |
| Memory | $8 N^2$ bytes | 8 MB |
| One new guess | $N D$ | 4,000 |

**Numbers check.** $\tfrac13 \times 1{,}000^3 = 3.3 \times 10^8$ ✓, and a thousand of them are $3.3 \times 10^{11}$ ✓. With all 3,568 pixels, the matrix has 102 MB, and one solve is 45 times more work. So we tried the 80 settings on 1,000 pixels.

There is a trick in the third row. The patterns $\gamma_i$ don't depend on the ridge. So we compute them once for each length, and then the ten ridges are nearly free. We only solve again when the length changes.

All fits for this page took 74 seconds.

(kern-dials-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-dials-a1), alike rows, alike answers | a column is missing | the error stays the same with more data | look for a better column, not for a better kernel |
| [A2](#kern-dials-a2), equal and separate noise | rows come in groups: days, cruises, orbits | one pixel left out looks better than one day left out | leave out whole groups |
| [A3](#kern-dials-a3), new rows are like old ones | a new region, season or slant | guesses that go back to the mean | add a line, and test on a region left out |
| The ridge is not tiny | $c$ near rounding error, long length | huge weights up and down, or a solve that fails | a larger ridge |
| The best setting is inside the table | the best cell is at the border | the error still goes down at the border | make the table larger |

(kern-dials-which)=
## Which one to take

| You see | Turn |
|:--|:--|
| a small error on seen rows, a large one on new rows | the length up, or the ridge up |
| the same large error on both | the length down, or the ridge down |
| the same small error on both | nothing, you are done |
| an error of zero on seen rows | nothing yet, first look at left-out rows |
| good on new days, bad in new regions | not a dial: add a line to the kernel |
| no idea where to start | length: the [median distance](#kern-reach) or more. Ridge: 0.001 to 0.1 if the kernel has size one |

(kern-dials-chapter)=
## The rest of the chapter

Kernel ridge gives one number for each new pixel, and doesn't say how sure it is. At the edge of the picture it was 5 °C wrong, and it didn't tell us. [The next page](#kern-bars) keeps the same solve and adds an error bar.

(kern-dials-reference)=
## Words and symbols

{term}`Kernel ridge regression` is explained on [page 1.1](#kern-readings), {term}`leave-one-out` and {term}`length` on [page 2.1](#kern-base), {term}`effective dimension` on [page 3.2](#kern-rank), and {term}`dual` on [page 4.1](#kern-spaces). New here is:

:::{glossary}
Overfitting
: A fit that also learns the noise. It is very good on the data it has seen, and bad on new data.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | pixels, columns | — | — |
| $\mat{X}$, $\vect{x}_n$ | the scaled table, and one row of it | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{D}$ | — |
| $\vect{x}_*$ | a new row | $\mathbb{R}^{D}$ | — |
| $\vect{y}$, $m$ | temperature of the buoys, and its mean | $\mathbb{R}^{N}$, — | °C |
| $\mat{K}$, $\vect{k}_*$ | the kernel between all old rows, and between the new and the old rows | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\ell$ | the length, in standard deviations of the columns | — | — |
| $c = \lambda N$ | the ridge | — | — |
| $\gvect{\alpha}$ | one weight for each row | $\mathbb{R}^{N}$ | °C |
| $\mat{A}$ | the matrix that we solve, $\mat{K} + c \, \mat{I}$ | $\mathbb{R}^{N \times N}$ | — |
| $f_{-n}$ | the fit without row $n$ | — | °C |
| $\gamma_i$ | eigenvalue of pattern $i$ | — | — |
| $d$ | effective dimension, the free numbers of the fit | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-two-dials/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-two-dials).

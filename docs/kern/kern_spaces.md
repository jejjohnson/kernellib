---
title: "4.1 · Two spaces, one answer"
subtitle: "Kernel tutorials · the recipe"
short_title: "4.1 Two spaces, one answer"
description: "We guess the winter rain of Florida from a map of the sea in November: 10,988 cells, but only 76 winters. The same ridge regression can be solved with one weight for each cell or with one weight for each winter. The answer is the same, but one takes eleven seconds and the other a few milliseconds, and only the second one can become a kernel method."
label: "kern-spaces"
date: "2026-12-27"
keywords: ["kernel", "primal", "dual", "ridge regression", "representer theorem", "snapshot method", "EOF", "El Niño", "seasonal forecast", "ERSST", "kernellib"]
abbreviations:
  EOF: Empirical orthogonal function, a pattern learned from data
  ERSST: Extended Reconstructed Sea Surface Temperature, a monthly world map made by NOAA from ships and buoys
---

+++ {"part": "abstract"}

In this tutorial we solve one linear regression in two ways. We want to guess how much it rains in Florida in winter, from a map of the sea temperature in November. The map has 10,988 cells, but we only have 76 winters. We can look for one weight for each cell, or for one weight for each winter. Both give the same forecast. The first way needs eleven seconds and 1 GB of memory, and the second way 5 milliseconds and 46 kB. And the second way has one more advantage: it never looks at the maps. It only asks how alike two maps are, and this is the door to all kernel methods in this part.

+++

(kern-spaces-problem)=
## The problem

In [Part I](#kern-part-1) we learned what a kernel is, and how to build one. Now we start from the other side. Most methods that we use every day are linear: a regression, a principal component analysis, a classifier. **How can we put a kernel into a linear method?** For this we first have to write the linear method in another way. On this page there is no kernel yet, only a ridge regression.

### Running example: Rain in Florida, and the sea in November

When there is an El Niño, the middle of the Pacific is warm, and the winter in the south of the United States is often wet [@ropelewski1986]. Farmers and water managers in Florida would like to know this before the winter begins. So we take the map of the sea in November, how much warmer or colder than normal each cell was [@huang2017ersst], and guess the rain from December to February, as a mean over Florida [@vose2014].

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Winters, 1950/51 to 2025/26 | $N$ | 76 | — |
| Cells of the sea, 2° × 2° | $D$ | 10,988 | — |
| Rain of a winter, mean and standard deviation | $\bar{y}$ | 228 ± 75 | mm |

::::{figure}
:label: fig-kern-spaces-rain

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "rain",
  "alt": "A world map of the sea in November 1997, with a warm tongue in the eastern Pacific, and below it the rain of 76 winters in Florida as bars. The winter 1997/98 is the wettest one with 515 mm"
}
:::

Point at a bar to see the sea before this winter. Compare 1997 with 1988 or 1999. The last November is the one of 2026, and we don't know the rain yet.
::::

A linear regression gives each cell a weight, multiplies it with the temperature there, and adds everything up. But we look for 10,988 weights, and we have 76 numbers to find them. There are endless ways to fit them perfectly. This is why we need a ridge: it takes the smallest weights that still explain the rain well.

:::{dropdown} Code: download the maps and the rain

It reads 6 MB and needs the package `netCDF4`. The server is sometimes busy. If it answers with "503", wait a bit and try again.

```python
import re
import urllib.request

import netCDF4
import numpy as np

SEA = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.nc?ssta"
WHEN = "%5B(1950-11-15):12:(2026-11-15)%5D%5B(0.0)%5D%5B(-88):(88)%5D%5B(0):(358)%5D"
RAIN = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"


def fetch(link):
    return urllib.request.urlopen(link, timeout=300).read()


# the maps: one row for each November, one column for each cell of the sea
with netCDF4.Dataset("memory", memory=fetch(SEA + WHEN)) as nc:
    maps = np.ma.filled(nc["ssta"][:].astype(float), np.nan).reshape(77, 89, 180)
sea = np.isfinite(maps).all(0)
share = np.repeat(np.cos(np.deg2rad(np.arange(-88, 89, 2))), 180).reshape(89, 180)[sea]
share = share / share.sum()
X = maps[:, sea] * np.sqrt(share)

# the rain: December, January and February, a mean over Florida, in mm
name = re.search(r"climdiv-pcpnst-v[\d.]+-\d+", fetch(RAIN).decode())[0]
lines = [r for r in fetch(RAIN + name).decode().splitlines() if r[:3] == "008"]
month = {int(r[6:10]): [25.4 * float(v) for v in r[10:].split()] for r in lines}
years = range(1950, 2026)
y = np.array([month[t][11] + month[t + 1][0] + month[t + 1][1] for t in years])
print(X.shape, y.shape, y.mean(), y.std())  # (77, 10988) (76,) 228 75
```
:::

Each column has the root of its area in it. So the dot product of two rows is a mean over the sea: multiply two maps with each other, cell by cell, and take the mean. Its unit is °C².

(kern-spaces-idea)=
## The idea

**ELI5: two ways to describe a soup.** You taste a soup and want to tell somebody how it was made. You can give a list of all ingredients: so much salt, so much carrot, a thousand little things. Or you say "it is half the soup of Monday, a quarter of the soup of Friday, and a bit of the one of last week". If you only ever tasted 76 soups, the second list is never longer than 76, even if there are ten thousand ingredients. And you can write it without knowing any ingredient. You only need to know how much each soup tastes like the others.

The ingredients are the cells of the map, and the soups are the winters.

:::{prf:algorithm} The same ridge regression in two spaces
**Input:** a table $\mat{X}$ with $N$ rows and $D$ columns, the targets $\vect{y}$, both with their mean taken out, and a ridge $c = \lambda N$.

1. If there are fewer columns than rows, solve for one weight per column: $(\mat{X}^\top \mat{X} + c \mat{I}_D) \vect{w} = \mat{X}^\top \vect{y}$. This is the {term}`primal`.
2. If there are fewer rows than columns, solve for one weight per row: $(\mat{X} \mat{X}^\top + c \mat{I}_N) \gvect{\alpha} = \vect{y}$. This is the {term}`dual`.
3. If you need the other weights too, go over the bridge $\vect{w} = \mat{X}^\top \gvect{\alpha}$.

**Output:** the same guess $\vect{w}^\top \vect{x}_* = \sum_n \alpha_n \, \vect{x}_n^\top \vect{x}_*$ for a new row $\vect{x}_*$.
:::

(kern-spaces-model)=
## What we assume

:::{prf:assumption} A straight line
:label: kern-spaces-a1
:enumerator: A1

The rain is a weighted sum of the temperatures, plus something that we can't explain. If the sea is twice as warm, the effect is twice as large.
:::

:::{aside}
**A1 breaks** if a strong El Niño brings more than twice the rain of a weak one. The [next page](#kern-routes) repairs this.
:::

:::{prf:assumption} Small weights
:label: kern-spaces-a2
:enumerator: A2

Of all weights that fit, the small ones are the best. A large weight for one cell needs a good reason.
:::

:::{aside}
**A2 breaks** if the columns have different units. A weight per °C and a weight per hPa can't be compared, so scale the columns first.
:::

:::{prf:assumption} The winters are independent
:label: kern-spaces-a3
:enumerator: A3

What is left over in one winter tells us nothing about the next one.
:::

:::{aside}
**A3 breaks** with daily data, where each day looks like the day before. Then 1,000 rows are not 1,000 facts.
:::

(kern-spaces-step-1)=
### Step 1: One weight per cell

Ridge regression [@hoerl1970] looks for the weights $\vect{w}$ with the smallest sum of two things, the errors and the size of the weights:

$$
\min_{\vect{w}} \; \sum_{n=1}^{N} (y_n - \vect{w}^\top \vect{x}_n)^2 + c \, {\Vert \vect{w} \Vert}^2
$$ (kern-spaces-eq-ridge)

We take the derivative, set it to zero, and get the equations that you know from the textbook:

$$
(\mat{X}^\top \mat{X} + c \mat{I}_D) \, \vect{w} = \mat{X}^\top \vect{y}
$$ (kern-spaces-eq-primal)

The matrix on the left has one row and one column for each cell. It says how the cells vary together. For our map it has 10,988 × 10,988 numbers, which is 1 GB, and we have to compute all of them from only 76 maps.

(kern-spaces-step-2)=
### Step 2: One weight per winter

Now move the ridge to the other side of the equation, and divide by it:

$$
\begin{aligned}
\vect{w} &= \frac{1}{c} \, \mat{X}^\top (\vect{y} - \mat{X} \vect{w}) = \mat{X}^\top \gvect{\alpha} \\
\gvect{\alpha} &= \frac{1}{c} (\vect{y} - \mat{X} \vect{w})
\end{aligned}
$$ (kern-spaces-eq-bridge)

Read the first part slowly. **The weights are a sum of the rows of the table.** Our weight map is a mix of 76 November maps, and nothing else is possible. We didn't assume this, it comes out of the ridge. So we don't have to look for 10,988 numbers. We look for the 76 numbers $\alpha_n$ that say how much of each November goes into the mix.

To find them, put $\vect{w} = \mat{X}^\top \gvect{\alpha}$ into the second part:

$$
(\mat{X} \mat{X}^\top + c \mat{I}_N) \, \gvect{\alpha} = \vect{y}
$$ (kern-spaces-eq-dual)

::::{figure}
:label: fig-kern-spaces-weights

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "The weight of each cell as a world map. A band of large positive weights along the equator in the Pacific, with negative weights to the north, the south and the west of it"
}
:::

The weight map, made from Novembers. Start with one winter and add the others. The colour says how many mm of rain we add if 1 % of the sea, with this colour, is 1 °C warmer. The El Niño box in the middle of the Pacific is 1.7 % of the sea. The maps are shown on a coarser grid, 4° × 4°.
::::

With one winter, the weight map is the map of November 1997 and nothing else. Then each new winter corrects it a bit. At the end, you see the tongue of the El Niño along the equator, with the horseshoe of the other sign around it. Nobody told the regression about El Niño.

But be careful with the rest of the map. A weight in the Atlantic can be there because the Atlantic matters, or only because it was warm by accident in some wet winters. With 76 winters, we can't know.

:::{dropdown} Code: both solves

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

old, new = jnp.asarray(X[:76]), jnp.asarray(X[76:])
A, z = old - old.mean(0), jnp.asarray(y - y.mean())
c = 1.0  # the ridge, lambda times N

# a weight for each cell. Every fourth cell, or it takes ten seconds and 1 GB
few = A[:, ::4]
w = jnp.linalg.solve(few.T @ few + c * jnp.eye(few.shape[1]), few.T @ z)

# a weight for each winter
alpha = jnp.linalg.solve(few @ few.T + c * jnp.eye(76), z)

print(w.shape, alpha.shape)  # (2747,) (76,)
print(float(abs(w - few.T @ alpha).max() / abs(w).max()))  # 1e-15
print(float(abs(alpha - (z - few @ w) / c).max()))  # also zero
```
:::

(kern-spaces-step-3)=
### Step 3: What a weight per winter says

A weight per cell is easy to understand: so many mm more rain, if this part of the sea is 1 °C warmer. But what is a weight per winter? The second part of [](#kern-spaces-eq-bridge) tells us. **It is what the fit could not explain in this winter, divided by the ridge.**

$$
\alpha_n = \frac{y_n - f(\vect{x}_n)}{c}
$$ (kern-spaces-eq-leftover)

::::{figure}
:label: fig-kern-spaces-leftover

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "leftover",
  "alt": "Above, the rain of each winter as dots and the fit as a line, with a stroke between them. Below, the weight of each winter as a bar. The bars are the strokes, only in another unit. The largest one is 1997"
}
:::

Compare the strokes above with the bars below. Then move the ridge.
::::

The winter of 1997/98 has the largest weight, 144 mm/°C². It was very wet after a very strong El Niño, and the fit is still 144 mm too low. So it pulls the most. A winter that lies on the fit has a weight of nearly zero, and we could remove it without any change.

If you make the ridge small, the strokes get short, but the bars get very long. If you make it large, the fit becomes the mean, and each weight is only the distance to the mean, divided by the ridge. **In practice, look at the largest $\alpha_n$ first.** They show you the rows that decide the fit, and often there is a mistake in one of them.

(kern-spaces-step-4)=
### Step 4: Count rows and columns

Which one should you take? They have the same answer, so it is only about the cost.

::::{figure}
:label: fig-kern-spaces-clock

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Seconds against the size of the table, on scales with powers of ten. On the left, with 76 rows, the weight per column becomes slow above 76 columns and needs 11 seconds for 10,988. On the right, with six columns, the weight per row becomes slow with many rows and needs 8 seconds for 10,000"
}
:::

On the left are our winters, with more and more cells of the map. On the right are random numbers with six columns, like the six colours of a satellite.
::::

| Table | A weight per column | A weight per row |
|:--|--:|--:|
| 76 winters, 10,988 cells | 10.9 s | 0.005 s |
| 76 winters, 76 cells | 0.0001 s | 0.0002 s |
| 10,000 rows, 6 columns | 0.0006 s | 8.3 s |

These are the seconds on a computer with four cores. **Take the space with fewer unknowns.** This is a simple rule, but a map is wide and a satellite table is tall, so in our field you meet both of them. And with 76 cells and 76 winters it doesn't matter.

(kern-spaces-step-5)=
### Step 5: They share their patterns

There is a reason why the two agree. Both matrices have the same eigenvalues, apart from zeros:

$$
\mat{X} \mat{X}^\top \vect{u}_j = \gamma_j \vect{u}_j \quad \Longrightarrow \quad \mat{X}^\top \mat{X} \, \vect{v}_j = \gamma_j \vect{v}_j, \qquad \vect{v}_j = \frac{1}{\sqrt{\gamma_j}} \mat{X}^\top \vect{u}_j
$$ (kern-spaces-eq-patterns)

To see it, multiply the first equation with $\mat{X}^\top$ from the left. The vector $\vect{v}_j$ has one number for each cell, so it is a map. It is one of the {term}`EOFs <EOF>` from [page 2.4](#kern-basis-step-5). And $\vect{u}_j$ has one number for each winter, so it is the time series of this map.

::::{figure}
:label: fig-kern-spaces-patterns

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "patterns",
  "alt": "The first pattern as a world map, warm nearly everywhere and most of all along the equator in the Pacific and in the Bering Sea, and its series, which goes up from 1950 to 2025 with peaks in 1997, 2015 and 2023"
}
:::

The map comes from the space of the cells, and the bars from the space of the winters. The colours show how large the pattern is in a typical year.
::::

The first two patterns are both a mix of two things, the El Niño and the warming of the sea. The first one is warm nearly everywhere, and goes up since 1950. The second one has the opposite sign in the Pacific, and it has the closest relation to the rain (correlation −0.63). For the next four patterns it is below 0.1.

You may know this trick already. If you ever computed EOFs from some hundred maps with a million cells, then you didn't make a matrix of a million times a million. You used the small one, in time. People who work with turbulence call it the {term}`snapshot method` [@sirovich1987]. It is the same bridge.

**The same trick in data assimilation.** You can correct the state of an ocean model in the space of the model, with millions of cells, or in the space of the observations. The two formulas for the gain,

$$
\begin{aligned}
&\mat{B}\mat{H}^\top (\mat{H}\mat{B}\mat{H}^\top + \mat{R})^{-1} \\
&\quad = (\mat{B}^{-1} + \mat{H}^\top \mat{R}^{-1} \mat{H})^{-1} \mat{H}^\top \mat{R}^{-1}
\end{aligned}
$$ (kern-spaces-eq-gain)

are our two spaces again. The left one has a matrix with a row for each observation, and the right one with a row for each cell. $\mat{B}$ is the covariance of the model error, $\mat{R}$ the one of the observation error, and $\mat{H}$ picks the observed cells. With $\mat{B} = \mat{I}$, $\mat{R} = c \mat{I}$ and $\mat{H} = \mat{X}$ you are back at the winters.

(kern-spaces-step-6)=
### Step 6: Only dot products are left

Now look at the dual once more, and ask where the maps are. To find $\gvect{\alpha}$ we need $\mat{X} \mat{X}^\top$, the dot products between the old maps. And to make a forecast we need the dot products with the new map:

$$
f(\vect{x}_*) = \sum_{n=1}^{N} \alpha_n \, \vect{x}_n^\top \vect{x}_*
$$ (kern-spaces-eq-votes)

**The maps themselves are never used.** If somebody gives you the 76 × 76 table of dot products and the 76 new ones, you can make the forecast without ever seeing a map. A dot product is a similarity, large if two maps are warm and cold at the same places.

::::{figure}
:label: fig-kern-spaces-similar

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "similar",
  "alt": "Above, the similarity of each older November with November 2026. The highest ones are 2023, 2015 and 1997. Below, each similarity times the weight of its winter. One bar is much larger than all others, the one of 1997"
}
:::

Each older winter has a vote. For a forecast, we add all votes to the mean. Take another November and compare with the rain that came.
::::

This is what a kernel needs. In [Part I](#kern-readings-step-1) a kernel was a table of similarities, and here is a method that only wants such a table. If we write another similarity into it, for example a bell of the distance between two maps, we get another method, and it is not linear any more. That is the topic of [the next page](#kern-routes).

The primal can't do this. Its matrix has a row for each cell, and it needs the cells.

(kern-spaces-solved)=
### Running example: The winter 2026/27

In November 2026, the middle of the Pacific was 3.4 °C warmer than normal. This is the highest value of all 77 Novembers. So what do we expect for this winter?

:::{dropdown} Code: a forecast with `KRR`

```python
model = kl.KRR(kernel=kl.Linear(bias=0.0), regularization=c / 76).fit(A, z)
print(float(y.mean() + model.predict(new - old.mean(0))[0]))  # 351 mm

# the same forecast by hand: similarities times weights
alpha = jnp.linalg.solve(A @ A.T + c * jnp.eye(76), z)
votes = alpha * (A @ (new - old.mean(0))[0])
print(float(y.mean() + votes.sum()))  # 351 mm
print(1950 + int(votes.argmax()), float(votes.max()))  # 1997, 117 mm
```
:::

The forecast is **351 mm**, 123 mm more than the mean. A simple line on one number, the temperature in the middle of the Pacific, says 383 mm.

**How far can we trust it?** In a normal winter, the error of such a forecast is about 57 mm (see [the test](#kern-spaces-test)), so something between 240 and 460 mm would be no surprise. But this is not a normal winter. 1997/98 has by far the largest vote, 117 mm. The others go up and down, and together they add only 6. Is this forecast one memory, and not 76? No. **A vote is not an influence:** if we take 1997/98 out and fit again, the other weights change, and the forecast is still 315 mm. Without 2015/16 and 2023/24 too, it is 304 mm. But the Pacific is warmer than in every November before, so our straight line has to go further than any winter that it has seen. After the strong El Niño of 2015, there were only 325 mm, and not 515.

(kern-spaces-test)=
## Does it work?

First we guess each winter from all the others. For this we don't need 76 solves, one inverse is enough:

$$
y_n - f_{-n}(\vect{x}_n) = \frac{y_n - f(\vect{x}_n)}{1 - S_{nn}}
$$ (kern-spaces-eq-left)

$S_{nn}$ says how much the fit in winter $n$ follows the rain of winter $n$ itself. Then we do the honest version of a forecast: each winter from 1990/91 on, only from the winters before it, and with a ridge that is chosen from these winters.

::::{figure}
:label: fig-kern-spaces-ahead

:::{anywidget} figures/spaces.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "The rain of 36 winters as black dots, and the forecast from all cells as blue dots. Most of them are close, but for 1997 the forecast is 200 mm too low"
}
:::

Compare the three forecasts. The open circle at the right is the winter that we don't know yet.
::::

| Error in mm | Each winter from the others | Each winter from the ones before |
|:--|--:|--:|
| The mean of the other winters | 76 | 80 |
| One number, the middle of the Pacific | 58 | 60 |
| All 10,988 cells | 57 | 58 |

The map helps a lot against the mean. But it is **no better than one number**. A difference of 2 mm with 36 winters is nothing: the map is closer in 22 of them, and the number in 14. This is good to know in both directions. The regression found the El Niño alone, among 10,988 cells, and with a good ridge the other cells did no harm. But they did not help either. The rest of the sea says nothing about the rain in Florida that we could learn from 76 winters.

**Is it only luck?** With so many weights, one should ask. We gave each map the rain of another winter, chose the ridge again, and repeated this 1,000 times. The best of these had an error of 62 mm, and half of them were not even better than the mean. So 57 is not luck.

:::{dropdown} Code: leave one out

```python
def left_out(y, X, c):
    """The error of each winter, guessed from the others, from one inverse."""
    A = X - X.mean(0)
    G = jnp.linalg.inv(A @ A.T + c * jnp.eye(len(y)))
    # what the smoother gives to the winter itself: the mean, and the ridge fit
    own = 1 / len(y) + 1 - c * jnp.diag(G)
    return c * G @ (y - y.mean()) / (1 - own)


rms = lambda e: float(jnp.sqrt((e**2).mean()))
for c in (0.01, 0.1, 1.0, 10.0, 100.0):
    print(c, rms(left_out(jnp.asarray(y), old, c)))  # 63, 60, 57, 65, 74
```
:::

(kern-spaces-cost)=
## What it costs

| What | A weight per column | A weight per row |
|:--|:--|:--|
| Unknowns | $D$ | $N$ |
| Make the matrix | $N D^2$ | $N^2 D$ |
| Solve | $\tfrac{2}{3} D^3$ | $\tfrac{2}{3} N^3$ |
| Memory | $8 D^2$ | $8 N^2$ |
| One new guess | $D$ | $N D$, or $D$ after the bridge |

**Numbers check.** Memory: $8 \times 10{,}988^2$ = 966 MB, and $8 \times 76^2$ = 46 kB ✓. Work: $76 \times 10{,}988^2 + \tfrac23 \times 10{,}988^3 = 9 \times 10^{11}$ operations, and $76^2 \times 10{,}988 + \tfrac23 \times 76^3 = 6 \times 10^7$. This is 14,000 times less. We measured 2,400 times. The small problem doesn't use the computer so well.

All computing for this page took less than one minute. The slow parts are the two large solves, which we only made for the clock.

(kern-spaces-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-spaces-a1), a straight line | the effect bends, or you go further than your data | the extremes are wrong, always on the same side | a kernel: [the next page](#kern-routes) |
| [A2](#kern-spaces-a2), small weights | columns with different units | the column with the largest numbers wins | scale the columns |
| [A3](#kern-spaces-a3), independent rows | days, or neighbouring pixels | a very good leave-one-out error, and a bad forecast | leave out whole blocks |
| There is a ridge | $c = 0$ and more columns than rows | many solutions fit every winter perfectly, and the computer gives you one of them or an error | choose $c$ with left-out rows |
| The mean is out | you forget it, or you use the mean of the test rows too | a wrong level, or a test that is too good | take the mean of the training rows |

(kern-spaces-which)=
## Which one to take

| You have | Take |
|:--|:--|
| few maps, many cells | a weight per row |
| a satellite table: many pixels, few colours | a weight per column |
| a similarity, but no columns: texts, graphs, shapes | a weight per row, there is no other way |
| a kernel with endless features, like the RBF | a weight per row |
| too many rows and too many columns | a few [features](#kern-ch17), then a weight per feature |
| you want to explain the model with a map | either one, and then the bridge $\vect{w} = \mat{X}^\top \gvect{\alpha}$ |

(kern-spaces-chapter)=
## The rest of the chapter

We have now a linear regression that only looks at similarities. This was the first half of the recipe. [The next page](#kern-routes) is the second half: put a kernel in the place of the dot product, or put new columns into the table and stay with a weight per column. We do both with one example, and see when they are the same.

(kern-spaces-reference)=
## Words and symbols

{term}`EOF` is explained on [page 2.4](#kern-basis-reference), and {term}`Leave-one-out` on [page 2.1](#kern-base-reference). New here are:

:::{glossary}
Primal
: A linear model written with one weight for each column of the table.

Dual
: The same model written with one weight for each row. It needs only the dot products between the rows.

Snapshot method
: Compute patterns in space from the small matrix in time. Useful if a map has many more cells than you have maps.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | winters, cells | — | — |
| $\mat{X}$, $\vect{x}_n$ | the table without its mean map, and one row of it | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{D}$ | °C |
| $\vect{y}$ | rain without its mean | $\mathbb{R}^{N}$ | mm |
| $\vect{w}$ | a weight for each cell | $\mathbb{R}^{D}$ | mm/°C |
| $\gvect{\alpha}$ | a weight for each winter | $\mathbb{R}^{N}$ | mm/°C² |
| $c = \lambda N$ | ridge, here 1.0 | $\mathbb{R}_{> 0}$ | °C² |
| $\gamma_j$ | eigenvalue, the same in both spaces | $\mathbb{R}_{\ge 0}$ | °C² |
| $\vect{v}_j$, $\vect{u}_j$ | pattern in space, and its series in time | $\mathbb{R}^{D}$, $\mathbb{R}^{N}$ | — |
| $S_{nn}$ | how much the fit follows its own reading | $[0, 1]$ | — |
| $\mat{B}$, $\mat{R}$, $\mat{H}$ | model error, observation error, observed cells | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-winter-rain/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-winter-rain).

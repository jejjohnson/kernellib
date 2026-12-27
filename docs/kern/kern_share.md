---
title: "5.6 · One output → many: when does sharing help?"
subtitle: "Kernel tutorials · predict"
short_title: "5.6 Many outputs"
description: "Temperature, salinity and nitrate of the same ocean belong together. Does one shared kernel guess the nitrate better than a kernel for the nitrate alone? Only if the others were measured where the nitrate was not. We show why, on a cruise off California, and compare with the simplest rival: use the other two as inputs."
label: "kern-share"
date: "2026-12-27"
keywords: ["kernel", "multiple outputs", "coregionalization", "autokrigeability", "co-kriging", "multi-task", "kernel ridge regression", "nitrate", "temperature", "salinity", "CalCOFI", "kernellib"]
abbreviations:
  CalCOFI: California Cooperative Oceanic Fisheries Investigations, which visits the same stations several times a year
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

If several outputs belong together, it sounds wise to guess them together. In this tutorial we ask when this is true. We guess the nitrate in the water off California, with and without the temperature and the salinity. If all three were measured in the same bottles, sharing brings nothing at a new station. If the noise is small, there is a proof for it. If the other two were measured at more places, it helps as long as the nitrate is rare. And if they were measured right where we want the nitrate, the error halves. But then there is a simpler way: use the temperature and the salinity as inputs. This halves the error once more, because the nitrate follows them in a curve, and a shared kernel can only draw straight lines between outputs.

+++

(kern-share-problem)=
## The problem

On [page 2.6](#kern-output) we built one kernel for two outputs, and the temperature told us the salinity. It worked very well. So should we always put all outputs into one kernel? It costs a lot: with three outputs, the matrix has three times as many rows, and the solve needs 27 times more work than for one output. **When is this worth it, and when is it wasted?**

### Running example: Expensive nitrate

Nitrate is food for the plankton. To measure it, one needs a bottle of water and a chemical analysis. Temperature and salinity come from a sensor that one lowers from the ship. So there is usually much more temperature and salinity than nitrate.

We use the bottles of CalCOFI from autumn 2012, as on [page 1.2](#kern-verbs). Here all three were measured in every bottle, so we can play: we hide some, guess them, and compare.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Bottles in autumn 2012, down to 500 m | — | 1,207 | — |
| Stations | — | 75 | — |
| How much the nitrate varies | — | 13.7 | µmol/kg |
| Outputs: temperature, salinity, nitrate | $P$ | 3 | — |
| Stations where we want the nitrate | — | 15 | — |
| Stations where we know it | — | 3 to 60 | — |

All settings of the shared kernel come from another cruise, autumn 2015. We repeat everything with ten draws of the stations, and give the error over all of them.

::::{figure}
:label: fig-kern-share-where

:::{anywidget} figures/share.mjs
:css: figures/start.css

{
  "figure": "where",
  "alt": "A map of 75 stations off southern California. Six have an orange ring, where the nitrate is known. Fifteen have a dark ring, where we want it. Green dots show where temperature and salinity are used"
}
:::

Four situations. The nitrate is always known at the same six stations. What changes is where we know the other two.
::::

:::{dropdown} Code: the bottles

The figures of this page carry the bottles with them.

```python
import base64
import json
import re
import urllib.request

import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/share.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
raw = {
    k: np.frombuffer(base64.b64decode(v), np.int16).astype(float)
    for k, v in data["bottles"].items()
}
know = {k: np.array(v) for k, v in data["settings"].items()}  # from the cruise of 2015
Y = np.stack([raw[k] for k in ("temperature", "salinity", "nitrate")], 1) / 100
Y = (Y - know["mean"]) / know["spread"]
wide, deep = know["lengths"]
doublings = 20 * np.log2(1 + raw["depth"] / 10)
X = np.stack([raw["east"] / 10 / wide, raw["north"] / 10 / wide, doublings / deep], 1)
hidden = np.isin(raw["station"], data["shown"]["station"])
few = np.isin(raw["station"], data["shown"]["seen"])
print(len(X), hidden.sum(), few.sum())  # 1207 258 115
```
:::

(kern-share-idea)=
## The idea

**ELI5: two thermometers and a neighbour.** You want to know the temperature in a village where you have no thermometer. A friend in the next village has two thermometers, one in °C and one in °F. Does the second one help you? No. It says the same thing about the same place. What helps is a thermometer of any kind in *your* village, or in one that is closer.

It is the same with outputs. The question is not "do they belong together?" The question is **"does the other output know something about a place where I know nothing?"**

:::{prf:algorithm} Kernel ridge with several outputs
**Input:** for each output $o$ its places $\mat{X}_o$ and values $\vect{y}_o$ (they can be different places), a kernel $k$, a matrix $\mat{B}$ between the outputs, a noise $c_o$ for each output.

1. Put all values below each other in one long vector $\vect{y}$. Remember for each row which output it is.
2. The kernel between row $i$ and row $j$ is $B_{o_i o_j} \, k(\vect{x}_i, \vect{x}_j)$. Add $c_{o_i}$ on the diagonal.
3. Solve for one weight per row, $\gvect{\alpha}$.
4. The guess for output $o$ at a new place: $f_o(\vect{x}_*) = \sum_i B_{o \, o_i} \, k(\vect{x}_*, \vect{x}_i) \, \alpha_i$.

**Output:** a guess for each output, at any place.
:::

(kern-share-model)=
## What we assume

:::{prf:assumption} The outputs belong together in the same way everywhere
:label: kern-share-a1
:enumerator: A1

One matrix $\mat{B}$ for all depths and all stations. And the relation is a straight line: if one goes up by one, the other goes up by a fixed number.
:::

:::{aside}
**A1 breaks** here: nitrate against temperature is a curve. See [step 4](#kern-share-step-4).
:::

:::{prf:assumption} All outputs are equally smooth
:label: kern-share-a2
:enumerator: A2

They share one kernel $k$, with the same lengths.
:::

:::{aside}
**A2 breaks** a bit. Alone, the nitrate wants longer lengths, 320 km and not 250 km. With them the error of the nitrate alone is 6.0 and not 6.5 with three stations, and from 12 stations on about the same.
:::

:::{prf:assumption} The matrix is known
:label: kern-share-a3
:enumerator: A3

We learn $\mat{B}$ from an earlier cruise. With three stations of nitrate one can't learn it.
:::

:::{aside}
**A3 breaks** if there is no earlier cruise, and few places have all outputs.
:::

(kern-share-step-1)=
### Step 1: The same places, and nothing happens

We begin with the case that sounds best: all outputs were measured in all bottles. The long matrix is then a {term}`Kronecker product`, $\mat{B} \otimes \mat{K}$. Say that the noise is shared between the outputs in the same way as the signal, so it is $c \, \mat{B} \otimes \mat{I}$. This is also true if there is no noise at all. The guesses for all outputs at a new place are

$$
\begin{aligned}
\vect{f}_* &= (\mat{B} \otimes \vect{k}_*^\top) \, \big(\mat{B} \otimes (\mat{K} + c \, \mat{I})\big)^{-1} \vect{y} \\
&= (\mat{B} \mat{B}^{-1}) \otimes \big(\vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1}\big) \, \vect{y} \\
&= \mat{I} \otimes \big(\vect{k}_*^\top (\mat{K} + c \, \mat{I})^{-1}\big) \, \vect{y}
\end{aligned}
$$ (kern-share-eq-cancel)

**$\mat{B}$ is gone.** What is left is kernel ridge for each output alone. It doesn't matter how strongly they belong together. In geostatistics this is called {term}`autokrigeability`, and it is also known for Gaussian processes [@bonilla2008; @alvarez2012].

Our noise isn't of this kind. Each output has its own, and it is small. So there is a small difference, but it doesn't help:

| Nitrate known at … stations | 3 | 6 | 12 | 24 | 60 |
|:--|--:|--:|--:|--:|--:|
| Nitrate alone, with the settings of the shared kernel | 6.51 | 4.84 | 3.72 | 3.95 | 3.67 |
| Shared, all three in the same bottles | 6.51 | 4.84 | 3.72 | 3.98 | 3.68 |

And if one output is much noisier than the others? Then the proof isn't valid any more, and the clean outputs could help to clean the noisy one. We tried it with 24 stations, and made the nitrate worse on purpose, with an extra noise of 8 µmol/kg:

| Error of the nitrate, µmol/kg | Alone | Shared, same bottles |
|:--|--:|--:|
| At the bottles that we measured | 2.77 | 2.02 |
| At the hidden stations | 4.14 | 4.16 |

**Sharing cleans the bottles that we have. But it doesn't tell us more about a new station.** There, the error comes mostly from the gap to the next station, and not from the noise.

(kern-share-step-2)=
### Step 2: More places

Now the ship had nitrate from only six stations, but a sensor at 60. In the figure above, this is "Shared, more places". The 15 stations where we want the nitrate have still nothing.

::::{figure}
:label: fig-kern-share-curves

:::{anywidget} figures/share.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Error against the number of stations with nitrate. Nitrate alone falls from 6 to 3.7. Shared with more places stays between 3.9 and 3.5. Shared also at the hidden places stays near 2. Temperature and salinity as inputs stay between 1.5 and 1.1"
}
:::

The error for each number of stations with nitrate. The dashed line, from step 1, lies on the line of the nitrate alone.
::::

| Nitrate known at … stations | 3 | 6 | 12 | 24 | 60 |
|:--|--:|--:|--:|--:|--:|
| Nitrate alone | 6.51 | 4.84 | 3.72 | 3.95 | 3.67 |
| Shared, more places | 3.86 | 3.75 | 3.52 | 3.67 | 3.68 |
| Better in … of 10 draws | 10 | 8 | 6 | 8 | 2 |

With three stations of nitrate, the error falls by 40 %. With 12 or 24, only by 5 to 7 %. With 60 stations there are no more places, so we are back in step 1. **The other outputs help where the nitrate has holes, and only until the nitrate itself has filled them.**

(kern-share-step-3)=
### Step 3: Right where we need it

In the last situation, the sensor was also at the 15 stations where we want the nitrate. This is the case of page 2.6. Now it helps always, also with 60 stations of nitrate: 2.0 instead of 3.7 µmol/kg.

How much can it help? The matrix $\mat{B}$ that we have learned says how much of the nitrate the other two explain, at the same place:

$$
r^2 = \frac{\vect{b}^\top \mat{B}_{TS}^{-1} \, \vect{b}}{B_{NN}} = 0.67
$$ (kern-share-eq-explained)

Here $\mat{B}_{TS}$ is the part of $\mat{B}$ for temperature and salinity, and $\vect{b}$ is their column with the nitrate. So 33 % of the variance is left, and the model promises an error of $\sqrt{0.33} = 0.57$ times the error alone. With 60 stations we find $2.04 / 3.67 = 0.56$ ✓. With fewer stations it is even better, for example 0.37 with three.

There is a surprise in $\mat{B}$. The temperature alone explains only 16 % of the nitrate, and the salinity alone also 16 %. Together it is 67 %. **You only see it when you look at both.** But why is it only 16 %, when the correlation of all bottles is −0.93? Let us look at the layers, in 2015:

| Layer | Temperature and salinity | Temperature and nitrate | Salinity and nitrate |
|:--|--:|--:|--:|
| 0 to 30 m | 0.75 | −0.39 | −0.19 |
| 60 to 120 m | −0.27 | −0.88 | 0.63 |
| 180 to 320 m | −0.03 | −0.80 | 0.56 |
| 320 to 500 m | 0.45 | −0.87 | −0.25 |

Each layer has its own correlations, and even the signs change. $\mat{B}$ is one matrix for all of them (A1), so it can only be a compromise. The compromise is not better than a rough guess: with the plain correlations of all bottles in the place of $\mat{B}$, the error with 60 stations is 1.86, a bit lower. But that matrix promises far too much. By the same formula, the error should be 0.15 times the error alone, and it is 0.51.

:::{dropdown} Code: four situations, one function

One draw of the stations, so the numbers are a bit different from the figure.

```python
matern = kl.Matern(lengthscale=1.0, nu=1.5)
B, noise = know["between"], know["noise"]


def nitrate(seen):
    """Guess it at the hidden bottles. `seen[j]` says where output j was measured."""
    A = jnp.asarray(np.concatenate([X[q] for q in seen]))
    y = np.concatenate([Y[q, j] for j, q in enumerate(seen)])
    o = np.repeat([0, 1, 2], [q.sum() for q in seen])  # which output is it?
    K = matern(A, A) * B[np.ix_(o, o)] + jnp.diag(noise[o])
    K = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
    return matern(jnp.asarray(X[hidden]), A) * B[2][o] @ gaussx_linalg.solve(K, y)


def error(guess):
    off = (np.asarray(guess) - Y[hidden, 2]) * know["spread"][2]
    return round(float(np.sqrt(np.mean(off**2))), 2)


no, all_ = np.zeros(len(X), bool), np.ones(len(X), bool)
print(error(nitrate([no, no, few])))  # 3.9, nitrate alone
print(error(nitrate([few, few, few])))  # 3.9, the same bottles
print(error(nitrate([~hidden, ~hidden, few])))  # 2.71, more places
print(error(nitrate([all_, all_, few])))  # 1.77, also at the hidden places
```
:::

(kern-share-step-4)=
### Step 4: The simple rival

If temperature and salinity are known where we want the nitrate, there is another way. We can forget the place, and use the two as **inputs**. This is what we did on page 1.2: kernel ridge with two columns.

| Nitrate known at … stations | 3 | 6 | 12 | 24 | 60 |
|:--|--:|--:|--:|--:|--:|
| Nitrate alone | 6.51 | 4.84 | 3.72 | 3.95 | 3.67 |
| Shared, also at the hidden stations | 2.40 | 2.28 | 1.98 | 2.07 | 2.04 |
| Straight line from temperature and salinity | 2.75 | 2.45 | 2.40 | 2.36 | 2.35 |
| **RBF on temperature and salinity** | **1.51** | **1.39** | **1.14** | **1.11** | **1.08** |

The rival is better than the shared kernel in all ten draws, and with every number of stations. We set its length (1, in units of the spread) and its ridge (0.01) by hand, and didn't tune them. With six stations it needs a matrix of 115 rows, and not of 2,529. Why is it so much better?

::::{figure}
:label: fig-kern-share-relation

:::{anywidget} figures/share.mjs
:css: figures/start.css

{
  "figure": "relation",
  "alt": "Nitrate against temperature. Below 10 °C it falls steeply, and above 15 °C it is zero. The points lie on a bent band"
}
:::

Nitrate against temperature, or against salinity. Above 15 °C there is nearly none left: near the surface, where the light is, the plankton uses it.
::::

The relation is a curve. At 8 °C, one degree less means much more nitrate. At 18 °C it means nothing, because there is none. $\mat{B}$ has only one number for this (A1). It draws a straight line, and the place helps it a little. That is why the shared kernel is close to the straight line in the table. The RBF draws the curve.

::::{figure}
:label: fig-kern-share-profiles

:::{anywidget} figures/share.mjs
:css: figures/start.css

{
  "figure": "profiles",
  "alt": "Nitrate against depth at one hidden station: the bottles, and three curves. The nitrate alone is far off, the shared kernel closer, and the inputs lie on the bottles"
}
:::

The 15 hidden stations of one draw, from west to east, with six stations of nitrate.
::::

So is the shared kernel useless? No. The rival has one big weakness: **it needs all inputs at every new place.** If the sensor didn't work at a station, or if we want a map between the stations, it can say nothing. The shared kernel takes what there is.

:::{dropdown} Code: the other two as inputs

```python
mean = Y[few, 2].mean()
ridge = kl.KRR(kernel=kl.RBF(lengthscale=1.0), regularization=0.01 / few.sum())
ridge = ridge.fit(jnp.asarray(Y[few, :2]), jnp.asarray(Y[few, 2] - mean))
print(error(mean + ridge.predict(jnp.asarray(Y[hidden, :2]))))  # 1.14
```
:::

(kern-share-test)=
## Does it work?

| Where are the other outputs known? | Does sharing help? | Here, with 6 stations |
|:--|:--|:--|
| only in the same bottles | not at a new place, and for small noise there is a proof | 4.8 → 4.8 |
| at more places | yes, while the output that we want is rare | 4.8 → 3.8 |
| at the place that we ask for | yes, here in every draw | 4.8 → 2.3 |
| … and we use them as inputs instead | even better, if the relation is a curve | 4.8 → 1.4 |

(kern-share-cost)=
## What it costs

| Method | Work | Memory |
|:--|:--|:--|
| Each output alone | $\tfrac13 P N^3$ | $8 N^2$ bytes |
| Shared, any places | $\tfrac13 (P N)^3$ | $8 (P N)^2$ bytes |
| Shared, all at the same places | a decomposition of $\mat{K}$ and one of $\mat{B}$, about $10 (N^3 + P^3)$ | $8 N^2$ bytes |
| The others as inputs | $\tfrac13 N^3$ | $8 N^2$ bytes |

**Numbers check.** In step 3 with six stations there are 115 bottles with nitrate, and 1,207 with each of the other two. The shared matrix has 2,529 rows, so the solve needs $\tfrac13 \times 2{,}529^3 = 5 \times 10^9$ operations. The nitrate alone, or the rival, needs $5 \times 10^5$ ✓. That is ten thousand times less.

And look at the third row. The case that is cheap to compute, with all outputs at the same places, is the case where sharing doesn't help at a new place.

All fits for this page took two minutes. Most of it was the search for $\mat{B}$ and the lengths, 11 numbers with a matrix of 1,122 rows.

(kern-share-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-share-a1), one straight relation | the relation is a curve, or it changes with the depth | the shared kernel is no better than a straight line | use the others as inputs, or transform the outputs first |
| [A2](#kern-share-a2), equally smooth | one output has small structures and the other not | the lengths are a compromise, and each output alone is a bit better | a sum of two products, one shared and one not ([page 2.6](#kern-output)) |
| [A3](#kern-share-a3), a known matrix | few places have all outputs | a $\mat{B}$ that is too strong, and errors that jump from one output to the other | take $\mat{B}$ from older data, or don't share |
| The others are correct | a sensor drifts | an error in the salinity becomes an error in the nitrate | give each output its own noise, and check it alone |

(kern-share-which)=
## Which one to take

Ask these questions, in this order:

| Question | If yes |
|:--|:--|
| Are all outputs known at the same places, and the noise is small? | one kernel ridge for each output. With one kernel for all, they can share the solve |
| Are the others known at every place where you want a guess? | use them as inputs |
| Are they known at more places, and your output is rare? | a shared kernel |
| Do you need error bars, or the noise of each output? | a Gaussian process with several outputs |

If you have many outputs, the [Gaussian process series](https://jejjohnson.github.io/pyrox/gp-many/) goes on from here.

(kern-share-chapter)=
## The end of the chapter

This was the last page of "Predict". We began with one solve, and the chapter was about what one can change in it:

| Page | What we changed | What it brought |
|:--|:--|:--|
| [5.1](#kern-dials) | the length and the ridge | the two dials, and how to choose them |
| [5.2](#kern-bars) | nothing, but we asked for more | an error bar and a score |
| [5.3](#kern-sky) | labels in the place of numbers | a classifier |
| [5.4](#kern-smooth) | no solve | an average, or a local line |
| [5.5](#kern-attention) | learned places | attention |
| 5.6 | several outputs | help, but only at other places |

In all of them we had a target $\vect{y}$. In [the next chapter](#kern-ch6) there is none, and we only ask how the data are built.

(kern-share-reference)=
## Words and symbols

{term}`Coregionalization` and {term}`Kronecker product` are explained on [page 2.6](#kern-output). New here is:

:::{glossary}
Autokrigeability
: If all outputs are measured at the same places, and their noise is shared like their signal, then the best guess for one output doesn't use the others.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $P$ | bottles, outputs | — | — |
| $\mat{X}_o$, $\vect{x}_*$ | places of output $o$ (east, north, depth), and a new place | $\mathbb{R}^{N_o \times 3}$, $\mathbb{R}^{3}$ | km, and doublings of the depth |
| $\vect{y}_o$, $\vect{y}$ | values of output $o$, and all of them below each other | $\mathbb{R}^{N_o}$, $\mathbb{R}^{P N}$ | in units of the spread |
| $o_i$ | which output is row $i$ | — | — |
| $k$, $\mat{K}$, $\vect{k}_*$ | the kernel of the places, its matrix, and its column for a new place | —, $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\mat{B}$ | how the outputs belong together | $\mathbb{R}^{P \times P}$ | — |
| $\mat{B}_{TS}$, $\vect{b}$, $B_{NN}$ | its parts: temperature and salinity, these two with nitrate, nitrate | $\mathbb{R}^{2 \times 2}$, $\mathbb{R}^{2}$, — | — |
| $c$, $c_o$ | the ridge, and the noise of output $o$ | — | — |
| $\gvect{\alpha}$ | one weight for each row | $\mathbb{R}^{P N}$ | — |
| $\vect{f}_*$, $f_o$ | the guesses at a new place | $\mathbb{R}^{P}$, — | in units of the spread |
| $r^2$ | the share of the nitrate that the others explain at the same place | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-two-sensors/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-two-sensors).

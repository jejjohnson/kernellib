---
title: "6.3 · Manifold learning: kernel PCA with a kernel built from neighbours"
subtitle: "Kernel tutorials · find the structure"
short_title: "6.3 Neighbours"
description: "Somebody has lost the dates of 50 sea level maps. PCA can't put them back in order, and an RBF can't either. A graph that joins each map with its three closest ones can, nearly without a mistake. We show how, why this is kernel PCA too, and what to do with a new map."
label: "kern-order"
date: "2026-12-27"
keywords: ["kernel", "manifold learning", "Laplacian eigenmaps", "spectral embedding", "nearest neighbours", "graph Laplacian", "commute time", "locality preserving projections", "altimetry", "Loop Current", "Gulf of Mexico", "kernellib"]
abbreviations:
  PCA: Principal component analysis
  RBF: Radial basis function, the bell-shaped kernel
  NOAA: National Oceanic and Atmospheric Administration
  LPP: Locality-preserving projections
---

+++ {"part": "abstract"}

In 2020 a large eddy crossed the Gulf of Mexico. We take 50 maps of the sea level, throw away the dates, and shuffle them. Can we put them back in order, only from the maps? PCA fails, because a moving eddy is a bent road and not a straight one. Kernel PCA with an RBF fails too. But if we join each map only with its three closest ones, we get a chain, and the smoothest function on this chain gives the order nearly without a mistake (rank correlation 1.00, and 0.63 for PCA). This method is called Laplacian eigenmaps. It is again kernel PCA, with a kernel that comes from the data. We also show how to choose the number of neighbours, when the chain breaks, and two ways to place a new map.

+++

(kern-order-problem)=
## The problem

On [page 6.1](#kern-bend) the warm layer of the Pacific moved down, and PCA made a bent band of it. The bend was small, and the first component still followed the depth. Now we take something that moves much further: an eddy that crosses a whole sea.

If the eddy has moved by more than its own size, two maps have nothing in common any more. Then their distance says "very different", and it says the same for a map of the next month and for one of the next half year. **Only short distances can be trusted.** So can we find the shape of the data from the short distances alone?

### Running example: The lost dates

Off Florida, the Loop Current sometimes loses a large warm eddy, 200 to 300 km wide. It then drifts to the west for months, until it dies at the coast of Mexico. In the sea level it is a hill of about half a metre.

We use NOAA's daily maps of the sea level from all altimeters, for the western Gulf of Mexico, from March to November 2020. We take one map every five days. Then we forget the dates and shuffle the maps.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Maps to put in order | $N$ | 50 | — |
| Cells of a quarter degree | $D$ | 1,240 | — |
| Time between two maps | — | 5 | days |
| Neighbours of each map | $n$ | 3 | — |
| New maps, from the days between | — | 196 | — |
| Two more eddies, in 2019 and 2022, for the test | — | 32 and 37 maps | — |

::::{figure}
:label: fig-kern-order-film

:::{anywidget} figures/order.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "A sea level map of the western Gulf of Mexico with a warm eddy, a slider that goes through the 50 maps, and the true date of each map against its position. Shuffled, the dots are everywhere. In the order of the neighbours they lie on a line"
}
:::

Go through the film with the slider. In which order do the maps make sense? The dates are only here to check the result, no method sees them. (A film may also run backwards. Nobody can know this from the maps alone.)
::::

:::{dropdown} Code: the shuffled maps

The figures of this page carry the 50 maps with them.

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
page = urllib.request.urlopen(HOME + "figures/order.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
maps = [np.frombuffer(base64.b64decode(m), np.int8) for m in data["maps"]]  # cm
shuffle = np.array(data["shuffled"])
X, day = jnp.asarray(np.stack(maps)[shuffle], float), np.array(data["day"])[shuffle]
print(X.shape)  # (50, 1240)


def likeness(coordinate):
    """The rank correlation with the true dates. The direction doesn't matter."""
    ranks = [np.argsort(np.argsort(v)) for v in (np.asarray(coordinate), day)]
    return round(abs(float(np.corrcoef(*ranks)[0, 1])), 3)
```
:::

(kern-order-idea)=
## The idea

**ELI5: a walk in the fog.** You have photos of a long walk, taken in the fog. You can see only a few metres on each. You can't say how far the lake is from the church. But you can say which two photos show the same tree. So you put these two next to each other, and then the next two, and at the end you have the whole walk, although no photo shows it.

:::{prf:algorithm} Laplacian eigenmaps
**Input:** samples $\mat{X}$, the number of neighbours $n$, the number of coordinates $M$.

1. Compute all distances. Join each sample with its $n$ closest ones: $W_{ij} = 1$ if $i$ is among the closest of $j$, or $j$ among the closest of $i$, and 0 else.
2. Count the neighbours of each sample: $\mat{D}$ is diagonal, with $D_{ii} = \sum_j W_{ij}$.
3. The Laplacian of the graph is $\mat{L} = \mat{D} - \mat{W}$.
4. Solve $\mat{L} \vect{v} = \lambda \mat{D} \vect{v}$ and sort from the smallest $\lambda$. The first solution is constant. Drop it, and keep the next $M$.

**Output:** $M$ coordinates for each sample.
:::

(kern-order-model)=
## What we assume

:::{prf:assumption} Close samples are really close
:label: kern-order-a1
:enumerator: A1

If two maps are similar, they belong next to each other. We say nothing about maps that are not similar.
:::

:::{aside}
**A1 breaks** if the Gulf looks the same twice, for example with one eddy in spring and another in autumn. Then the chain has a shortcut.
:::

:::{prf:assumption} The samples are dense enough
:label: kern-order-a2
:enumerator: A2

From one map to the next, the eddy moves less than its own size.
:::

:::{aside}
**A2 begins to break** with one map a month. See [step 4](#kern-order-step-4).
:::

:::{prf:assumption} The graph is in one piece
:label: kern-order-a3
:enumerator: A3

One can walk from each map to each other map along the edges.
:::

:::{aside}
**A3 breaks** if $n$ is too small. Two pieces have no order between them.
:::

(kern-order-step-1)=
### Step 1: What PCA and an RBF do

First the methods of page 6.1. We sort the maps by their first component, and compare with the true dates. The {term}`rank correlation` is 1 if the order is right, in either direction, and near 0 if it is random.

::::{figure}
:label: fig-kern-order-plane

:::{anywidget} figures/order.mjs
:css: figures/start.css

{
  "figure": "plane",
  "alt": "The 50 maps as dots on two coordinates, coloured by their date. With PCA they lie on a hook: from left to right, and then down and back. The graph is drawn as thin lines between neighbours and follows the hook"
}
:::

The first two coordinates of each method. The thin lines join each map with its three closest ones. No method sees the colour, which is the date.
::::

| Rank correlation with the dates | 2019 | 2020 | 2022 |
|:--|--:|--:|--:|
| PCA, first component | 0.83 | 0.63 | 0.87 |
| PCA, the angle in the plane of the first two | 0.03 | 0.76 | 0.09 |
| Kernel PCA with an RBF, the best of six lengths | 0.83 | 0.63 | 0.87 |
| **Neighbours** | **1.00** | **1.00** | **1.00** |

With PCA the maps lie on a **hook**. From March to August it goes to the right, and then it turns down and back. So the first component gives nearly the same number to a map of June and to one of October. You can see the road in the picture, but no single axis follows it.

Is this really the eddy? Not only. The whole Gulf also rises in summer, when the water gets warmer, and falls again. In 2020 the first component of PCA follows this mean level closely (correlation 0.95). So we took the mean of each map away and tried again. The result is the same: 0.84, 0.61 and 0.86 for PCA, and 1.00 for the neighbours.

The RBF doesn't repair it. We gave it an unfair advantage, and took the length that fits the true dates best. For two eddies this is the longest one, which is nearly PCA. With a short length it gets worse, down to 0.10: then the first component looks only at one small part of the road.

:::{dropdown} Code: PCA and an RBF

```python
print(likeness(kl.KernelPCA(kl.Linear(), 1).fit(X).embedding[:, 0]))  # 0.631
half = 0.5 * kl.estimate_lengthscale(X)
print(likeness(kl.KernelPCA(kl.RBF(lengthscale=half), 1).fit(X).embedding[:, 0]))
# 0.58
```
:::

(kern-order-step-2)=
### Step 2: The smoothest function on the graph

Now we keep only the three closest maps of each map. In the plot above these are the thin lines. They never jump across the hook. The longest one joins two maps that are 20 days apart.

We want one number $v_i$ for each map, such that neighbours get similar numbers. So we make this sum small:

$$
\tfrac12 \sum_{i,j} W_{ij} (v_i - v_j)^2 = \vect{v}^\top (\mat{D} - \mat{W}) \, \vect{v} = \vect{v}^\top \mat{L} \vect{v}
$$ (kern-order-eq-smooth)

You can check it: the squares give $\sum_i D_{ii} v_i^2$, and the mixed terms give $-\sum_{ij} W_{ij} v_i v_j$. This sum has a trivial answer: the same number for all. So we ask in addition that the numbers have a fixed size, $\vect{v}^\top \mat{D} \vect{v} = 1$, and that they have nothing to do with the constant, $\vect{1}^\top \mat{D} \vect{v} = 0$. The best answer is the solution of $\mat{L} \vect{v} = \lambda \mat{D} \vect{v}$ with the smallest $\lambda$ above zero [@belkin2003eigenmaps].

**Why does this give the order?** Think of a chain, where each map has two neighbours. The solutions are then waves along the chain. The smoothest one is half a wave: high at one end, zero in the middle, low at the other end. It never turns back. So if we sort by it, we get the order of the chain.

And this is what happens: the rank correlation is 1.00, for all three eddies (0.9995 or more). In the figure at the top, take "Neighbours" and move the slider. The eddy drifts to the west.

:::{dropdown} Code: the graph and its smoothest function

```python
graph = kl.knn_graph(X, 3, weighting="connectivity")
print(kl.n_components_graph(graph))  # 1, so it is in one piece
found = kl.LaplacianEigenmaps(n_components=2, n_neighbors=3, weighting="connectivity")
found = found.fit(X)
print(likeness(found.embedding[:, 0]))  # 1.0
for k in (2, 10, 20):
    graph_k = kl.knn_graph(X, k, weighting="connectivity")
    y = kl.LaplacianEigenmaps(1, n_neighbors=k, weighting="connectivity").fit(X)
    print(k, kl.n_components_graph(graph_k), likeness(y.embedding[:, 0]))
# 2 2 0.228
# 10 1 0.993
# 20 1 0.656
```
:::

(kern-order-step-3)=
### Step 3: It is kernel PCA again

Where is the kernel? Take the {term}`pseudo-inverse` of the Laplacian, $\mat{K} = \mat{L}^+$. It has the same eigenvectors, and one over each eigenvalue:

$$
\mat{L} \vect{v} = \lambda \vect{v}, \;\; \lambda > 0
\quad \Rightarrow \quad
\mat{L}^+ \vect{v} = \tfrac{1}{\lambda} \vect{v}
$$ (kern-order-eq-inverse)

So the *smallest* eigenvalue of $\mat{L}$ above zero is the *largest* of $\mat{L}^+$. And $\mat{L}^+$ is a valid kernel matrix: symmetric, and no eigenvalue is negative. It is even centred already, because $\mat{L} \vect{1} = \vect{0}$. **So the smoothest function on the graph is the first component of a kernel PCA with the kernel $\mat{L}^+$** [@ham2004kernelview].

It is called the {term}`commute-time kernel`. Let somebody walk at random along the edges. The distance that belongs to this kernel is the time to go from $i$ to $j$ and back, up to a factor. For two maps on both sides of the hook, the RBF sees the short way through the air. The walker must go all the way round.

There is one small difference. Here the size of $\vect{v}$ is $\vect{v}^\top \vect{v}$, and in step 2 it was $\vect{v}^\top \mat{D} \vect{v}$. If all samples have about as many neighbours, this changes little. Here the order is as good with both.

:::{dropdown} Code: the same order from a kernel

```python
K = kl.commute_time_kernel(graph)
values, V = jnp.linalg.eigh(K)
print(likeness(V[:, -1]), float(jnp.abs(K.sum(0)).max()) < 1e-10)  # 1.0 True
```
:::

(kern-order-step-4)=
### Step 4: How many neighbours?

This is the only setting, and it can break the method in two ways.

::::{figure}
:label: fig-kern-order-neighbours

:::{anywidget} figures/order.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "A slider for the number of neighbours. Above, a square that shows which maps are joined: for three neighbours a narrow band along the diagonal, for 20 a wide one with extra spots far from it. Below, the coordinate against the true date: a rising line for 3, and one that turns back for 20"
}
:::

Above: a blue square means that these two maps are joined. Both axes are in the true order, so a chain is a narrow band.
::::

| Neighbours $n$ | 1 | 2 | 3 | 5 | 10 | 15 | 20 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Pieces of the graph | 16 | 2 | 1 | 1 | 1 | 1 | 1 |
| Rank correlation, 2020 | — | — | 1.00 | 1.00 | 0.99 | 0.89 | 0.66 |

- **Too few**, and the graph falls into pieces. Then there is more than one eigenvalue zero, and the "smoothest function" only says which piece a map is in. Count the pieces before you look at the coordinates.
- **Too many**, and the edges jump across the hook. Then we are back at PCA.

So take the smallest $n$ that keeps the graph in one piece, or a bit more. For this you don't need the dates.

**More data can break it.** With a map for each day and three neighbours, the graph of 2020 has four pieces. The three closest maps are then all from the days around, and where the eddy moves faster nothing joins the two sides. So with denser samples you need more neighbours. And **with too few data** it gets shaky. With a map every 30 days there are only 9 maps in 2020. Three neighbours are then already too many (0.62), and two keep the graph in one piece. But the result depends on the day on which we start: between 0.48 and 1.00, and 0.80 in the middle.

(kern-order-step-5)=
### Step 5: A new map

PCA gives a formula for any new map. Eigenmaps give only numbers for the maps that were in the graph. For a new one there are two simple ways:

1. **A mean of its neighbours.** Find its closest old maps, and take the weighted mean of their coordinates. This is the kernel smoother of [page 5.4](#kern-smooth).
2. **A linear formula.** Ask from the start for the smoothest function *of the form* $v_i = \vect{a}^\top \vect{z}_i$, where $\vect{z}_i$ are the PCA components of the map. This is called {term}`locality-preserving projections <Locality-preserving projections>` [@he2003lpp]. Then a new map only needs a dot product.

We try both on the days between, 196 maps for 2020. To give the error in days, we use the dates of the old maps: from the coordinate of the new map we read off its date.

::::{figure}
:label: fig-kern-order-placed

:::{anywidget} figures/order.mjs
:css: figures/start.css

{
  "figure": "placed",
  "alt": "The coordinate against the true date, for old and new maps. With the mean of the neighbours the new maps lie between the old ones on a rising line. With the linear formula the line is noisy and flat in places"
}
:::

Where the new maps go, with both ways.
::::

| How far the date is off, median in days | 2019 | 2020 | 2022 |
|:--|--:|--:|--:|
| Take the date of the closest old map | 1.5 | 2.0 | 2.0 |
| **Mean of the neighbours** | **0.8** | **0.6** | **0.9** |
| Linear, from 10 components | 2.2 | 5.1 | 4.8 |
| Linear, from 30 components | 2.8 | 3.9 | 3.5 |

The mean of the neighbours works well. The linear formula doesn't. In 2020 one new map in ten is off by more than 20 days, also with 30 components. This is the lesson of the whole page: a straight formula can't follow a hook. **LPP is worth it if you need a formula, for millions of new samples, and the road isn't too bent.**

:::{dropdown} Code: place new maps

Here we take every second map as new, because the figures carry only 50 maps.

```python
second = np.argsort(np.argsort(day)) % 2 == 1  # every second map, by date, is new
old, new = X[~second], X[second]
learned = kl.LaplacianEigenmaps(1, n_neighbors=3, weighting="connectivity").fit(old)
y = np.asarray(learned.embedding[:, 0])
D = np.linalg.norm(np.asarray(new)[:, None] - np.asarray(old), axis=-1)
weights = np.maximum(np.sort(D, 1)[:, [3]] - D, 0)  # zero from the fourth neighbour on
guess = weights @ y / weights.sum(1)

pca = kl.KernelPCA(kl.Linear(), 10).fit(old)
lpp = kl.LocalityPreservingProjections(1, n_neighbors=3, weighting="connectivity")
lpp = lpp.fit(pca.embedding)
line = lpp.transform(pca.transform(new))[:, 0]
for name, v in {"mean of neighbours": guess, "linear": line}.items():
    ranks = [np.argsort(np.argsort(np.asarray(a))) for a in (v, day[second])]
    print(name, round(abs(float(np.corrcoef(*ranks)[0, 1])), 2))
# mean of neighbours 1.0
# linear 0.8
```
:::

(kern-order-test)=
## Does it work?

| Question | Answer here |
|:--|:--|
| Can one find the order without dates? | yes, for three eddies out of three |
| Is it better than PCA? | yes: 1.00, and 0.63 to 0.87 for PCA |
| Does an RBF do it? | no, with none of six lengths |
| Can one place a new map? | yes, with its neighbours, to about a day |

But look at what made it easy. One thing changes much more than all others along the film: the eddy moves and gets weaker, and the season goes on at the same time. The maps are smooth in time, because each one is made from the altimeter passes of several days. And we cut the film at the right places. Over a whole year or more there are new eddies, and the Gulf may look the same twice.

And be careful with the numbers themselves. The coordinate gives the *order*, not the time. Its steps are small at both ends of the film, because half a wave is flat there, and in between they depend on how the maps are joined.

(kern-order-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| All distances | $N^2 D$ | $8 N^2$ bytes |
| The graph, only the edges | sorting, about $N^2$ | $32 n N$ bytes at most |
| All eigenvectors of a full matrix | about $10 N^3$ | $8 N^2$ bytes |
| Two eigenvectors of a sparse matrix | $2 n N$ for each step | $32 n N$ bytes at most |
| One new map from its neighbours | $N D$ | — |

**Numbers check.** With 50 maps of 1,240 cells: the distances need $50^2 \times 1{,}240 = 3 \times 10^6$ operations, and the eigenvectors $10 \times 50^3 = 10^6$ ✓. All fits for this page took 0.2 seconds.

The gain comes with many samples. For $N = 10^6$ and $n = 10$, the full matrix would need 8 TB. The edges need at most 320 MB. (To find them, one can't keep all distances either. One computes them in blocks, or uses a search for approximate neighbours, see [page 3b.4](#kern-crowd).) This is the big difference to the kernels before: **this kernel matrix is never written down, only its sparse inverse.**

(kern-order-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-order-a1), close is close | the same picture comes twice, or there is strong noise | edges far from the diagonal, a road that is cut short | fewer neighbours, remove the noise first ([page 6.1](#kern-bend-step-4)) |
| [A2](#kern-order-a2), dense enough | the eddy moves far between two maps, or there are only a few maps | an order that depends on which maps you took | more maps, or inputs that change slowly, such as the place of the hill |
| [A3](#kern-order-a3), one piece | too few neighbours, or groups that are really apart | more than one eigenvalue zero | more neighbours, or treat each piece alone |
| One thing changes | two things change at once, such as place and strength | one coordinate isn't enough | keep two or three |

(kern-order-which)=
## Which one to take

| You want | Take |
|:--|:--|
| patterns, a way back, a formula for new samples | PCA, or PCA with a curved way back ([page 6.1](#kern-bend)) |
| the order of things that move or grow, or groups of any shape | a graph of neighbours |
| … and new samples now and then | the mean of the neighbours |
| … and a formula | LPP, if the road isn't too bent. Else fit a kernel ridge to the coordinates |
| coordinates that keep the true distances along the road | Isomap. This and other methods are in [manipy](https://github.com/jejjohnson/manipy) |

(kern-order-chapter)=
## The end of the chapter

This was the last page of "Find the structure". All three pages were built on the eigenvectors of a centred kernel matrix. What changed is the matrix:

| Page | The matrix | What it finds | What the kernel brought |
|:--|:--|:--|:--|
| [6.1](#kern-bend) | the kernel of one data set | a few numbers for each sample | on the way in little for the profiles, but much for a straight line afterwards. And a curved way back helps |
| [6.2](#kern-pair) | two kernel matrices, and an SVD between their components | what they share | a second pair, when one side was a single number |
| 6.3 | a kernel made from neighbours | the road on which the samples lie | the right order, where PCA and the RBF fail |

An RBF on whole profiles or maps brought little when we rebuilt profiles, compared two sets of maps, or put maps in order. **What helped was to bend the right place.** In [the next chapter](#kern-groups) we don't look for coordinates any more, but for groups and for samples that don't belong.

(kern-order-reference)=
## Words and symbols

{term}`Kernel PCA` is explained on [page 1.2](#kern-verbs-reference). New here are:

:::{glossary}
Graph Laplacian
: The matrix $\mat{D} - \mat{W}$ of a graph. With it one measures how much a function changes along the edges.

Commute-time kernel
: The pseudo-inverse of the graph Laplacian. Two samples are close if a random walk along the edges goes quickly from one to the other and back.

Pseudo-inverse
: The inverse of a matrix on the directions where it isn't zero. The other directions stay zero.

Locality-preserving projections
: Laplacian eigenmaps in which each coordinate must be a weighted sum of the inputs.

Rank correlation
: The correlation between the places in two orders. It doesn't matter how large the steps are.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$, $M$ | maps, cells, coordinates | — | — |
| $n$ | neighbours of each map | — | — |
| $\mat{X}$ | the maps | $\mathbb{R}^{N \times D}$ | cm |
| $\mat{W}$ | 1 for two maps that are joined, else 0 | $\mathbb{R}^{N \times N}$ | — |
| $\mat{D}$ | how many neighbours each map has, on the diagonal | $\mathbb{R}^{N \times N}$ | — |
| $\mat{L}$, $\mat{L}^+$ | the graph Laplacian, and its pseudo-inverse | $\mathbb{R}^{N \times N}$ | — |
| $\vect{v}$, $\lambda$ | a coordinate of all maps, and its eigenvalue | $\mathbb{R}^{N}$, — | — |
| $\vect{1}$, $\vect{0}$ | a column of ones, and of zeros | $\mathbb{R}^{N}$ | — |
| $\vect{z}_i$, $\vect{a}$ | the PCA components of a map, and their weights in LPP | $\mathbb{R}^{R}$ | cm, — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-lost-dates/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-lost-dates).

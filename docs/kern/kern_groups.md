---
title: "7.1 · k-means → kernel k-means and spectral clustering"
subtitle: "Kernel tutorials · groups and anomalies"
short_title: "7.1 Groups"
description: "Somebody has mixed up water samples from the Pacific, the Atlantic and the Mediterranean. k-means sorts them into warm and cold instead. An RBF kernel hardly helps. A graph of neighbours finds the three seas, nearly without a mistake. We show how to do k-means without ever writing down a mean, and why the graph solves nearly the same problem."
label: "kern-groups"
date: "2026-12-28"
keywords: ["kernel", "clustering", "k-means", "kernel k-means", "spectral clustering", "graph", "water masses", "temperature", "salinity", "Argo", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  PCA: Principal component analysis
---

+++ {"part": "abstract"}

We take 1,200 water samples from three seas, each with a salinity and a temperature, and forget where they come from. Can we find the three seas again? k-means can't: it puts 74 % in the right group, because it wants round groups, and each sea is a long, bent band. k-means can also be done with a kernel, and then the mean of a group is never written down. But with an RBF this only gives 82 %, even with the best length. What works is again a graph of neighbours, as on the last page: 99 %. We show that this method, spectral clustering, solves a relaxed version of kernel k-means, and so avoids its bad starts. At the end we choose the number of groups, and see how it fails in the southern oceans.

+++

(kern-groups-problem)=
## The problem

In [chapter 6](#kern-ch6) we looked for a few numbers that describe each sample. Now we ask for less: only for a **group**. Which samples belong together? Nobody gives us labels, not even for a few samples. On [page 5.3](#kern-sky) we had labels, and learned a border between them. Here we have to find the groups themselves.

### Running example: Water from three seas

Oceanographers recognize water by its salinity and its temperature. Water keeps both for a long time after it has left the surface, so each sea has its own typical pairs. If you plot temperature against salinity, each sea gives a band.

We use the Argo floats: robots that drift in the sea, dive, and measure on the way up. We take their profiles from 12 days in 2020, from three seas, between 100 and 1,500 m deep. Then we draw 400 samples from each sea, and forget where they come from.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Samples | $N$ | 1,200 | — |
| Inputs: salinity and temperature | $D$ | 2 | —, °C |
| Groups | $C$ | 3 | — |
| Neighbours of each sample | $n$ | 15 | — |
| Floats in the Pacific (15 to 50° N), the Atlantic (15 to 50° N) and the Mediterranean | — | 178, 106, 28 | — |

::::{figure}
:label: fig-kern-groups-water

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "water",
  "alt": "Temperature against salinity for 1,200 samples. The Pacific is a bent band on the left, the Atlantic a long slanted band next to it, and the Mediterranean a small flat patch far on the right. k-means cuts both bands into a warm and a cold part"
}
:::

Each dot is one sample. Start without colours, and say how many groups you see. Then look at what the methods do.
::::

We bring both inputs to the same scale first: subtract the mean and divide by the standard deviation. To count how many samples are in the right group, we give the groups the names that fit best. We repeat everything ten times, each time with other floats and other samples, and give the mean.

:::{dropdown} Code: the samples

The figures of this page carry the samples with them.

```python
import base64
import json
import re
import urllib.request
from itertools import permutations

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

jax.config.update("jax_enable_x64", True)

HOME = "https://raw.githubusercontent.com/jejjohnson/kernellib/main/docs/kern/"
page = urllib.request.urlopen(HOME + "figures/groups.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
read = lambda s, kind: np.frombuffer(base64.b64decode(s), kind).astype(float)
X = np.c_[35 + read(data["salt"], np.int16) / 1000, read(data["warm"], np.int16) / 1000]
sea = read(data["sea"], np.int8).astype(int)
Z = jnp.asarray((X - X.mean(0)) / X.std(0))
print(Z.shape)  # (1200, 2)


def right(groups):
    """The share of samples in the right group, with the best names for the groups."""
    names = (np.array(p)[np.asarray(groups)] for p in permutations(range(3)))
    return round(max(float((g == sea).mean()) for g in names), 3)
```
:::

(kern-groups-idea)=
## The idea

**ELI5: a party.** You want to sort the guests of a party into groups of friends. k-means puts three flags in the room, and everybody goes to the nearest flag. This works if friends stand in round circles. But if a group stands in a long queue at the buffet, its two ends go to different flags. The other way is to ask everybody: who stands next to you? Then you follow from one to the next, and the whole queue is one group.

:::{prf:algorithm} Kernel k-means
**Input:** a kernel matrix $\mat{K}$, the number of groups $C$, some first groups.

1. For each sample and each group, compute the squared distance to the mean of the group, with [](#kern-groups-eq-distance).
2. Put each sample into the group with the nearest mean.
3. Repeat until nothing changes.

**Output:** a group for each sample. Repeat with other first groups, and keep the result with the smallest sum of squared distances.
:::

:::{prf:algorithm} Spectral clustering
**Input:** the samples, the number of neighbours $n$, the number of groups $C$.

1. Join each sample with its $n$ closest ones, as on [page 6.3](#kern-order). This gives $\mat{W}$, and $\mat{D}$ holds the number of neighbours on its diagonal.
2. Take the $C$ leading eigenvectors of $\mat{M} = \mat{D}^{-1/2} \mat{W} \mat{D}^{-1/2}$, as columns.
3. Scale each row to length one. Each row now describes one sample.
4. Do k-means on these rows.

**Output:** a group for each sample.
:::

(kern-groups-model)=
## What we assume

:::{prf:assumption} We know what counts as similar
:label: kern-groups-a1
:enumerator: A1

The scaling of the inputs and the kernel say which samples are close. No method can check this without labels.
:::

:::{aside}
**A1 matters here.** If the salinity counts 8 times more than the temperature, plain k-means goes from 74 to 84 %.
:::

:::{prf:assumption} Each group hangs together
:label: kern-groups-a2
:enumerator: A2

*For the graph.* One can walk through a group in small steps, and there is a gap between two groups.
:::

:::{aside}
**A2 breaks** in the southern oceans, where the bands lie on top of each other. See [the test](#kern-groups-test).
:::

:::{prf:assumption} We know the number of groups
:label: kern-groups-a3
:enumerator: A3

Or we find it. See [step 4](#kern-groups-step-4).
:::

(kern-groups-step-1)=
### Step 1: k-means finds warm and cold

k-means looks for groups with a small sum of squared distances to their means:

$$
J = \sum_{c=1}^{C} \sum_{i \in c} {\Vert \vect{x}_i - \vect{m}_c \Vert}^2,
\qquad
\vect{m}_c = \frac{1}{N_c} \sum_{n \in c} \vect{x}_n
$$ (kern-groups-eq-goal)

Here $N_c$ is the number of samples in group $c$. The algorithm goes back and forth: compute the means, put each sample to its nearest mean, and again.

The border between two groups is then a straight line, half way between the two means. So k-means likes compact groups of about the same width. The Atlantic is a band from 3 to 25 °C. k-means cuts it, and the Pacific too, into a warm and a cold part. Only 74 % of the samples are in the right group.

**This isn't bad luck.** We tried 100 random starts, and all of them end at the same sum, to within 0.1 %. k-means has found what it was looking for, but we asked for the wrong thing.

(kern-groups-step-2)=
### Step 2: The mean that nobody writes down

Now we replace $\vect{x}$ by the features $\gvect{\phi}(\vect{x})$ of a kernel. For an RBF there are infinitely many, so we can't compute the mean of a group. But we only need the *distance* to it. We multiply the square out:

$$
{\Vert \gvect{\phi}(\vect{x}) - \vect{m}_c \Vert}^2
= k(\vect{x}, \vect{x})
- \frac{2}{N_c} \sum_{n \in c} k(\vect{x}, \vect{x}_n)
+ \frac{1}{N_c^2} \sum_{n, m \in c} k(\vect{x}_n, \vect{x}_m)
$$ (kern-groups-eq-distance)

You can read it in words. The middle term is the average similarity of the sample to the group. The last one says how similar the group is to itself. So a sample goes to the group that it resembles most, after a correction for groups that are tight.

**Only entries of $\mat{K}$ appear.** With the dot product as the kernel, this is exactly k-means.

::::{figure}
:label: fig-kern-groups-step

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "step",
  "alt": "The samples, coloured by their group, with buttons to go one step further, to the end, or to a new random start, for k-means and for RBF kernels of six lengths. No length finds the three bands"
}
:::

The method runs here in your browser. The number behind RBF is its length, in standard deviations. Try to find the three seas.
::::

| Right group, mean of ten draws | |
|:--|--:|
| k-means | 74 % |
| RBF, length 0.1 | 49 % |
| RBF, length 0.2 | 80 % |
| RBF, length 0.3 (the best) | 82 % |
| RBF, length 0.5 | 77 % |
| RBF, length 2 | 75 % |

So the RBF helps a little, and not enough. And we even chose the length with the true seas, which nobody could do in real life.

**Why does it fail?** With a long length, the RBF is nearly plain k-means. With a short one, a sample resembles only the samples close to it. Then the two ends of the Atlantic are as different from each other as from the Pacific: all these similarities are nearly zero. Nothing says that one can *walk* from one end to the other.

And again the search isn't to blame. In the draw of the figures and for the length 0.3, the groups that we find have a sum of 596. The true seas have 638, which is worse. So even a perfect search would not return the seas.

:::{dropdown} Code: kernel k-means

```python
def to_means(K, g, C):
    """The squared distance of each sample to the mean of each group."""
    H = jnp.eye(C)[g]
    size = H.sum(0)
    KH = K @ H / size
    return jnp.diag(K)[:, None] - 2 * KH + (H * KH).sum(0) / size


def kernel_kmeans(K, C, starts=20, seed=0):
    """The groups with the smallest sum, from some random starts."""
    rng, best = np.random.default_rng(seed), (np.inf, None)
    to_all = jnp.diag(K)[:, None] + jnp.diag(K) - 2 * K
    for _ in range(starts):
        # the first means are samples, each far from the ones before
        first = [rng.integers(len(K))]
        for _ in range(C - 1):
            p = np.maximum(np.asarray(to_all[:, np.array(first)]).min(1), 0)
            first.append(rng.choice(len(K), p=p / p.sum()))
        g = to_all[:, np.array(first)].argmin(1)
        for _ in range(300):
            new = to_means(K, g, C).argmin(1)
            if (new == g).all():
                break
            g = new
        total = float(to_means(K, g, C).min(1).sum())
        if total < best[0]:
            best = total, g
    return best[1]


print(right(kernel_kmeans(Z @ Z.T, 3)))  # 0.731
for length in (0.2, 0.3, 0.5, 2.0):
    print(length, right(kernel_kmeans(kl.RBF(lengthscale=length)(Z, Z), 3)))
# 0.2 0.812
# 0.3 0.768
# 0.5 0.759
# 2.0 0.737
```
:::

(kern-groups-step-3)=
### Step 3: Neighbours, and an eigenvalue problem

On [the last page](#kern-order) we joined each sample with its closest ones and got a road through the data. Let's do the same here, with 15 neighbours. Now the two ends of the Atlantic are connected, through all the samples between them. And only few lines go from one sea to another.

::::{figure}
:label: fig-kern-groups-graph

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "graph",
  "alt": "The samples with thin lines to their neighbours, and a slider for the number of neighbours. With 15, the lines stay inside the bands, and the groups are the three seas. With 100, the groups are cut across again"
}
:::

The groups from the graph, for 3 to 100 neighbours.
::::

As the kernel we take the table of the graph, $\mat{M} = \mat{D}^{-1/2} \mat{W} \mat{D}^{-1/2}$. So a pair that is joined gets one divided by (the root of) their numbers of neighbours, and any other pair gets zero. We could now run kernel k-means with it. But look at what it has to solve. Multiply out the goal [](#kern-groups-eq-goal) with [](#kern-groups-eq-distance):

$$
J = \mathrm{tr}(\mat{K}) - \mathrm{tr}(\mat{Z}^\top \mat{K} \mat{Z}),
\qquad
Z_{ic} = \begin{cases} 1/\sqrt{N_c} & \text{if } i \in c \\ 0 & \text{else} \end{cases}
$$ (kern-groups-eq-trace)

The first term doesn't depend on the groups. So **kernel k-means looks for the $\mat{Z}$ with the largest $\mathrm{tr}(\mat{Z}^\top \mat{K} \mat{Z})$**. The columns of $\mat{Z}$ have length one, and they are orthogonal, because no sample is in two groups: $\mat{Z}^\top \mat{Z} = \mat{I}$.

The difficult part is that $\mat{Z}$ must have this special form, with one entry in each row. So we drop this rule for a moment, and keep only $\mat{Z}^\top \mat{Z} = \mat{I}$. We know the answer to this problem from [page 6.1](#kern-bend): the leading eigenvectors of $\mat{K}$. This is called a {term}`relaxation`. Afterwards we go back from the eigenvectors to groups, with a k-means on their rows. This is {term}`spectral clustering` [@ng2001spectral; @vonluxburg2007tutorial; @dhillon2004kernel].

:::{aside}
Shift $\mat{K}$ by the identity if it has negative eigenvalues, as $\mat{M}$ does. Every $\mat{Z}$ then gets the same amount more, so the best groups don't change. But a large shift ties each sample to the group it is in, and the algorithm hardly moves.
:::

The eigenvalues also tell us how well one can do at all. No groups can reach more than the sum of the $C$ largest eigenvalues:

| $\mathrm{tr}(\mat{Z}^\top \mat{M} \mat{Z})$, one draw | | Right group |
|:--|--:|--:|
| No groups can reach more | 2.999 | |
| Spectral clustering | 2.986 | 99.9 % |
| The true seas | 2.981 | 100 % |
| Kernel k-means with the same $\mat{M}$, started from the groups of plain k-means | 2.956 | 73 % |
| … best of 20 random starts | 2.708 | 62 % |

**So the kernel is right this time**, because the true seas score nearly as high as possible. But kernel k-means doesn't find them. In a graph, nearly all similarities are zero, so a sample sees only its own few neighbours, and the groups soon get stuck. The eigenvectors look at the whole graph at once. If we start kernel k-means from the groups of the spectral method, no sample moves any more.

(For this table, kernel k-means moves one sample at a time, whenever this makes $J$ smaller. The steps of the algorithm above, which move all samples together, have more trouble with this matrix, and they end lower.)

:::{dropdown} Code: spectral clustering

`laplacian_eigpairs` gives the smallest eigenvalues of $\mat{I} - \mat{M}$, which are the largest of $\mat{M}$.

```python
graph = kl.knn_graph(Z, 15, weighting="connectivity")
low, U = kl.laplacian_eigpairs(graph, 6, normalization="symmetric")
rows = U[:, :3] / jnp.linalg.norm(U[:, :3], axis=1, keepdims=True)
groups = kernel_kmeans(rows @ rows.T, 3)
print(right(groups))  # 0.999
print(kl.n_components_graph(graph), np.round(np.asarray(low), 4) + 0.0)
# 2 [0.     0.     0.0008 0.0021 0.0029 0.0045]
```
:::

**How many neighbours?** With 10 to 20, between 97 and 99 % are right. With 3, the graph has eight pieces or more, and the groups are some of these pieces (68 %). With 100, the lines go across the gap between the seas, and we are at 80 %. This is the same trade as on [page 6.3](#kern-order-step-4).

(kern-groups-step-4)=
### Step 4: How many groups?

We told the methods to look for three groups. Without this, the sum $J$ can't help us: it always gets smaller with more groups. There are two common ways.

**Look for a gap in the eigenvalues.** If the graph had three separate pieces, $\mat{I} - \mat{M}$ would have three eigenvalues of zero, and the fourth would be larger. Here the first five are 0, 0, 0.0008, 0.0021 and 0.0029. So the gap doesn't tell us to take three: after the third it is 0.0013, and further on there are larger ones. A long band is itself easy to cut in two, and this also gives small eigenvalues.

**Ask whether the groups come back.** Split the samples into two halves, and find the groups in each half alone. Then use the groups of the first half to say in which group each sample of the second half should be, by a vote of its neighbours. How often do both agree? [@lange2004stability] (With half of the samples, we take 7 neighbours in place of 15. And we show the plain agreement, without a correction for chance.)

::::{figure}
:label: fig-kern-groups-many

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "many",
  "alt": "Above, the samples with 2 to 7 groups. Below, the agreement of two halves against the number of groups. The mean is highest for three groups, with 92 percent, and between 79 and 86 percent for the others"
}
:::

Above: the groups from all samples of one draw. Below: how well two halves agree. Each small dot is one draw of 1,200 samples.
::::

Three groups come back best (92 %), and all other numbers are between 79 and 86 %. But look at the small dots: a single draw can mislead you. And four groups aren't "wrong". They cut off a part of a band, which can be useful too. **The number of groups is a question about what you need, and the data only say which answers are stable.**

(kern-groups-step-5)=
### Step 5: A new sample

After k-means, a new sample goes to the nearest mean. After spectral clustering there is no mean to compare with. The simplest way is a vote: find its 15 closest old samples, and take the group that most of them are in.

We test this with the floats that we have not used, about 430 profiles in each draw. The groups get their names from the old samples.

| Right, mean of ten draws | Pacific | Atlantic | Mediterranean |
|:--|--:|--:|--:|
| Single samples of new floats | 99 % | 97 % | 100 % |
| Whole profiles, by a vote of their 29 samples | 100 % | 100 % | 100 % |

A sample alone can be in doubt, but a profile isn't.

(kern-groups-test)=
## Does it work?

| Right group | Mean of ten draws | Worst to best |
|:--|--:|--:|
| k-means | 74 % | 70 to 76 % |
| k-means, salinity counts 8 times more | 84 % | 79 to 98 % |
| A mixture of three normal distributions | 70 % | 67 to 72 % |
| Kernel k-means, RBF of the best length | 82 % | 77 to 86 % |
| **Graph of 15 neighbours** | **99 %** | **96 to 100 %** |

- **A mixture of normals** can have long and slanted groups. But the bands are bent, and most of their samples are at the cold end. This is probably why it doesn't help.
- **Seas of different size.** We took as many samples from each sea. If we take the samples as they come, more than half are from the Pacific. The graph still gets 99 % (three draws), and k-means 72 %.
- **Chosen with the truth.** We took 15 neighbours after looking at the scores. But 10 or 20 would give nearly the same.

**Now the oceans of the south.** We do the same with the Pacific, the Atlantic and the Indian Ocean between 15 and 50° S. In three draws, the graph puts 41 % in the right group, k-means 40 %, and guessing would give 33 %. Both fail. South of these oceans, a current goes round the whole Earth and mixes their water. So their bands lie on top of each other, and there is no gap to find. With only these two inputs, we don't expect another kernel to repair this. One would need more inputs, such as oxygen, or the place.

**Clustering always gives an answer.** It gives three groups in the south too, and they look tidy. And comparing two halves doesn't warn us clearly: they agree on 83 % of the samples, which is less than the 92 % in the north, but some of the good draws there were lower. So groups that come back need not mean what you think. Compare them with something that the method hasn't seen.

(kern-groups-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| k-means, each step | $N C D$ | $8 N D$ bytes |
| Kernel k-means, each step | $N^2 C$ | $8 N^2$ bytes |
| All eigenvectors of a full matrix | about $10 N^3$ | $8 N^2$ bytes |
| $C$ eigenvectors of a sparse graph | about $2 n N$ for each step and vector | $32 n N$ bytes at most |

**Numbers check.** For $N = 1{,}200$, the kernel matrix needs $8 \times 1{,}200^2 = 12$ MB, and the eigenvectors about $2 \times 10^{10}$ operations, which is below a second ✓. All fits for this page together took two and a half minutes, for ten draws and every setting in the tables.

For many samples, k-means is by far the cheapest. The full kernel matrix is out of the question for $N = 10^6$ (8 TB), but the graph is not: 480 MB at most for 15 neighbours. Take Lanczos or ARPACK for its eigenvectors (`method="arpack"`), and plain k-means for their rows. Our code above builds $N \times N$ tables for both, which is fine only for small $N$.

(kern-groups-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-groups-a1), similar | an input counts too much or too little | other groups when you change the units | think about what a difference means, try two or three scalings |
| [A2](#kern-groups-a2), groups hang together | groups overlap, or a bridge of samples joins them | groups that agree with nothing you know | more inputs, or no groups at all |
| … | a group is thin somewhere | it falls into two | more neighbours |
| [A3](#kern-groups-a3), the number | nobody knows it | a whole range of answers | compare two halves, and ask what you need |

(kern-groups-which)=
## Which one to take

| You have | Take |
|:--|:--|
| compact groups, or very many samples | k-means |
| long or bent groups with a gap between them | a graph of neighbours, spectral clustering |
| a good kernel for things that aren't points, such as maps or curves | kernel k-means, or spectral clustering with that kernel |
| groups that overlap | a mixture, which gives a probability instead of a group |
| labels, even a few | use them: [page 5.3](#kern-sky) |

**Next.** Here we asked which samples belong together. In 7.2, a page that is still to come, we ask which sample belongs to nobody.

(kern-groups-reference)=
## Words and symbols

The graph and its Laplacian are explained on [page 6.3](#kern-order-reference). New here are:

:::{glossary}
k-means
: Find groups such that the samples are close to the mean of their group. It takes turns: means from groups, and groups from means.

Kernel k-means
: k-means on the features of a kernel. The distance to a mean is computed from entries of the kernel matrix.

Relaxation
: Drop a rule that makes a problem hard, solve the easy problem, and go back to the nearest answer that follows the rule.

Spectral clustering
: Groups from the leading eigenvectors of a graph or a kernel matrix, with a k-means on their rows.

Water mass
: Water with a common origin, which one recognizes by its salinity and temperature.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$, $C$ | samples, inputs, groups | — | — |
| $N_c$, $n$ | samples in group $c$, neighbours of each sample | — | — |
| $\vect{x}_i$, $\vect{m}_c$ | a sample, and the mean of a group | $\mathbb{R}^{D}$ | — (scaled) |
| $\gvect{\phi}$ | the features of the kernel | — | — |
| $J$ | the sum of the squared distances to the means | — | — |
| $\mat{K}$ | the kernel matrix | $\mathbb{R}^{N \times N}$ | — |
| $\mat{W}$, $\mat{D}$ | the graph, and the number of neighbours on the diagonal | $\mathbb{R}^{N \times N}$ | — |
| $\mat{M}$ | the graph, scaled by the numbers of neighbours | $\mathbb{R}^{N \times N}$ | — |
| $\mat{Z}$ | the groups as a matrix | $\mathbb{R}^{N \times C}$ | — |
| $\mat{I}$ | the identity | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-three-oceans/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-three-oceans).

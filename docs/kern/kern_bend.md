---
title: "6.1 · PCA → kernel PCA, and the way back"
subtitle: "Kernel tutorials · find the structure"
short_title: "6.1 Kernel PCA"
description: "PCA turns 16 temperatures into a few numbers, and back again. But under the equator the warm layer moves up and down, and PCA can only add and subtract patterns. We bend the way in with a kernel, and then the way back. Only one of the two makes the profiles better."
label: "kern-bend"
date: "2026-12-27"
keywords: ["kernel", "PCA", "kernel PCA", "pre-image", "centring", "denoising", "EOF", "thermocline", "kernel ridge regression", "TAO", "Pacific", "kernellib"]
abbreviations:
  PCA: Principal component analysis
  RBF: Radial basis function, the bell-shaped kernel
  TAO: Tropical Atmosphere Ocean, an array of moorings in the Pacific
  EOF: Empirical orthogonal function, the name of PCA patterns in ocean science
---

+++ {"part": "abstract"}

PCA turns many numbers into a few, and gives a way back. In ocean science the patterns are called EOFs. In this tutorial we do this with temperature profiles from the equator in the Pacific, where a warm layer moves up and down. PCA can only add and subtract patterns, so with two numbers it often makes profiles that can't exist. There are two places where a kernel can help: on the way in (kernel PCA), and on the way back (a kernel ridge from the few numbers to the profile, the pre-image). Here the way back makes the error a quarter smaller with two numbers, and works just as well after the plain PCA. The kernel on the way in doesn't make the profiles better. It helps with something else: afterwards a simple straight line can read off the depth of the warm layer.

+++

(kern-bend-problem)=
## The problem

In chapter 5 we had a target. Now there is none. We have only the data, and ask: **how many numbers does one need to describe them, and which ones?**

The classical answer is PCA. It finds the patterns in which the data differ most from their mean. Each sample is then the mean, plus a little of pattern one, plus a little of pattern two, and so on. That is good if things get stronger and weaker. But many things in the ocean *move*: a front, an eddy, a layer. And something that has moved isn't the sum of two patterns.

### Running example: A warm layer that moves

Under the equator in the Pacific, warm water lies on cold water. The border between them is sharp, and it is called the thermocline. In the west it is deep, and off South America it is close to the surface. During El Niño it goes down in the east. Moorings measure the temperature at many depths, every day.

We take daily profiles from eight moorings of the TAO/TRITON array, all on the equator, from 156° E to 95° W.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Depths, every 20 m from 0 to 300 m | $D$ | 16 | — |
| Profiles to learn from, 1984 to 2004 | $N$ | 770 | — |
| Profiles to choose the settings, 2005 to 2007 | — | 500 | — |
| Profiles for the test, 2008 to 2026 | — | 633 | — |
| How much the temperature varies around the mean profile | — | 3.58 | °C |
| How much the depth of the warm layer varies | — | 63 | m |

The depth of the warm layer is where the water has 20 °C. We take at most 100 days of each mooring, spread over its years. So two neighbours in the list are between a day and some weeks apart.

The first pattern of PCA already holds 91 % of the variance. What does it do? Move the slider.

::::{figure}
:label: fig-kern-bend-moves

:::{anywidget} figures/bend.mjs
:css: figures/start.css

{
  "figure": "moves",
  "alt": "Temperature against depth, from 0 to 300 m, with a slider for the first component. The straight way back gives profiles that are too warm at 60 m, or that have a cold bump at 140 m. The curved way back moves the warm layer down, like the grey profiles of real days"
}
:::

The grey lines are the 12 real profiles whose first component is closest to the slider. The purple line is what PCA makes of this one number. The blue line comes later, in [step 3](#kern-bend-step-3).
::::

In the middle all is fine. But go to the right end: PCA says that the water at 60 m is 0.7 °C warmer than at the surface. In our real profiles it is never more than 0.33 °C. And at the left end, the water at 140 m is colder than at 260 m, which no real profile shows. **PCA multiplies one fixed pattern with a larger and larger number, and the real layer moves down instead.**

:::{dropdown} Code: the profiles

The figures of this page carry the profiles with them.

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
page = urllib.request.urlopen(HOME + "figures/bend.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
raw = np.frombuffer(base64.b64decode(data["profiles"]["temperature"]), np.int16)
T = raw.reshape(-1, len(data["depth"])) / 100
learn = data["profiles"]["learn"]
old, new = T[:learn], T[learn:]  # before 2005, and from 2008 on
print(old.shape, new.shape)  # (770, 16) (633, 16)


def error(guess):
    return round(float(np.sqrt(np.mean((np.asarray(guess) - new) ** 2))), 2)
```
:::

(kern-bend-idea)=
## The idea

**ELI5: a street with a bend.** You want to say where on a street a house is. If the street is straight, one number is enough, and you can measure it with a ruler. If the street has a bend, the ruler still gives one number for each house. But if you go back from the number and stay on the ruler, you end up in a garden. What you need is a map that says: for this number, this is where the street is.

PCA is the ruler. It has two halves: a **way in**, from the 16 temperatures to a few numbers, and a **way back**. Each half can be straight, or bent with a kernel:

```text
   16 temperatures                 a few numbers                 16 temperatures
        x          ── way in ──▶        z         ── way back ──▶       x̂

               straight: PCA                straight: add the patterns
               bent: kernel PCA             bent: kernel ridge (the pre-image)
```

:::{prf:algorithm} Kernel PCA with a way back
**Input:** profiles $\mat{X}$, a kernel $k$, the number of components $M$, a second kernel $k_z$ and a ridge $c$ for the way back.

1. Compute the kernel matrix $\mat{K}$ and centre it: $\tilde{\mat{K}} = \mat{H} \mat{K} \mat{H}$.
2. Take its $M$ largest eigenvalues $\lambda_j$ and their eigenvectors $\vect{u}_j$. The new coordinates of the samples are $\sqrt{\lambda_j} \, \vect{u}_j$, the columns of $\mat{Z}$.
3. A new profile gets its coordinates from its kernel with the old ones.
4. The way back is a kernel ridge from $\mat{Z}$ to the profiles $\mat{X}$, with $k_z$ and $c$.

**Output:** $M$ numbers for any profile, and a profile for any $M$ numbers.
:::

With $k(\vect{x}, \vect{x}') = \vect{x}^\top \vect{x}'$, the first three steps are the plain PCA.

(kern-bend-model)=
## What we assume

:::{prf:assumption} A few numbers are enough
:label: kern-bend-a1
:enumerator: A1

The profiles lie close to a surface with few dimensions. It may be bent.
:::

:::{aside}
**A1 breaks** if each depth does what it wants. Here it holds well: the depths are only 20 m apart, and one number holds 91 % of the variance.
:::

:::{prf:assumption} The old years show all shapes
:label: kern-bend-a2
:enumerator: A2

The way back learns only from profiles that it has seen.
:::

:::{aside}
**A2 breaks** in new conditions. Far from the old data, the way back returns the mean profile.
:::

:::{prf:assumption} One length for all depths
:label: kern-bend-a3
:enumerator: A3

The RBF compares two profiles with one distance: the root of the summed squares over the 16 depths.
:::

:::{aside}
**A3 breaks** if the inputs have different units. Then scale them first ([page 2.3](#kern-input)).
:::

(kern-bend-step-1)=
### Step 1: PCA with a matrix of samples

PCA is usually written with the covariance of the depths, a matrix with $16 \times 16$ numbers. But we can get the same coordinates from the dot products between the *samples*. Let $\tilde{\mat{X}}$ hold the profiles without their mean, one in each row. If $\vect{v}$ is a pattern of PCA, then

$$
\tilde{\mat{X}}^\top \tilde{\mat{X}} \, \vect{v} = \lambda \, \vect{v}
\quad \Rightarrow \quad
\tilde{\mat{X}} \tilde{\mat{X}}^\top (\tilde{\mat{X}} \vect{v}) = \lambda \, (\tilde{\mat{X}} \vect{v})
$$ (kern-bend-eq-dual)

We have only multiplied both sides with $\tilde{\mat{X}}$ from the left. $\tilde{\mat{X}} \vect{v}$ is the list of the coordinates of all samples. So **the coordinates are an eigenvector of the matrix of dot products**, with the same eigenvalue. Its length is $\sqrt{\lambda}$, because $\|\tilde{\mat{X}} \vect{v}\|^2 = \vect{v}^\top \tilde{\mat{X}}^\top \tilde{\mat{X}} \vect{v} = \lambda$. This is the $\sqrt{\lambda_j}$ of the algorithm.

Now there are only dot products, and so we can put a kernel in their place ([page 4.2](#kern-routes)).

:::{dropdown} Code: the same PCA twice

```python
mean = old.mean(0)
_, s, V = np.linalg.svd(old - mean, full_matrices=False)
print((s**2 / (s**2).sum())[:3].round(3))  # [0.911 0.052 0.018]

Z, Z_new = (old - mean) @ V[:2].T, (new - mean) @ V[:2].T
print(error(mean + Z_new @ V[:2]))  # 0.75
```

And with the matrix of dot products between the 770 samples:

```python
A = old - mean
K = A @ A.T
values, U = np.linalg.eigh(K)
Z_dual = U[:, ::-1][:, :2] * np.sqrt(values[::-1][:2])
print(np.abs(np.abs(Z_dual) - np.abs(Z)).max() < 1e-10)  # True
```
:::

**Centring.** PCA needs data without their mean. With a kernel, the mean that we have to take away is the mean of the *features*, and we can't touch the features. But we can take it away in the matrix [@scholkopf1998kpca]:

$$
\tilde{\mat{K}} = \mat{H} \mat{K} \mat{H},
\qquad
\mat{H} = \mat{I} - \tfrac{1}{N} \vect{1} \vect{1}^\top
$$ (kern-bend-eq-centre)

In words: take away the mean of each row and of each column, and add the mean of all. If one forgets it, the first component is wasted. We tried it, with an RBF of 45 °C. The first component then holds 93 % of the matrix, which sounds great. But it is nearly the same number for all days. Its spread is 3 % of its mean. **It says only that all profiles are temperature profiles.**

A **new profile** must be centred in the same way, with the means of the old ones:

$$
\tilde{k}_i = k(\vect{x}_*, \vect{x}_i) - \tfrac1N \textstyle\sum_l k(\vect{x}_*, \vect{x}_l) - \tfrac1N \sum_l k(\vect{x}_l, \vect{x}_i) + \tfrac{1}{N^2} \sum_{l,m} k(\vect{x}_l, \vect{x}_m),
\qquad
z_j = \tfrac{1}{\sqrt{\lambda_j}} \, \tilde{\vect{k}}^\top \vect{u}_j
$$ (kern-bend-eq-new)

(kern-bend-step-2)=
### Step 2: Bend the way in

What does the kernel do to the picture? Each dot is one day.

::::{figure}
:label: fig-kern-bend-plane

:::{anywidget} figures/bend.mjs
:css: figures/start.css

{
  "figure": "plane",
  "alt": "The first two components of the 770 days, coloured by the depth of the warm layer. With PCA they form a bent band, from a shallow layer on the left to a deep one on the right. With a long RBF the picture is nearly the same, and with a short one the two ends become arms"
}
:::

The first two components, for PCA and for an RBF with three lengths. The colour is the depth of the warm layer. PCA never saw this number, but its first component follows it (correlation 0.98).
::::

Two things to see here:

- With PCA the days lie on **a bent band**. The second component is mostly there to describe the bend. This is typical if something moves, and it has a name: the {term}`horseshoe effect`.
- With a **long length** the RBF gives the same picture. This must be so. For a small distance $d$ and a long length $\ell$, the RBF is $1 - d^2 / 2 \ell^2$, and after centring this is the dot product, divided by $\ell^2$. So plain PCA is the end of the road for long lengths. The typical distance between two profiles is 13.6 °C, so 45 °C is long.

(kern-bend-step-3)=
### Step 3: Bend the way back

PCA goes back in a straight line: the mean, plus $z_1$ times pattern one, plus $z_2$ times pattern two. With the kernel there is a problem. A point in the space of the features usually doesn't belong to any profile. We need a profile that fits best, and this is called the {term}`pre-image`.

There is a simple way to get it: **learn it** [@bakir2004preimage]. We have 770 pairs of coordinates and profiles. So we fit a kernel ridge from one to the other, as in chapter 5, only with 16 outputs at once:

$$
\hat{\vect{x}}(\vect{z}) = \bar{\vect{x}} + \tilde{\mat{X}}^\top (\mat{K}_z + c \, \mat{I})^{-1} \vect{k}_z(\vect{z})
$$ (kern-bend-eq-back)

And nobody says that $\vect{z}$ must come from kernel PCA. **The curved way back works for plain PCA too.** So there are four combinations, and we try all of them. The settings (the length in, the length back, the ridge) are chosen for each combination on the profiles of 2005 to 2007.

::::{figure}
:label: fig-kern-bend-numbers

:::{anywidget} figures/bend.mjs
:css: figures/start.css

{
  "figure": "numbers",
  "alt": "Error of the rebuilt profile against the number of components, for four combinations. The two with a curved way back lie together and are the lowest. The straight way back after PCA is higher up to four components, and after kernel PCA it is always the highest"
}
:::

The error of the rebuilt profiles from 2008 on, for the four combinations. With the second button, every thermometer has an extra noise of 2 °C.
::::

| Error, °C; numbers that we keep | 1 | 2 | 3 | 4 | 6 | 8 |
|:--|--:|--:|--:|--:|--:|--:|
| PCA, straight way back | 1.40 | 0.75 | 0.59 | 0.38 | 0.23 | 0.16 |
| **PCA, curved way back** | **1.22** | **0.57** | **0.40** | **0.31** | **0.19** | **0.14** |
| Kernel PCA, straight way back | 1.40 | 0.79 | 0.67 | 0.53 | 0.33 | 0.25 |
| Kernel PCA, curved way back | 1.23 | 0.58 | 0.41 | 0.32 | 0.20 | 0.16 |

**The way back brings the gain.** With two numbers, the error falls from 0.75 to 0.57 °C, and with three from 0.59 to 0.40 °C. With eight numbers there is little left to gain. (The best ridge was mostly 0.001, the smallest that we allowed. So the curve follows the profiles closely.)

**The kernel on the way in brings nothing here.** For all these numbers the best length was 45 °C, the longest that we allowed, so the kernel came as close to PCA as it could. For the straight way back there is a simple reason. Among all ways to make $M$ numbers and go back in a straight line, PCA has the smallest error on the data that it learned from. No kernel can beat it there.

And the profiles that can't be? We count the rebuilt profiles in which the water is warmer than 20 m above it, by more than 0.3 °C:

| Rebuilt from | Straight way back | Curved way back |
|:--|--:|--:|
| one number | 9 % | 3 % |
| two numbers | 30 % | 12 % |
| the real profiles | 0 % | 0 % |

::::{figure}
:label: fig-kern-bend-days

:::{anywidget} figures/bend.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "One profile of the test as dots, with the straight and the curved rebuilding from one to four numbers"
}
:::

16 days of the test, rebuilt after plain PCA. On some of them the straight way is better: the curved way is better on average, not always.
::::

:::{dropdown} Code: the way in and the way back

`Linear` as the kernel gives plain PCA. The length of the way back is the typical distance between the coordinates, if we don't give one. We use a ridge of 0.01 here.

```python
ridge = 0.01 / learn  # kernellib multiplies it by the number of rows
for name, kernel in {
    "PCA": kl.Linear(),
    "RBF, 45 °C": kl.RBF(lengthscale=45.0),
    "RBF, 15 °C": kl.RBF(lengthscale=15.0),
}.items():
    pca = kl.KernelPCA(
        kernel, 2, fit_inverse_transform=True, inverse_regularization=ridge
    )
    pca = pca.fit(jnp.asarray(old))
    print(name, error(pca.inverse_transform(pca.transform(jnp.asarray(new)))))
# PCA 0.56, RBF 45 °C 0.57, RBF 15 °C 0.74
```
:::

(kern-bend-step-4)=
### Step 4: Few numbers against noise

The rebuilt profile has another use. Say that every thermometer has an extra noise of 2 °C. The noise is spread over all 16 components, and the signal sits in the first few. So if we keep only a few and go back, most of the noise is gone. This is **denoising**.

| Error, °C; numbers that we keep | 1 | 2 | 3 | 4 | 6 | 8 |
|:--|--:|--:|--:|--:|--:|--:|
| PCA, straight way back | 1.47 | 1.05 | 1.08 | 1.15 | 1.28 | 1.45 |
| PCA, curved way back | 1.33 | 1.00 | 1.07 | 1.07 | 1.11 | 1.13 |
| Kernel PCA, curved way back | 1.33 | 0.99 | 0.99 | 1.07 | 1.06 | 1.11 |

From 2 °C we come down to 1 °C. But now more isn't better. **Without noise each further number helps. With noise there is a best number, here two.** After that we bring back more noise than signal. (With kernel PCA, three are as good as two.) The curved way back suffers less from too many numbers, because its ridge holds the noise down: the best ridge is now 1 to 10, and not 0.001.

So how many components should one take? The share of the variance (91 %, 96 %, 98 %, …) doesn't know about the noise. The error does, but look out: **we had it easy, because we added the noise ourselves.** We chose the settings and drew this table with the clean profiles, which nobody has in real life. And if you compare the rebuilt profile with the noisy one that you put in, the error falls with every further number, because the noise is on both sides. What works is to compare with something that you didn't put in: a second measurement, or single thermometers that you have hidden.

(kern-bend-step-5)=
### Step 5: What kernel components are good for

So is the kernel on the way in useless? No. We have only asked the wrong question. Let us use the components as **inputs** for something simple: the depth of the warm layer, as a straight line in the components.

| Error of the depth, m; components | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| PCA | 17.5 | 16.0 | 13.0 | 13.6 | 12.7 | — | — |
| Kernel PCA | 17.9 | 19.3 | 10.2 | 7.1 | 6.6 | 4.8 | 3.2 |

PCA ends at 16, because there are only 16 depths. With all of them, it is the straight line in the 16 temperatures. This isn't enough, since the depth of a layer isn't a sum of temperatures. **Kernel PCA can give more numbers than there were at the start**, and each one is bent in another way. A straight line in 64 of them is only 3.2 m off.

Nobody needs this to find the layer, since one can read it off the profile. It only shows what the components know. And it isn't magic: a straight line in many kernel components is close to a kernel ridge ([page 5.1](#kern-dials)), with the number of components in the place of the ridge.

:::{dropdown} Code: the depth of the warm layer

Here with one fixed length of 10 °C, so the numbers for few components are not those of the table.

```python
depth = np.array(data["depth"])


def warm_layer(profiles):
    """The depth where the water is 20 °C, on a straight line between two depths."""
    out = [np.interp(-20, -np.minimum.accumulate(t), depth) for t in profiles]
    return np.where(profiles[:, 0] < 20, 0, out)


def line(Z, Z_new):
    """A straight line from the components to the depth of the warm layer."""
    P, P_new = (np.c_[np.ones(len(z)), np.asarray(z)] for z in (Z, Z_new))
    guess = P_new @ np.linalg.lstsq(P, warm_layer(old), rcond=None)[0]
    return round(float(np.sqrt(np.mean((guess - warm_layer(new)) ** 2))), 1)


print(line(old - mean, new - mean))  # 12.7, all 16 temperatures
pca = kl.KernelPCA(kl.RBF(lengthscale=10.0), 64).fit(jnp.asarray(old))
Z, Z_new = pca.embedding, pca.transform(jnp.asarray(new))
print([line(Z[:, :m], Z_new[:, :m]) for m in (1, 4, 16, 64)])
# [30.5, 17.0, 10.0, 3.2]
```
:::

(kern-bend-test)=
## Does it work?

| Question | Answer here |
|:--|:--|
| Do a few numbers describe a profile? | yes: 3.58 °C of spread, and 0.57 °C are left with two numbers |
| Does the kernel on the way back help? | yes, the error is a quarter smaller with two numbers, and fewer profiles can't be (12 % and not 30 %) |
| Does the kernel on the way in help to rebuild? | no, it is a tie at best |
| Does it help a straight line afterwards? | yes: 3.2 m instead of 12.7 m |

This is one place in the ocean, with a good spread of old data. In the literature, kernel PCA often removes noise better than PCA. But there the two halves usually come together, and one doesn't see which half did the work.

(kern-bend-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| PCA | $N D^2$ | $8 N D$ bytes |
| Kernel PCA, all eigenvectors | about $10 N^3$ | $8 N^2$ bytes |
| The way back, one solve for all depths | $\tfrac13 N^3 + 2 N^2 D$ | $8 N^2$ bytes |
| One new profile, in and back | $N (D + M)$ for the kernels, and $N (M + D)$ for the sums | — |

**Numbers check.** With $N = 770$, the matrix has $770^2 = 592{,}900$ numbers, so 4.7 MB. Its decomposition needs about $5 \times 10^9$ operations. PCA needs $770 \times 256 = 2 \times 10^5$, which is twenty thousand times less. ✓

All fits for this page took less than half a minute: 2 noises, 8 ways in, 6 numbers of components and 15 settings for each way back. For more than some ten thousand samples one doesn't need all eigenvectors: `KernelPCA` can take a random sketch (`eigen_solver="randomized"`), or features in the place of the kernel (`approx=...`).

(kern-bend-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-bend-a1), a few numbers | each input goes its own way | the error falls slowly with $M$ | keep more, or split the data into groups first |
| [A2](#kern-bend-a2), all shapes were seen | the climate changes, or a new place is added | rebuilt profiles that drift to the mean | look at the distance to the old coordinates before you believe it |
| [A3](#kern-bend-a3), one length | temperature and salinity in one row | the input with the large numbers decides everything | scale the inputs |
| The length is not too short | it is much shorter than the typical distance | each sample gets a component of its own, and arms like a star | take a longer one |

(kern-bend-which)=
## Which one to take

| You want | Take |
|:--|:--|
| few numbers, and patterns that one can draw as a map | PCA, the EOFs |
| few numbers, and a good profile back | PCA with a curved way back |
| inputs for a simple model afterwards | kernel PCA, with many components |
| to remove noise | PCA or kernel PCA with few components, and a curved way back. Choose the number on readings that you have hidden |
| coordinates of data with a complicated shape, and no way back | a graph of neighbours ([page 6.3](#kern-ch6)) |

A neural network with a narrow middle, an autoencoder, has the same two halves. It learns both at once, and it needs more data and more care.

(kern-bend-reference)=
## Words and symbols

{term}`Kernel PCA` is explained on [page 1.2](#kern-verbs-reference), and {term}`EOF` on [page 2.4](#kern-basis-reference). New here are:

:::{glossary}
Pre-image
: An input whose features are as close as possible to a given point in the space of the features. The way back from components to data.

Horseshoe effect
: If something moves or changes step by step, its first two principal components form a bent band, although only one thing changes.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$, $M$ | profiles, depths, components | — | — |
| $\mat{X}$, $\bar{\vect{x}}$ | the profiles, and their mean | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{D}$ | °C |
| $\tilde{\mat{X}}$ | the profiles without their mean | $\mathbb{R}^{N \times D}$ | °C |
| $\vect{v}$, $\lambda_j$ | a pattern of PCA, and an eigenvalue | $\mathbb{R}^{D}$, — | —, °C² for PCA |
| $k$, $\mat{K}$, $\tilde{\mat{K}}$ | the kernel, its matrix, and the centred matrix | —, $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times N}$ | — |
| $\mat{H}$, $\vect{1}$ | the matrix that centres, and a column of ones | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\vect{u}_j$ | an eigenvector of $\tilde{\mat{K}}$, of length one | $\mathbb{R}^{N}$ | — |
| $\mat{Z}$, $\vect{z}$ | the coordinates of all samples, and of one | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | °C for PCA |
| $\vect{x}_*$, $\tilde{\vect{k}}$ | a new profile, and its centred kernel with the old ones | $\mathbb{R}^{D}$, $\mathbb{R}^{N}$ | °C, — |
| $k_z$, $\mat{K}_z$, $\vect{k}_z$ | the kernel of the way back, its matrix, and its column for new coordinates | —, $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $c$ | the ridge of the way back | — | — |
| $\hat{\vect{x}}$ | the rebuilt profile | $\mathbb{R}^{D}$ | °C |
| $\ell$, $d$ | the length of the RBF, and the distance of two profiles | — | °C |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-moving-layer/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-moving-layer).

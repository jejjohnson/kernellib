---
title: "7.3 · A difference → anomalous change detection: which change is unusual?"
subtitle: "Kernel tutorials · groups and anomalies"
short_title: "7.3 Unusual changes"
description: "Two satellite images of La Palma, one before and one after the lava of 2021. In between, summer has turned into spring, so nearly every pixel has changed. Which changes are unusual? We plant changes in the image, and find 35 % of them with a difference, 63 % with a prediction, and 84 % with a kernel that learns to tell real pairs from shuffled ones. Then we look for the lava, and the order turns round: the plain difference wins, because the lava is a large change, and because it was among the pixels that we learned from."
label: "kern-change"
date: "2026-12-28"
keywords: ["kernel", "change detection", "anomalous change", "kernel ridge regression", "Sentinel-2", "La Palma", "volcano", "lava", "remote sensing", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

We have two satellite images of La Palma. Between them a volcano has covered a part of the island with lava, but the season has changed too, and with it nearly every pixel. We want the changes that are *unusual*, and not all changes. The idea is to look at the pair of values, before and after, and to ask how rare it is, given that each value alone is ordinary. We compare a plain difference, a prediction of one image from the other, a score for the pair, and a kernel ridge regression that learns to tell real pairs from shuffled ones. For changes that we plant ourselves, the last one is best (84 % found with 5 % false alarms, against 35 % for the difference). For the lava it is the worst of them (25 %), and the difference is the best (88 %). There are two reasons. The lava is a large change, which is just what a difference measures. And it is 5 % of the pixels that we learn from, so the other methods take it for a normal change.

+++

(kern-change-problem)=
## The problem

On [the last page](#kern-salt) we asked which *sample* is unusual. Now we have two images of the same place, and ask which *change* is unusual. This is called {term}`anomalous change detection`.

Between two images, everything changes: the season, the sun, the air, the sensor. We don't care about that. We look for the places that changed in another way than the rest.

### Running example: New lava on La Palma

From September to December 2021, a volcano erupted on La Palma, in the Canary Islands. Its lava ran down to the sea, over houses and banana fields [@carracedo2022palma]. We take two images of the satellite Sentinel-2, one from the August before and one from the April after. In August the west of the island is dry and brown. In April it is green, after the winter rain.

And there is one more difficulty. The new lava is black, but there is a lot of *old* lava on the island, from other eruptions, and it is black too. So a black pixel in April is nothing special.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Pixels of land without clouds | — | 99,829 | — |
| Size of a pixel | — | 40 | m |
| Bands: green, red, infrared, and two short infrared | $D$ | 5 | — |
| Pixels to learn from | $N$ | 1,000 | — |
| New lava on our map | — | 8.4 | km² |

::::{figure}
:label: fig-kern-change-views

:::{anywidget} figures/change.mjs
:css: figures/start.css

{
  "figure": "views",
  "alt": "Two images of the west of La Palma. In August 2021 the slopes are brown, and in April 2022 they are green. A black tongue of new lava runs from the middle of the island to the sea. Several older black fields are in both images"
}
:::

Short infrared, infrared and red, shown as red, green and blue. Plants are green in these colours, bare ground is brown, and lava is black.
::::

The outline of the new lava comes from five *other* images: a place that had plants in one of two earlier images, and has none in any of three later ones. Of these places we take the largest piece that hangs together. It misses the new land in the sea, some edges, and places that were already bare.

:::{dropdown} Code: the pairs

The figures of this page carry some pairs of pixels with them: real ones to learn from, others to choose the settings, and a test with real pairs and with changes that we have planted. All of them are far from the lava. Each row has five bands before and five bands after, as the root of the reflectance.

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
page = urllib.request.urlopen(HOME + "figures/change.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])


def pairs(name):
    q = np.frombuffer(base64.b64decode(data["pairs"][name]), np.int16)
    return q.reshape(-1, 10) / 1e4


learn, held, rest, planted = (pairs(k) for k in ("learn", "held", "rest", "planted"))
print(learn.shape, held.shape, rest.shape, planted.shape)
# (1000, 10) (1000, 10) (2000, 10) (1000, 10)


def found(score):
    """The share of planted changes above the level that 5 % of the real pairs reach."""
    return round(float((score(planted) > np.quantile(score(rest), 0.95)).mean()), 3)


def distance(E):
    """The squared distance to the mean, in standard deviations."""
    mean, P = E.mean(0), np.linalg.inv(np.cov(E.T))
    return lambda new: (((new - mean) @ P) * (new - mean)).sum(1)
```
:::

(kern-change-idea)=
## The idea

**ELI5: a class photo.** You compare two photos of a school class, from first and from last year. Everybody has grown, so "who is taller than before?" is a useless question. But there is a small child who is now the tallest, and a tall one who hasn't grown at all. Neither of them looks strange in the new photo. There are always tall and short children. Strange is only *the pair*: small before, and tall now.

To see this, you need to know how children usually grow. You learn it from the class itself. And here is the trap: if half of the class had grown like this, you would call it normal.

:::{prf:algorithm} Real or shuffled
**Input:** pairs $(\vect{x}_n, \vect{y}_n)$ of pixels, before and after, and a kernel.

1. Take the $N$ real pairs, and give them the label $-1$.
2. Shuffle the after values, so that each before gets the after of another pixel. These are $N$ false pairs, with the label $+1$.
3. Fit a kernel ridge regression to the labels, as in [page 5.1](#kern-dials).

**Output:** the prediction for each pair of the image. The larger, the more it looks like a shuffled pair, and the more unusual is the change.
:::

(kern-change-model)=
## What we assume

:::{prf:assumption} The two images fit on each other
:label: kern-change-a1
:enumerator: A1

A pixel shows the same place in both images.
:::

:::{prf:assumption} Most changes are shared
:label: kern-change-a2
:enumerator: A2

Unusual changes are rare among the pixels that we learn from.
:::

:::{aside}
**A2 breaks here**, and it decides the page. The lava is 5 % of the pixels. See [the lava](#kern-change-lava).
:::

:::{prf:assumption} We only look at the colours
:label: kern-change-a3
:enumerator: A3

Where a pixel is, and what its neighbours do, isn't used.
:::

(kern-change-step-1)=
### Step 1: A truth that we plant

To compare methods, we need changes that we know. So we plant some: we take 1,000 pixels far from the lava, and swap their after values among each other. Each value is real, and the values of the image as a whole stay exactly the same. **Only the pairs are wrong.**

::::{figure}
:label: fig-kern-change-pairs

:::{anywidget} figures/change.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "The vegetation index after against the one before. Real pairs form a wide band from the lower left to the upper right. Planted changes fill the whole square, but along each axis both have the same distribution"
}
:::

Each dot is one pixel, and we only show one number for each image: a vegetation index, which is large for green plants.
::::

You see at once why one image is not enough. If we look for unusual values in the April image alone, we find 5 % of the planted changes with 5 % false alarms. This is guessing. (All numbers are means of ten draws, and we test on 10,000 real pixels that we haven't learned from.)

You also see that nobody can find all of them. Many planted changes lie in the band by chance.

(kern-change-step-2)=
### Step 2: The difference

Bring each band to mean zero and standard deviation one, in each image. This already takes out a shared shift and a shared stretch. Then take the difference:

$$
d(\vect{x}, \vect{y}) = {\Vert \vect{y} - \vect{x} \Vert}^2
$$ (kern-change-eq-difference)

This finds 35 %. The difference only asks *how much* a pixel has changed. It doesn't know that a brown slope usually turns green, and that a dark field usually stays as it is.

(kern-change-step-3)=
### Step 3: Predict one image from the other

Now we learn the usual change. Predict the after of each pixel from its before, and look at the error $\vect{e} = \vect{y} - \hat{\vect{y}}(\vect{x})$. The errors have a covariance $\mat{\Sigma}_e$, because the bands move together, so we measure them in its standard deviations:

$$
p(\vect{x}, \vect{y}) = \vect{e}^\top \mat{\Sigma}_e^{-1} \vect{e}
$$ (kern-change-eq-prediction)

With a straight line for $\hat{\vect{y}}$, we find 63 %, and with a kernel ridge regression 69 %. So the usual change is a little bent, but not much.

One thing is unpleasant. We could also predict the before from the after. For the line and the planted changes, this gives 62 %, so there it hardly matters. But for the lava, which we come to [below](#kern-change-lava), one direction finds 50 % and the other 32 %. Nothing tells you beforehand which one to take.

(kern-change-step-4)=
### Step 4: Score the pair

So treat both images in the same way. A change is unusual if the pair is rare, *compared with what we expect from the two values alone*:

$$
a(\vect{x}, \vect{y}) = \log \frac{p(\vect{x}) \, p(\vect{y})}{p(\vect{x}, \vect{y})}
$$ (kern-change-eq-ratio)

If all three are normal distributions, each logarithm is a squared distance to the mean, as in the ellipse of [page 7.2](#kern-salt-step-1). Up to constants, the score is $d(\vect{x}, \vect{y})^2 - d(\vect{x})^2 - d(\vect{y})^2$. This finds **74 %**, and it needs three covariances and no kernel.

The kernel version puts the unexplained part $\xi$ of [page 7.2](#kern-salt-eq-unexplained) in place of the distances [@longbotham2014kernel; @padronhidalgo2019kernel]:

$$
a(\vect{x}, \vect{y}) = \xi(\vect{x}, \vect{y}) - \xi(\vect{x}) - \xi(\vect{y}),
\qquad
k\big((\vect{x}, \vect{y}), (\vect{x}', \vect{y}')\big) = k(\vect{x}, \vect{x}') \, k(\vect{y}, \vect{y}')
$$ (kern-change-eq-pair)

It also finds 74 %. In seven of ten draws the best length is the longest one that we tried, 24 standard deviations. With such a length, an RBF is nearly a polynomial of a low degree, and the score behaves like the one of the normal distributions. **So this kernel gives us nothing new here.**

(kern-change-step-5)=
### Step 5: Real or shuffled?

We can also learn the ratio in [](#kern-change-eq-ratio) directly. Shuffled pairs have the distribution $p(\vect{x}) \, p(\vect{y})$, and real ones have $p(\vect{x}, \vect{y})$. So fit a function to the labels $+1$ (shuffled) and $-1$ (real) with the squared error [@theiler2007resampling; @steinwart2010svm]. With equally many of both, the best function is

$$
f(\vect{x}, \vect{y}) = \frac{p(\vect{x}) \, p(\vect{y}) - p(\vect{x}, \vect{y})}{p(\vect{x}) \, p(\vect{y}) + p(\vect{x}, \vect{y})}
$$ (kern-change-eq-label)

This is a number between $-1$ and $1$, and it grows with the ratio. So it puts the pairs in exactly the same order as [](#kern-change-eq-ratio), but we never had to estimate a density. And we know how to fit it: it is the kernel ridge regression of [page 5.1](#kern-dials).

It finds **84 %**, in every draw more than the scores above.

Before the fit, we bring the ten numbers of a pair to the same scale. The bands are strongly correlated, so it isn't enough to divide each by its standard deviation. We go to their principal components, and divide these. Otherwise the kernel hardly sees the small differences between bands.

:::{dropdown} Code: a line, the pair, and real or shuffled

```python
N, D = len(learn), 5
x, y = learn[:, :D], learn[:, D:]

# the error of a straight line
P = lambda x: np.c_[x, np.ones(len(x))]
W = np.linalg.lstsq(P(x), y, rcond=None)[0]
error = lambda z: z[:, D:] - P(z[:, :D]) @ W
size = distance(error(learn))
print("line", found(lambda z: size(error(z))))  # 0.673

# the pair, with normal distributions
both, one, two = distance(learn), distance(x), distance(y)
print("pair", found(lambda z: both(z) - one(z[:, :D]) - two(z[:, D:])))  # 0.763

# real or shuffled
mean, sd = learn.mean(0), learn.std(0)
e, V = np.linalg.eigh(np.cov(((learn - mean) / sd).T))
scaled = lambda z: jnp.asarray(((z - mean) / sd) @ V / np.sqrt(e + 0.02))
shuffle = lambda z: np.c_[z[:, :D], np.roll(z[:, D:], len(z) // 2, axis=0)]
Z = scaled(np.r_[learn, shuffle(learn)])
label = jnp.r_[-jnp.ones(N), jnp.ones(N)]


def fit(length, ridge):
    model = kl.KRR(kl.RBF(lengthscale=length), regularization=ridge / (2 * N))
    model = model.fit(Z, label)
    return lambda z: np.asarray(model.predict(scaled(z)))


print("real or shuffled", found(fit(1.5, 1.0)))  # 0.837
```
:::

(kern-change-step-6)=
### Step 6: Choose the settings without a known change

On [page 7.2](#kern-salt-step-3) we had no bad samples to choose the length. Here we can make some, and this doesn't cost anything: take 1,000 other pixels, shuffle them, and see which length and ridge tell the real pairs from the shuffled ones best. We do this for all three kernel methods. No known change is needed, and the planted ones of the test are never used.

:::{dropdown} Code: the settings

```python
def ranked(score):
    """The chance that a shuffled pair gets a higher score than a real one."""
    a, b = score(shuffle(held)), score(held)
    return round(float((a[:, None] > b).mean()), 3)


for length in (0.75, 1.5, 3.0, 6.0):
    print(length, [ranked(fit(length, ridge)) for ridge in (0.01, 0.1, 1.0)])
# 0.75 [0.94, 0.943, 0.947]
# 1.5 [0.936, 0.96, 0.964]
# 3.0 [0.959, 0.963, 0.954]
# 6.0 [0.953, 0.946, 0.933]
```
:::

(kern-change-test)=
## Does it work?

::::{figure}
:label: fig-kern-change-found

:::{anywidget} figures/change.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "The share of changes found by seven scores. For planted changes, real or shuffled is best with 84 percent and the difference finds 35. For the lava, the difference finds 88 percent and real or shuffled 25"
}
:::

Ten draws for the planted changes and for the lava, and five for the lava without the lava in the learning samples.
::::

| Found with 5 % false alarms | Planted changes | The lava | The lava, learned from pixels without it |
|:--|--:|--:|--:|
| After alone | 5 % | 2 % | 14 % |
| Difference | 35 % | **88 %** | **93 %** |
| Prediction, line | 63 % | 50 % | 86 % |
| Prediction, kernel | 69 % | 42 % | 80 % |
| Pair, normal | 74 % | 65 % | 85 % |
| Pair, kernel | 74 % | 35 % | 76 % |
| Real or shuffled, kernel | **84 %** | 25 % | 49 % |

**For planted changes, the kernel is worth it.** It finds more, and with 1 % false alarms the gap is larger: 64 % against 49 % for the pair with normal distributions. More pixels help it further. With 300 it finds 78 %, with 3,000 it finds 90 %. The normal pair goes only from 74 to 77 %, because its three covariances are known well enough from a few hundred pixels. (These are means of three draws.)

But be careful. We planted the changes by swapping, and this is also how the method makes its false pairs. So it was trained for exactly this test.

(kern-change-lava)=
### The lava

For the lava, everything is the other way round.

::::{figure}
:label: fig-kern-change-flagged

:::{anywidget} figures/change.mjs
:css: figures/start.css

{
  "figure": "flagged",
  "alt": "The April image with the flagged pixels in yellow and the outline of the new lava in white. The difference fills the outline nearly completely. Real or shuffled flags few pixels inside it and many small places elsewhere"
}
:::

What each score flags on the whole scene, for one draw.
::::

**Why?** There are two reasons, and the last column of the table separates them.

**First, the lava is among the pixels that we learn from.** We draw them from the whole scene, and 5 % of them are lava. So among 1,000 real pairs, about 55 say "plants before, black after". The methods learn: *this happens*. It isn't unusual any more. It is the same as in the class photo. If we learn only from pixels without lava, the predictions and the pair scores get much better: the line goes from 50 to 86 %. The difference hardly changes, because it learns only a mean and a standard deviation for each band.

**Second, the lava is a *large* change**, from plants to black rock. The difference asks for just this, and so it wins in the last column too. Real or shuffled asks another question, and even without lava in its samples it finds only 49 %. Look at its answers, in one draw: the middle one is $-0.68$ for real pairs and $+0.62$ for shuffled ones, but $0.06$ for the lava. So it can't tell. An RBF goes back to zero where it has few samples of either kind, and there is little lava-like among them. If you look for something large, take a score that grows with the size of the change.

**What would one do in real life?** Often one knows roughly when and where nothing happened. Learn from there: another part of the island, or two images from the year before. If you don't know, take a stiff method first, look at what it flags, take this out, and learn again. We haven't tested this second way here.

(kern-change-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Difference, line, normal pair | $N D^2$ | $8 N D$ bytes |
| Kernel prediction | $N^3 / 3$ | $8 N^2$ bytes |
| Kernel pair | three times $N^3 / 3$, and three times $2 N^2$ for each pixel | three times $8 N^2$ bytes |
| Real or shuffled | $(2N)^3 / 3$, so 8 times as much | $32 N^2$ bytes |
| … for each pixel of the image | $4 N D$ | — |

**Numbers check.** With $N = 1{,}000$, the table of 2,000 pairs needs $8 \times 2{,}000^2 = 32$ MB, and the solve about $3 \times 10^9$ operations, which is far below a second ✓. For all pixels of the image at once, the table would be $8 \times 100{,}000 \times 2{,}000 = 1.6$ GB. So go through the image in pieces.

One fit with its prediction for 2,000 pixels takes 0.03 s (kernel prediction), 0.23 s (kernel pair) and 0.13 s (real or shuffled). All fits for this page together took a little over three minutes. Most of it went into trying 15 settings for each kernel in each draw.

(kern-change-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-change-a1), the images fit | one is shifted by a pixel | edges of fields and roads are flagged | align them, or use larger pixels, as we do |
| [A2](#kern-change-a2), rare | the change covers a good part of the image | it isn't flagged | learn from another place or time |
| [A3](#kern-change-a3), colours only | unusual pixels are single dots | noise all over the map | average the score over neighbours |
| … | clouds, shadows | they are flagged, and rightly so | mask them before |

(kern-change-which)=
## Which one to take

| You look for | Take |
|:--|:--|
| a large change, whatever it is | the difference |
| unusual changes, and you want something simple | the pair with normal distributions |
| ordinary values in unusual pairs, and you have pixels where nothing happened | real or shuffled (shown here only for changes that we planted) |
| the size of the change in a unit, such as °C | a prediction, and its error |

**The chapter in one table.** All three pages work without labels, and in all three the main question was what we learn from.

| Page | Question | What won | What to remember |
|:--|:--|:--|:--|
| [7.1](#kern-groups) | who belongs together? | a graph of neighbours | groups can be long and bent |
| [7.2](#kern-salt) | who belongs to nobody? | a boundary, by a little | an error that looks normal can't be seen |
| 7.3 | which change is unusual? | real or shuffled, or the plain difference | what is in your learning samples is normal |

**Next.** In [chapter 8](#kern-ch8), we use the same trick with shuffled pairs for another question: are two variables related at all?

(kern-change-reference)=
## Words and symbols

New here are:

:::{glossary}
Anomalous change detection
: Find the places that changed in another way than the rest, between two images of the same scene.

Shuffled pairs
: Pairs in which each value comes from another sample. Each value alone is ordinary, and the link between them is gone.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | pixels to learn from, bands | — | — |
| $\vect{x}$, $\vect{y}$ | a pixel before and after | $\mathbb{R}^{D}$ | — (scaled) |
| $d$ | the difference, or a distance to a mean in standard deviations | — | — |
| $\hat{\vect{y}}$, $\vect{e}$, $\mat{\Sigma}_e$ | the prediction, its error, and the covariance of the errors | $\mathbb{R}^{D}$, $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | — |
| $p(\vect{x})$, $p(\vect{y})$, $p(\vect{x}, \vect{y})$ | the densities of a value alone, and of a pair | — | — |
| $a$, $\xi$ | the score of a pair, and the part that the data don't explain | — | — |
| $f$ | the regression on real and shuffled pairs | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-new-lava/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-new-lava).

---
title: "7.2 · A boundary → anomaly detection: what looks unusual?"
subtitle: "Kernel tutorials · groups and anomalies"
short_title: "7.2 Anomalies"
description: "Robots in the sea send salinities, and some of their sensors are broken. We only know what good samples look like. An ellipse around them finds 19 % of the broken ones, a density 32 %, and a boundary made with a kernel 38 %, always with 5 % false alarms. We show how the boundary works, how to choose it without a single bad sample, and why it misses more than half of the bad samples."
label: "kern-salt"
date: "2026-12-28"
keywords: ["kernel", "anomaly detection", "one-class", "support vector", "density", "Mahalanobis", "quality control", "salinity", "Argo", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
---

+++ {"part": "abstract"}

Argo floats measure salinity and temperature, and some of their salinity sensors break. Experts find these samples, but often much later. Can we flag them when they arrive? We learn only from good samples, because nobody can list all the ways in which a sensor breaks. The one-class model draws a boundary around the good samples. We choose how many of them may lie outside, and the kernel gives the boundary its shape. If we accept 5 % false alarms, it finds 38 % of the rejected samples in the North Pacific. A density finds 32 %, an ellipse 19 %. But the share of good samples outside doesn't come out as planned on new floats: 10 % instead of 5 %. And more than half of the rejected samples look normal, so the boundary misses them.

+++

(kern-salt-problem)=
## The problem

On [the last page](#kern-groups) we asked which samples belong together. Now we ask which sample belongs to nobody. This is called {term}`anomaly detection`.

You could say: this is a classifier for good and bad, as on [page 5.3](#kern-sky). But a classifier needs examples of both. Bad samples are few, and tomorrow's sensor may break in a new way. So we use **only good samples**, and flag what doesn't look like them.

### Running example: Salinities from broken sensors

An Argo float drifts in the sea for years, and nobody ever sees it again. Its salinity sensor can drift too, or break. A year or so later an expert compares its data with other measurements nearby. If the sensor is a little off, the expert corrects the salinity. If it can't be saved, the expert rejects it [@wong2020argo]. We take the salinities as the floats sent them, and this verdict as the truth: *rejected* means beyond repair, and *good* includes values that needed a correction.

We learn from floats of 2012 to 2015, and test on other floats, of 2017 to 2021. A method sees only two numbers, the salinity and the temperature. It never sees a rejected sample. (We only use samples whose pressure and temperature the expert has accepted. So we test for broken salinity sensors, and not for everything that can go wrong.)

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Good samples to learn from, in each draw | $N$ | 1,000 | — |
| Inputs: salinity and temperature | $D$ | 2 | —, °C |
| Share of them that may lie outside | $\nu$ | 5 | % |
| Length of the RBF, in standard deviations | $\ell$ | 0.4 | — |
| Test samples of new floats, good and rejected | — | 11,500 and 1,460 | — |
| Area: North Pacific, 15 to 50° N | — | 100 to 1,500 | dbar |

::::{figure}
:label: fig-kern-salt-samples

:::{anywidget} figures/salt.mjs
:css: figures/start.css

{
  "figure": "samples",
  "alt": "Temperature against salinity. The good samples form a bent band. The rejected ones are partly in the same band, and partly to its right, where cold water is much too salty"
}
:::

We learn from the good samples of early floats. Then look at the new floats, good and rejected.
::::

Some rejected samples form an arm at the lower right: cold water that is much too salty. But many others lie in the band with the good ones.

We repeat everything ten times, each time with another random half of the floats, and give the mean. All samples of a float are on the same side: either we learn from it, or we test on it.

:::{dropdown} Code: the samples

The figures of this page carry the samples with them: 500 good ones to learn from, and 1,500 good and 1,358 rejected ones of new floats, from one draw. So the numbers here differ a little from the ones in the text.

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
page = urllib.request.urlopen(HOME + "figures/salt.mjs", timeout=60).read().decode()
data = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])
read = lambda s: np.frombuffer(base64.b64decode(s), np.int16) / 1000


def samples(name):
    """Salinity and temperature, in standard deviations of the good samples."""
    X = np.c_[34 + read(data["pairs"][name]["salt"]), read(data["pairs"][name]["warm"])]
    return (X - np.array(data["mean"])) / np.array(data["sd"])


Z, good, bad = samples("learn"), samples("good"), samples("bad")
print(Z.shape, good.shape, bad.shape)  # (500, 2) (1500, 2) (1358, 2)
```
:::

(kern-salt-idea)=
## The idea

**ELI5: a fence around the sheep.** You want to notice when a strange animal comes to your farm. You don't know what it will be: a wolf, a camel, a robot. But you know where your sheep stand. So you put a fence around them, as tight as you can, and you accept that a few sheep that always run away stay outside. Whatever appears outside the fence, you go and look.

A round fence is simple, but it also encloses a lot of empty field. A fence that bends with the herd is better. And if it bends too much, each sheep gets its own small fence, and a new sheep is always outside.

:::{prf:algorithm} One-class model
**Input:** $N$ good samples, a kernel, the share $\nu$ that may lie outside.

1. Compute the kernel matrix $\mat{K}$ of the good samples.
2. Find weights $\gvect{\alpha}$ with the smallest $\frac{1}{2} \gvect{\alpha}^\top \mat{K} \gvect{\alpha}$, where $0 \le \alpha_n \le \frac{1}{\nu N}$ and $\sum_n \alpha_n = 1$.
3. Take the threshold $\rho$: the value of $f(\vect{x}) = \sum_n \alpha_n k(\vect{x}_n, \vect{x})$ at the samples whose weight is between the two limits.

**Output:** flag a new sample if $f(\vect{x}) < \rho$.
:::

(kern-salt-model)=
## What we assume

:::{prf:assumption} The samples that we learn from are good
:label: kern-salt-a1
:enumerator: A1

Or nearly all of them. See [step 5](#kern-salt-step-5).
:::

:::{prf:assumption} Good samples stay as they were
:label: kern-salt-a2
:enumerator: A2

New good samples come from the same distribution as the old ones.
:::

:::{aside}
**A2 breaks a little here**: more good samples of the new floats are outside than of the early ones. See [step 3](#kern-salt-step-3).
:::

:::{prf:assumption} Bad means unusual
:label: kern-salt-a3
:enumerator: A3

A bad sample lies where good samples are rare.
:::

:::{aside}
**A3 is only half true.** More than half of the rejected samples lie among the good ones. See [the test](#kern-salt-test).
:::

(kern-salt-step-1)=
### Step 1: The simplest fence is an ellipse

The classic rule uses the mean $\bar{\vect{x}}$ and the covariance $\mat{\Sigma}$ of the good samples, and measures the distance to the mean in standard deviations, in each direction:

$$
d(\vect{x})^2 = (\vect{x} - \bar{\vect{x}})^\top \mat{\Sigma}^{-1} (\vect{x} - \bar{\vect{x}})
$$ (kern-salt-eq-ellipse)

All points with the same $d$ form an ellipse. This would be right if the samples had a normal distribution. But here they are a bent band. A large part of the ellipse is empty, and it is just there that the salty samples of broken sensors go. In our test the ellipse finds 19 % of the rejected samples. This is even less than looking at the salinity alone (23 %).

(kern-salt-step-2)=
### Step 2: A fence that bends

We go to the features $\gvect{\phi}(\vect{x})$ of an RBF. There, all samples have length one, because $k(\vect{x}, \vect{x}) = 1$, and the angle between any two is at most 90°, because $k$ is never negative. So they all sit on one side of the origin, and we can put a plane between them and the origin. We want this plane as far from the origin as possible, and let a few samples fall behind it [@scholkopf2001support]:

$$
\min_{\vect{w}, \rho, \vect{s}} \;
\frac{1}{2} {\Vert \vect{w} \Vert}^2 - \rho + \frac{1}{\nu N} \sum_{n=1}^{N} s_n
\quad \text{subject to} \quad
\vect{w}^\top \gvect{\phi}(\vect{x}_n) \ge \rho - s_n, \quad s_n \ge 0
$$ (kern-salt-eq-primal)

Here $s_n$ says how far sample $n$ is behind the plane. Each such sample costs something, and $\nu$ sets the price. As in all our methods, the best $\vect{w}$ is a sum of the features of the samples, $\vect{w} = \sum_n \alpha_n \gvect{\phi}(\vect{x}_n)$. This leaves a problem for $\gvect{\alpha}$ alone:

$$
\min_{\gvect{\alpha}} \; \frac{1}{2} \gvect{\alpha}^\top \mat{K} \gvect{\alpha}
\quad \text{subject to} \quad
0 \le \alpha_n \le \frac{1}{\nu N}, \quad \sum_{n=1}^{N} \alpha_n = 1
$$ (kern-salt-eq-dual)

**The weights say where a sample is.**

| Weight | The sample is |
|:--|:--|
| $\alpha_n = 0$ | inside. We can forget it |
| $0 < \alpha_n < \frac{1}{\nu N}$ | exactly on the boundary |
| $\alpha_n = \frac{1}{\nu N}$ | outside (or just on the boundary) |

The samples with a weight are again called {term}`support vectors <Support vectors>`, as on [page 5.3](#kern-sky). The table also explains what $\nu$ does. All weights sum to one and none is larger than $\frac{1}{\nu N}$. So at most $\nu N$ samples can have the full weight, and at least $\nu N$ samples must have some weight:

$$
\text{share outside} \;\le\; \nu \;\le\; \text{share with } \alpha_n > 0
$$ (kern-salt-eq-nu)

::::{figure}
:label: fig-kern-salt-fence

:::{anywidget} figures/salt.mjs
:css: figures/start.css

{
  "figure": "fence",
  "alt": "The good samples with the region outside the boundary in colour, and sliders for the length and the planned share outside. At length 0.05 the inside falls into many small islands. At 0.4 it follows the band. At 2.5 it is one wide blob"
}
:::

The model is solved here in your browser, for 500 samples. Make the length very short, and then very long. Circles are the samples with a weight.
::::

:::{dropdown} Code: the one-class model

The problem has a well-known simple solver. In each step it takes two samples, and moves weight from one to the other. We take the pair that is furthest from the rules of the table above.

```python
def one_class(K, nu):
    """The weights and the threshold."""
    N = len(K)
    top = 1 / (nu * N)
    a = np.minimum(top, np.maximum(0, 1 - top * np.arange(N)))
    f = K @ a
    while True:
        i = np.where(a < top - 1e-12, f, np.inf).argmin()  # should get more
        j = np.where(a > 0, f, -np.inf).argmax()  # should get less
        if f[j] - f[i] < 1e-6:
            break
        step = min((f[j] - f[i]) / (K[i, i] + K[j, j] - 2 * K[i, j]), top - a[i], a[j])
        a[i], a[j] = a[i] + step, a[j] - step
        f = f + step * (K[:, i] - K[:, j])
    edge = (a > 1e-12) & (a < top - 1e-12)
    return a, f[edge].mean()


kernel = kl.RBF(lengthscale=0.4)
K = np.asarray(kernel(jnp.asarray(Z), jnp.asarray(Z)))
to_old = lambda X: np.asarray(kernel(jnp.asarray(X), jnp.asarray(Z)))
for nu in (0.05, 0.1, 0.2):
    a, rho = one_class(K, nu)
    print(
        nu,
        [
            round(float(v), 3)
            for v in (
                (K @ a < rho - 1e-5).mean(),
                (a > 1e-12).mean(),
                (to_old(good) @ a < rho).mean(),
                (to_old(bad) @ a < rho).mean(),
            )
        ],
    )
# 0.05 [0.002, 0.106, 0.107, 0.413]
# 0.1 [0.072, 0.14, 0.155, 0.448]
# 0.2 [0.17, 0.234, 0.271, 0.491]
```

The four numbers: the share outside of the samples that we learned from, the share with a weight, and the shares outside of good and of rejected samples of new floats.
:::

(kern-salt-step-3)=
### Step 3: Choose the length without a bad sample

On the pages before, we chose the length by the error on samples that we had left out. Here we have no bad samples, so we can't count how many we find. But we can check one thing: **do good samples that the model hasn't seen stay inside?** We take the good samples of the other half of the early floats, plan 5 % outside, and look:

| Length $\ell$ | 0.05 | 0.1 | 0.2 | **0.4** | 0.8 | 1.6 |
|:--|--:|--:|--:|--:|--:|--:|
| Good samples of other early floats that are outside | 58 % | 35 % | 18 % | **9 %** | 6 % | 6 % |

With a short length, the fence goes around each sample, and other good ones are outside. With a long one, it is a wide blob: it keeps its promise, but it also encloses empty field. So we take **the shortest length that nearly keeps the promise**. Our rule is: at most twice the planned share. This gives 0.4 in eight of ten draws, and 0.8 in two. The factor of two is our choice, not a law.

**On other floats, the promise is broken anyway.** This is with the length that we have chosen:

| Planned share outside $\nu$ | 1 % | 2 % | 5 % | 10 % | 20 % |
|:--|--:|--:|--:|--:|--:|
| The samples that we learned from | 0 % | 0 % | 3 % | 8 % | 19 % |
| Other early floats, good samples | 7 % | 7 % | 8 % | 13 % | 21 % |
| New floats, good samples | 8 % | 8 % | 10 % | 16 % | 25 % |

The statement [](#kern-salt-eq-nu) holds for the samples that we learned from, and only for them. A smaller $\nu$ doesn't help below 5 %: about 7 % of the good samples of other floats stay outside, whatever we plan. Most of the gap is already there for floats of the same years. The new years add only about two points. So 1,000 samples from half of the floats simply don't show all that is good. If you need a certain share of false alarms, don't trust $\nu$. Set the threshold with good samples that the model hasn't seen, and check it again from time to time.

(kern-salt-step-4)=
### Step 4: Boundary or density?

There is another way to say "unusual": the density of good samples is low there. Put a bell on each sample and take the average [@parzen1962]:

$$
p(\vect{x}) = \frac{1}{N} \sum_{n=1}^{N} \frac{k(\vect{x}_n, \vect{x})}{2 \pi \ell^2}
$$ (kern-salt-eq-density)

This is the same sum as in the one-class model, only that **every sample has the same weight**. In fact, with $\nu = 1$ the weights can't be anything else than $\frac{1}{N}$, and the two give the same score. (The threshold must then come from somewhere else, because no sample is between the limits.)

What is the difference then? Most samples come from cold, deep water, and few from warm water. A density says that warm water is unusual, because we have seen less of it. The boundary doesn't care how many samples are at a place, only whether there are some. It takes the weight away from the crowd, and puts it at the edge.

And there is a third way, from [page 5.2](#kern-bars): how much of the sample can the others not explain?

$$
\xi(\vect{x}) = k(\vect{x}, \vect{x}) - \vect{k}_{\vect{x}}^\top {(\mat{K} + \lambda \mat{I})}^{-1} \vect{k}_{\vect{x}}
$$ (kern-salt-eq-unexplained)

This is the variance of a Gaussian process. It is large where there are no samples, and it needs only one solve. We need it again on the next page.

::::{figure}
:label: fig-kern-salt-rules

:::{anywidget} figures/salt.mjs
:css: figures/start.css

{
  "figure": "rules",
  "alt": "The new samples, good and rejected, and the region that each of four rules flags. The ellipse encloses the salty arm at the lower right. The one-class boundary follows the band and leaves the arm outside"
}
:::

One draw. Each threshold is set such that 5 % of the good samples of new floats are flagged. In real life you can't do this, but it makes the rules comparable.
::::

:::{dropdown} Code: four rules, with 5 % false alarms

```python
def found(score):
    """The share of rejected samples above the level that 5 % of the good ones reach."""
    return round(float((score(bad) > np.quantile(score(good), 0.95)).mean()), 3)


def log_density(X, length):
    k = kl.RBF(lengthscale=length)(jnp.asarray(X), jnp.asarray(Z))
    return np.log(np.asarray(k).mean(1) + 1e-300)


a, rho = one_class(K, 0.05)
P = np.linalg.inv(np.cov(Z.T))
R = np.linalg.inv(K + 0.01 * np.eye(len(K)))
print("salinity", found(lambda X: abs(X[:, 0])))  # 0.214
print("ellipse", found(lambda X: ((X @ P) * X).sum(1)))  # 0.198
print("density", found(lambda X: -log_density(X, 0.1)))  # 0.314
print("one-class", found(lambda X: rho - to_old(X) @ a))  # 0.36
print("unexplained", found(lambda X: 1 - ((to_old(X) @ R) * to_old(X)).sum(1)))  # 0.351
```
:::

(kern-salt-step-5)=
### Step 5: What if some of the good ones are bad?

[A1](#kern-salt-a1) says that we learn from good samples. In real life nobody has checked all of them. So we replace some of the 1,000 samples by rejected ones, and look what happens (three draws, 5 % false alarms). This is still kinder than real life, because the samples that choose the length stay clean:

| Bad samples among those that we learn from | none | 2 % | 5 % | 10 % |
|:--|--:|--:|--:|--:|
| One-class, found | 40 % | 40 % | 40 % | 36 % |
| Density, found | 34 % | 34 % | 34 % | 32 % |
| Ellipse, found | 18 % | 18 % | 18 % | 13 % |

Up to 5 % you hardly see it, and at 10 % it gets worse. The fence is allowed to leave some samples outside, and the bad ones are good candidates for this. But we would expect trouble if many bad samples lie together: then they look like a cloud of good ones.

(kern-salt-test)=
## Does it work?

| Rejected samples found | 1 % false alarms | 5 % false alarms | Worst to best draw, at 5 % |
|:--|--:|--:|--:|
| Salinity alone | 11 % | 23 % | 21 to 28 % |
| Ellipse | 10 % | 19 % | 15 to 22 % |
| Density, length by likelihood (0.1 or 0.2) | 24 % | 32 % | 27 to 43 % |
| Unexplained part, length 0.4 (set by hand) | 23 % | 37 % | 33 to 44 % |
| **One-class, length from [step 3](#kern-salt-step-3)** | **25 %** | **38 %** | **27 to 46 %** |

At 5 %, the one-class model is better than the density, the ellipse and the salinity in each of the ten draws. The unexplained part is about as good (better in three draws of ten), but its length was the best of six on the test samples.

**A part of this is the length, and not the method.** With a length of 0.05, the density finds 37 %, nearly as much as the boundary. But the likelihood of good samples doesn't choose this length, and we would not have known. The boundary is less sensitive: between lengths of 0.05 and 0.4 it finds 37 to 39 %.

::::{figure}
:label: fig-kern-salt-curve

:::{anywidget} figures/salt.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The share of rejected samples found against the share of good samples flagged by mistake, for four rules in two oceans. The one-class curve is highest, but it reaches only 58 percent at 30 percent false alarms in the Pacific"
}
:::

If you accept more false alarms, you find more. Mean of ten draws.
::::

**The North Atlantic says the same, less clearly.** There, one-class finds 44 % at 5 % false alarms, the ellipse 41 %, the density 40 %, and the salinity alone 32 %. The rules for the settings are the same as in the Pacific.

**Why not more?** With its own threshold, the boundary misses 56 % of the rejected samples. Even with 30 % false alarms, we find only 58 %. The other rejected samples have an ordinary pair of salinity and temperature. An expert has more to go on: the place, the years before, the ships and floats nearby. If a sensor is off by a little, its pair moves to another place *in* the band. No boundary, however well it bends, can see this. It would need more inputs.

- **Depth.** In the Pacific we find 46 % below 1,000 dbar, and only 33 to 35 % above. In the Atlantic it is 49 % below 1,000 dbar, 36 % in the middle, and 48 % above 500 dbar.
- **Whole profiles.** We can also flag a profile by the middle score of its samples. In the Pacific this gives 39 %, for the ellipse too, so the boundary gains nothing. In the Atlantic it goes from 44 to 54 %.

(kern-salt-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Ellipse | $N D^2$ | $8 D^2$ bytes |
| Density | nothing to learn, $N D$ for each new sample | $8 N D$ bytes |
| One-class | $N^2$ for $\mat{K}$, then $N$ for each step of the solver | $8 N^2$ bytes |
| One-class, a new sample | $D$ for each sample with a weight | $8 D$ bytes for each of them |

**Numbers check.** With its own threshold and $\nu = 5$ %, the model flags 10 % of 11,500 good samples and 44 % of 1,460 rejected ones. These are 1,190 and 640 samples. So of the flagged samples, only about one in three was really rejected ✓. This is typical if bad samples are few: an alarm is a reason to look, not a verdict.

One fit takes 0.02 s with 300 samples, about 0.2 s with 1,000 and 0.9 s with 3,000. All fits for this page together took two and a half minutes. For very many samples, take some thousand of them at random: more would only help at the places that are still empty.

(kern-salt-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-salt-a1), good samples | many bad ones lie together | they are inside | look at the samples with a weight, and clean |
| [A2](#kern-salt-a2), nothing changes | new places, new years, a new sensor | too many good samples outside | set the threshold again with recent good samples |
| [A3](#kern-salt-a3), bad is unusual | an error leads to another ordinary value | nothing at all, and this is the danger | more inputs, or compare with a prediction |
| … | an input counts too much or too little | a boundary that ignores one input | think about the scaling, as in [7.1](#kern-groups-a1) |

(kern-salt-which)=
## Which one to take

| You have | Take |
|:--|:--|
| good samples that form one round cloud | the ellipse |
| a bent band or several clouds | one-class, or the unexplained part |
| a need for "how rare is this?", and not just yes or no | a density |
| many examples of what goes wrong, and it always goes wrong in the same way | a classifier: [page 5.3](#kern-sky) |
| a good prediction of the value | the error of this prediction: [page 5.2](#kern-bars) |

**Next.** Here we looked at one sample at a time. On [page 7.3](#kern-change) we have two images of one place, and ask which *change* is unusual.

(kern-salt-reference)=
## Words and symbols

New here are:

:::{glossary}
Anomaly detection
: Find samples that don't look like the others, without examples of what is wrong.

One-class model
: A boundary around good samples in the features of a kernel. It is also called a one-class support vector machine.

False alarm
: A good sample that is flagged by mistake.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | good samples to learn from, inputs | — | — |
| $\vect{x}_n$, $\vect{x}$ | a good sample, and a new one | $\mathbb{R}^{D}$ | — (scaled) |
| $\bar{\vect{x}}$, $\mat{\Sigma}$ | mean and covariance of the good samples | $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | — |
| $d$ | distance to the mean in standard deviations | — | — |
| $\gvect{\phi}$, $\vect{w}$ | the features of the kernel, and the direction of the plane | — | — |
| $\rho$, $s_n$ | the threshold, and how far a sample is behind the plane | — | — |
| $\gvect{\alpha}$ | the weights | $\mathbb{R}^{N}$ | — |
| $\nu$ | the planned share outside | — | — |
| $f$, $p$, $\xi$ | the three scores: one-class, density, unexplained part | — | — |
| $\mat{K}$, $\vect{k}_{\vect{x}}$ | the kernel matrix, and the kernel between the samples and a new one | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\ell$, $\lambda$ | the length of the RBF, and a small number for the solve (0.01) | — | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-lost-salt/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-lost-salt).

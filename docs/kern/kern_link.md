---
title: "8.1 · Correlation → HSIC: are two variables related?"
subtitle: "Kernel tutorials · dependence"
short_title: "8.1 Are they related?"
description: "A microwave satellite looks down on the Pacific, and to both sides. At the edges of its track the sea looks up to 30 K warmer than below it. But the correlation with the angle is 0.03, because the curve goes down and then up again. HSIC is the correlation with its dot products swapped for kernels, and it finds the link from 50 looks in every test. We also see what the length of the kernel does, and a trap: neighbouring looks make you find links that aren't there."
label: "kern-link"
date: "2026-12-28"
keywords: ["kernel", "HSIC", "dependence", "independence test", "correlation", "distance correlation", "CKA", "permutation test", "microwave sounder", "ATMS", "remote sensing", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  HSIC: Hilbert–Schmidt independence criterion
  CKA: Centred kernel alignment
---

+++ {"part": "abstract"}

A satellite measures the microwaves that come from the sea and the air. It looks straight down and to both sides, up to 53° away. We ask whether what it measures depends on this angle. For one of its channels the answer is a clear yes: at both edges of the track it reads about 30 K more than in the middle. But the correlation is 0.03, because what goes down on one side goes up on the other. Correlation only needs dot products, so we swap them for kernels, and get the Hilbert–Schmidt independence criterion (HSIC). It finds this link in all tests with 50 looks, where correlation finds it in 8 %. Its number means nothing alone, so we compare it with shuffled pairs. The kernel has a length, and a bad one misses the link. And shuffling has a trap: if the looks are neighbours, the test finds links that don't exist.

+++

(kern-link-problem)=
## The problem

Are two variables related? In [part II](#kern-part-2) we predicted one from the other, and a good prediction is a kind of answer. But often we don't want to predict anything. We only want to know if there is a link, *of any kind*. In this chapter we first measure the link. On the next pages we remove it, or look for it.

### Running example: The edge of the track

The satellite NOAA-20 flies over the poles, 825 km above the ground. Its instrument ATMS measures microwaves in 22 channels. While it flies, a mirror turns, and it looks at 96 places from one side of the track to the other. In the middle it looks straight down. At the edges it looks 53° to the side, and there its view goes through much more air.

We take 12 passes over the North Pacific in March 2023, and only the looks at the sea. For each look we also have the **water vapour** in the air above, from a weather model at nearly the same time. All four pages of this chapter use these data.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Looks at the sea, in 12 passes | — | 99,922 | — |
| Angle at the satellite | $s$ | −53 to 53 | ° |
| Channel 3, at 50.3 GHz | $x$ | 210 to 270 | K |
| Water vapour in the column of air | — | 5 to 62 | mm |

::::{figure}
:label: fig-kern-link-views

:::{anywidget} figures/link.mjs
:css: figures/start.css

{
  "figure": "views",
  "alt": "Two maps of the North Pacific for one pass. Channel 3 is high along both edges of the track and low in the middle. The water vapour is high in the south and has a swirl in the north, and does not follow the track"
}
:::

One pass, on 1 March 2023. The grey areas were not seen. The weather is in both maps, but the dark edges of the track are only in the left one.
::::

Look at the left map. The edges are dark, and there is no weather that follows the track of a satellite. It is the angle. Channel 3 sees the sea and the air above it, and in microwaves the sea looks cold and the air looks warm. At the edges there is more air on the way.

:::{dropdown} Code: some looks

The figures of this page carry 1,000 looks with them, drawn from all passes.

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
page = urllib.request.urlopen(HOME + "figures/link.mjs", timeout=60).read().decode()
looks = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["looks"]


def read(text, scale, zero=0.0):
    return np.frombuffer(base64.b64decode(text), np.int16) / scale + zero


def standard(v):
    return jnp.asarray((v - v.mean()) / v.std())[:, None]


s = standard(read(looks["angle"], 1e4))
channel = {k: standard(read(v, 100, 100)) for k, v in looks["heat"].items()}
water = standard(read(looks["water"], 100))
x = channel["3"]
print(x.shape, "correlation", round(float((x * s).mean()), 3))
# (1000, 1) correlation 0.01
```
:::

(kern-link-idea)=
## The idea

**ELI5: seats at a dinner.** You want to know if friends sit together. You don't need to know what friendship is. Make a list of all pairs of guests, and write down two things for each pair: how much they like each other, and how near they sit. If the pairs that like each other are also the pairs that sit near, there is a link. It doesn't matter if a group of friends sits on the left, on the right or at both ends.

Correlation doesn't compare pairs of guests. It asks: "Do you move to the right when you are friendlier?" The answer can be no, and friends still sit together.

:::{prf:algorithm} Is there a link?
**Input:** pairs $(x_n, s_n)$, and a kernel for each variable.

1. Write down how similar all pairs of samples are in $x$: the table $\mat{K}_x$. Do the same for $s$: $\mat{K}_s$.
2. Centre both tables, so that each row and each column has the mean zero.
3. Multiply them entry by entry, and take the mean. This is HSIC.
4. Shuffle $s$ many times, and do step 3 again each time.

**Output:** the share of the shuffles that give at least as much as the real pairs. If it is small, there is a link.
:::

(kern-link-model)=
## What we assume

:::{prf:assumption} Independent samples
:label: kern-link-a1
:enumerator: A1

The samples are drawn independently of each other. Only then can we shuffle them.
:::

:::{aside}
**A1 is the dangerous one.** Looks next to each other see the same weather. See [the trap](#kern-link-trap).
:::

:::{prf:assumption} The kernels can see the link
:label: kern-link-a2
:enumerator: A2

Their lengths fit the size of the pattern that links the two.
:::

(kern-link-step-1)=
### Step 1: Why correlation says no

::::{figure}
:label: fig-kern-link-curve

:::{anywidget} figures/link.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "Channel 3 against the angle. The points form a valley: about 256 kelvin at both edges and 226 in the middle. The correlation is 0.03. Other channels have weaker valleys or hills, and the water vapour has none"
}
:::

1,000 looks, and the mean of all looks at each angle.
::::

Take both variables with mean zero and standard deviation one. The correlation is then the mean of their product:

$$
r = \frac{1}{N} \sum_{n=1}^{N} x_n s_n
$$ (kern-link-eq-correlation)

On the right, high values of $x$ meet positive angles, and the products are positive. On the left they meet negative angles, and the products are negative. They cancel, and $r$ is 0.03. **Correlation answers another question than ours.** It asks if there is a straight line, and here is none.

Click through the channels. Channel 18 has a hill and not a valley: it only sees the air higher up, and a slanted view ends higher, where it is colder. Channel 10 hardly depends on the angle. And the water vapour doesn't either, of course: the weather doesn't know where the satellite is.

(kern-link-step-2)=
### Step 2: Write it with dot products

The square of the correlation can be written as a sum over *pairs of samples*:

$$
r^2 = \Big( \frac{1}{N} \sum_n x_n s_n \Big)^2 = \frac{1}{N^2} \sum_{n, m} (x_n x_m) \, (s_n s_m)
$$ (kern-link-eq-pairs)

The first bracket says how similar samples $n$ and $m$ are in $x$, with the plainest measure there is: the product. The second one says the same for $s$. And as before in this series, only products of samples appear. So we can put any kernel in their place [@gretton2005hsic]:

$$
\mathrm{HSIC}(x, s) = \frac{1}{N^2} \sum_{n, m} \tilde{K}_x[n, m] \, \tilde{K}_s[n, m] = \frac{1}{N^2} \operatorname{tr}\big( \mat{K}_x \mat{H} \mat{K}_s \mat{H} \big)
$$ (kern-link-eq-hsic)

The tilde says that the table is centred, $\tilde{\mat{K}} = \mat{H} \mat{K} \mat{H}$ with $\mat{H} = \mat{I} - \tfrac{1}{N} \vect{1} \vect{1}^\top$. For products this is the same as taking the mean out of $x$ and $s$. For another kernel we have to do it with the table, as in kernel PCA on [page 6.1](#kern-bend). Without it, the sum is large even if there is no link, because all entries of an RBF are positive.

::::{figure}
:label: fig-kern-link-tables

:::{anywidget} figures/link.mjs
:css: figures/start.css

{
  "figure": "tables",
  "alt": "Three square tables for 60 looks, sorted by angle: the centred kernel of the channel, the one of the angle, and their product. For channel 3 the product is mostly positive, and for shuffled pairs positive and negative cancel"
}
:::

60 looks, sorted by their angle from one edge to the other. Orange pairs are more similar than usual, blue ones less.
::::

Each cell is one pair of looks. In the middle table, two looks are orange if their angles are similar. In the left one, they are orange if they have a similar temperature. Look at its corners: the two edges of the track are similar in temperature. Where both tables have the same colour, the product is orange. Then press *Shuffled pairs*, and the left table loses its order.

**What does zero mean?** With an RBF for both variables and endless samples, HSIC is zero *only if* $x$ and $s$ are independent. No link can hide. With the product kernel this isn't true, as we have just seen.

(kern-link-step-3)=
### Step 3: How large is large?

HSIC for channel 3 is 0.016. Is this much? The number alone doesn't tell you. There are two ways to make it readable.

**Scale it.** Divide by the largest value that it could have, as for the correlation:

$$
\mathrm{CKA}(x, s) = \frac{\mathrm{HSIC}(x, s)}{\sqrt{\mathrm{HSIC}(x, x) \, \mathrm{HSIC}(s, s)}}
$$ (kern-link-eq-cka)

This is the {term}`centred kernel alignment` [@kornblith2019cka], a number between 0 and 1. For the product kernel it is just $r^2$.

**Shuffle it.** With a finite number of samples, HSIC is never exactly zero. So shuffle $s$ a few hundred times. This cuts every link, and shows what chance alone gives. If only 5 % of the shuffles or fewer reach the real value, we say that there is a link. This is a {term}`permutation test`. You know the trick from [page 7.3](#kern-change-step-5), where shuffled pairs stood for "no link" too.

| 2,000 looks | Correlation | CKA, RBF | CKA, shuffled pairs |
|:--|--:|--:|--:|
| Channel 3, 50.3 GHz | 0.03 | **0.178** | 0.001 |
| Channel 1, 23.8 GHz | −0.01 | **0.072** | 0.001 |
| Channel 16, 88.2 GHz | −0.01 | **0.055** | 0.000 |
| Channel 18, 183 ± 7 GHz | −0.05 | **0.021** | 0.000 |
| Channel 10, 57.3 GHz | 0.03 | 0.006 | 0.002 |
| Water vapour | −0.04 | 0.003 | 0.001 |

:::{dropdown} Code: HSIC in one line, from kernellib, and the test

```python
k = kl.RBF(lengthscale=1.0)
N = len(x)
H = jnp.eye(N) - 1 / N
by_hand = ((H @ k(x, x) @ H) * (H @ k(s, s) @ H)).mean()
print(f"{by_hand:.5f} {kl.hsic(k, k, x, s):.5f}")
# 0.01642 0.01642

for name, v in (channel | {"water": water}).items():
    print(name, f"{kl.cka(k, k, v, s):.3f}")
# 1 0.076
# 3 0.177
# 10 0.006
# 16 0.058
# 18 0.016
# water 0.003

# the test, with only 100 looks
few = slice(None, None, 10)
for name, kernel in (("correlation", kl.Linear()), ("RBF", k)):
    link = lambda a, b, kernel=kernel: kl.hsic(kernel, kernel, a, b)
    test = kl.permutation_test(link, x[few], s[few], key=jax.random.key(0))
    print(name, f"p = {test.p_value:.3f}")
# correlation p = 0.481
# RBF p = 0.002
```
:::

(kern-link-step-4)=
### Step 4: Which kernel sees what?

We now test again and again, each time with a few new looks, and count how often the link is found.

::::{figure}
:label: fig-kern-link-tests

:::{anywidget} figures/link.mjs
:css: figures/start.css

{
  "figure": "tests",
  "alt": "The share of tests that find the link, against the number of looks, for five kernels. For channel 3 the RBF of length 1 reaches 100 percent with 50 looks, distance correlation 92, and the correlation stays below 15 percent up to 200 looks"
}
:::

100 tests for each point, and 200 shuffles in each test.
::::

- **The product kernel** (correlation) finds nearly nothing, up to our 200 looks.
- **An RBF of length 1**, which is one standard deviation, is best here, about level with 0.3. For channel 3 it needs 50 looks.
- **A long RBF** of length 3 needs many more looks. Over a distance much shorter than its length, an RBF is nearly a parabola, and then it sees mostly the straight part of a link.
- **A short RBF** of length 0.1 needs more too. Hardly any two looks are similar at all, so there is little to compare.

There is also a kernel without a length: $k(a, b) = \tfrac{1}{2} (|a| + |b| - |a - b|)$. With it, CKA is the squared {term}`distance correlation` [@sejdinovic2013equivalence], which many people know from statistics. It is a good first choice, and a little weaker than the best RBF here.

And if you choose the length by looking at the test, you find links by chance. Take the standard deviation or the typical distance, or choose the length on other samples.

(kern-link-test)=
## Does it work?

Two checks. Does it find a link that is there? With 100 looks, it finds channel 3 in 100 % of the tests and channel 16 in 85 %. The weak link of channel 18 is mostly missed: we find it in 26 %, and with 200 looks in 50 %.

And does it stay quiet if there is none? Press *Channel 3, shuffled* in the figure. We asked for 5 % false alarms, and the RBF of length 1 gives between 4 and 8 %, which fits, since we only did 100 tests for each point.

(kern-link-trap)=
### The trap: neighbours

Now ask if the **water vapour** is linked to the angle. It can't be. But take 200 looks from *one* pass, and the test says yes in **9 of 12** passes. With 200 looks from all the passes together, it still says yes in 5 of 40 draws, where we expect 2.

What went wrong? In one pass, there is one weather system on the left and another one on the right. So on this day, angle and water vapour *are* linked, by chance. The 200 looks aren't 200 independent samples of the weather. They are worth far fewer. But when we shuffle, we treat them as 200, and so the shuffled pairs vary much too little. This breaks [A1](#kern-link-a1).

**This is the most common mistake with such tests on maps and time series.** And spreading the looks over 12 passes doesn't cure it, it only hides it: with 1,000 looks from the same 12 passes, the test says yes in 8 of 40 draws. What helps is more *passes*, with few looks from each. Or shuffle whole blocks and not single samples, so that the neighbours stay together. [Page 10.4](#kern-ch10) comes back to this.

(kern-link-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Two tables, centred | $4 N^2$ | $16 N^2$ bytes |
| Each shuffle | $N^2$ | $8 N^2$ bytes |
| With $R$ features in place of a table | $N R^2$ | $16 N R$ bytes |

**Numbers check.** 2,000 looks need $16 \times 2{,}000^2 = 64$ MB ✓. All 99,922 would need 160 GB. But we have seen that 200 are enough for a strong link. If you need more, take a feature map (`approx=` in `kl.hsic`), as on [page 4.2](#kern-routes).

All tests for this page together, 1,600 of them with six kernels each, took about a minute.

(kern-link-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-link-a1), independent samples | maps, time series, passes | links everywhere | more passes or years and fewer samples from each, or shuffle blocks |
| [A2](#kern-link-a2), the length fits | a fine wiggle and a long kernel | no link, though there is one | try distance correlation next to it, and other samples |
| … | many variables at once | the test gets weak, since no two samples are similar | fewer variables, or more samples |

(kern-link-which)=
## Which one to take

| You want | Take |
|:--|:--|
| to know if there is a straight link | the correlation |
| any link, without choosing a length | distance correlation |
| any link, and you know its size | HSIC with an RBF of this length |
| a number to compare | CKA |
| a yes or no | a permutation test |
| to know *what* the link looks like | a plot, or a prediction ([chapter 5](#kern-ch5)) |

HSIC doesn't say what causes what. And a link between two variables can come from a third one.

**Next.** We predict the water vapour from the channels, and the angle leaks into the map. On [page 8.2](#kern-forget) we take HSIC, put it into the regression, and forbid it.

(kern-link-reference)=
## Words and symbols

New here are:

:::{glossary}
HSIC
: Hilbert–Schmidt independence criterion: the mean product of two centred kernel tables. With RBF kernels it is zero only if the two variables are independent.

Centred kernel alignment
: HSIC, scaled to lie between 0 and 1. Short: CKA.

Permutation test
: Compare a number with what it is after the pairs are shuffled, many times.

Distance correlation
: A measure of dependence from the distances between samples. Its square is CKA with a special kernel that has no length.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | looks | — | — |
| $x_n$, $s_n$ | a channel, and the angle | scalar | — (standardised) |
| $r$ | the correlation | scalar | — |
| $\mat{K}_x$, $\mat{K}_s$ | the kernel between all pairs of looks | $\mathbb{R}^{N \times N}$ | — |
| $\tilde{\mat{K}}$, $\mat{H}$ | a centred table, and what centres it | $\mathbb{R}^{N \times N}$ | — |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-edge-of-track/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-edge-of-track).

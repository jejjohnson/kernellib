---
title: "8.3 · Kernel PCA → steered kernel PCA: hide it, or seek it"
subtitle: "Kernel tutorials · dependence"
short_title: "8.3 Steer the components"
description: "Kernel PCA turns 22 microwave channels into three numbers. The first one is a picture of the satellite's viewing angle, and says nothing about the water vapour. We add HSIC to the eigenproblem, times one number. If it is negative, the components hide the angle: a regression finds 11 % of it and not 66 %, and as much water vapour as before. If it is positive, they seek something: one component then holds 66 % of the water vapour. But with only four channels, the angle is hidden from a line and not from a kernel."
label: "kern-steer"
date: "2026-12-28"
keywords: ["kernel", "kernel PCA", "HSIC", "supervised PCA", "fair representation", "dependence", "water vapour", "microwave sounder", "ATMS", "remote sensing", "kernellib"]
abbreviations:
  RBF: Radial basis function, the bell-shaped kernel
  HSIC: Hilbert–Schmidt independence criterion
  PCA: Principal component analysis
---

+++ {"part": "abstract"}

We want to describe 22 microwave channels with a few numbers. Kernel PCA takes the directions with the most variance, and here the largest one is a nuisance: the first component shows the angle of the satellite. We steer it. We add HSIC to what kernel PCA makes large, times one number $\gamma$. With $\gamma < 0$ the components avoid the angle, and with $\gamma > 0$ they look for something that we name, like the water vapour. It is still one eigenproblem. Hiding the angle works: a kernel regression finds 66 % of it in three plain components, and 11 % in the steered ones. The water vapour is still in them. Seeking pays off if we keep very few components. And there is a limit: the method hides averages, so with only four channels a line can't find the angle any more, but a kernel can.

+++

(kern-steer-problem)=
## The problem

On [page 8.2](#kern-forget) we knew what we wanted to predict. Often we don't. We want one short description of the data, and later many people use it for many things: a map of clouds, a search for similar days, a regression. If we clean the *description*, then all that comes after it is clean.

Or the other way round: we have a target, and we want to *see* it. Then the two axes of our plot should say something about it.

### Running example: 22 channels, three numbers

The satellite and its looks are those of [page 8.1](#kern-link-problem). Now we take all 22 channels, and make three numbers of them. We learn from 1,000 looks from the first six passes, and test on 2,000 from the last six. We repeat it for five draws.

| Quantity | Symbol | Value |
|:--|:--|--:|
| Channels, standardised | $\vect{x}$ | 22 numbers |
| Components | $\vect{z}$ | 3 numbers |
| The variable that we name: the angle, or the water vapour | $t$ | 1 number |
| Looks to learn from | $N$ | 1,000 |

::::{figure}
:label: fig-kern-steer-parts

:::{anywidget} figures/steer.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "Two maps of one pass over the North Pacific. Plain: component 1 is high along both edges of the track and low in the middle, and component 2 shows the weather. With the angle hidden, both components show the weather and no stripes follow the track"
}
:::

The first two components of a pass that we did not learn from. *Hide* is $\gamma = -100$, and *seek* is $\gamma = 100$.
::::

Look at component 1 of plain kernel PCA. It is the satellite, not the sea: orange at both edges, blue in the middle. Then press *Hide the angle*. Now both maps show the weather.

:::{dropdown} Code: some looks, and plain kernel PCA

The figures carry 800 looks with them: 400 to learn from, and 400 from later days.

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
page = urllib.request.urlopen(HOME + "figures/steer.mjs", timeout=60).read().decode()
looks = json.loads(re.search(r"JSON\.parse\(`(.*?)`\)", page, re.S)[1])["looks"]
numbers = lambda text: np.frombuffer(base64.b64decode(text), "<i2") / 100

heat = np.stack([100 + numbers(v) for v in looks["heat"]], axis=1)  # (800, 22), K
water, angle = numbers(looks["water"]), numbers(looks["angle"]) / 100
X = jnp.asarray((heat - heat[:400].mean(0)) / heat[:400].std(0))
s = jnp.asarray((angle - angle.mean()) / angle.std())[:, None]


def found(fitted, truth):
    """The share of the variance of the later looks that a kernel ridge with fixed settings finds."""
    Z, Znew = fitted.transform(X[:400]), fitted.transform(X[400:])
    middle, spread, mean = Z.mean(0), Z.std(0), truth[:400].mean()
    model = kl.KRR(kl.RBF(lengthscale=1.0), regularization=0.1 / 400)
    model = model.fit((Z - middle) / spread, jnp.asarray(truth[:400] - mean))
    guess = mean + model.predict((Znew - middle) / spread)
    return float(1 - ((guess - truth[400:]) ** 2).mean() / truth[400:].var())


kernel = kl.RBF(lengthscale=1.5 * np.sqrt(22))
plain = kl.KernelPCA(kernel, n_components=3).fit(X[:400])
say = lambda name, fitted: print(
    f"{name}: angle {found(fitted, abs(angle)):.2f}, water {found(fitted, water):.2f}"
)
say("plain", plain)
# plain: angle 0.61, water 0.78
```
:::

(kern-steer-idea)=
## The idea

**ELI5: the photographer.** You want to photograph a statue, and you walk around it to find the best view. "Best" is the view where you see the most. But from there, a lamp post is in the picture too. So you change the rule: the most statue, *minus* a fine for each lamp post. Now you stop at another place. And if you love lamp posts, you turn the minus into a plus.

:::{prf:algorithm} Steered kernel PCA
**Input:** samples $\vect{x}_n$, the variable that we name $t_n$, and the steering $\gamma$.

1. Write down the table $\mat{K}$ of the samples and $\mat{K}_t$ of the variable, and centre both.
2. Do plain kernel PCA, and keep *all* its components.
3. Among their mixtures, find those where the variance plus $\gamma$ times HSIC is largest. This is one small eigenproblem.
4. Keep the first few.

**Output:** a function that turns a new $\vect{x}$ into its components. It doesn't need $t$.
:::

(kern-steer-model)=
## What we assume

:::{prf:assumption} There is something else to show
:label: kern-steer-a1
:enumerator: A1

The data have enough directions that don't know the variable. With 22 channels there are many, with four channels few.
:::

:::{prf:assumption} Averages are enough
:label: kern-steer-a2
:enumerator: A2

As on [page 8.2](#kern-forget-a1): the kernel on the components is a product. So we hide the *mean* of the components at each angle, and nothing else.
:::

(kern-steer-step-1)=
### Step 1: Variance, plus a link

Kernel PCA ([page 6.1](#kern-bend)) takes components $\mat{Z} = \tilde{\mat{K}} \mat{A}$ with the largest variance. Here $\tilde{\mat{K}}$ is the centred table and $\mat{A}$ holds the weights. We add the link with $t$, with a product as the kernel on the components:

$$
\max_{\mat{A}} \; \underbrace{\frac{1}{N} \operatorname{tr}\big( \mat{Z}^\top \mat{Z} \big)}_{\text{variance}} + \gamma \, \underbrace{\operatorname{tr}\big( \mat{Z}^\top \mat{M} \mat{Z} \big)}_{\mathrm{HSIC}(\mat{Z}, \, t)}, \qquad \mat{M} = \frac{1}{N^2} \mat{H} \mat{K}_t \mat{H}
$$ (kern-steer-eq-goal)

The directions must have length one and stand at right angles, $\mat{A}^\top \tilde{\mat{K}} \mat{A} = \mat{I}$, as in kernel PCA. The matrix $\mat{M}$ is the penalty of [page 8.2](#kern-forget-step-1). Only the sign is new:

- $\gamma < 0$ hides $t$. This is *fair* kernel PCA [@perezsuay2017fair].
- $\gamma = 0$ is plain kernel PCA.
- $\gamma > 0$ seeks $t$. For a very large $\gamma$ only the link counts, and this is *supervised* PCA [@barshan2011spca].

(kern-steer-step-2)=
### Step 2: Still one eigenproblem

Take the eigenvectors of the table, $\tilde{\mat{K}} = \mat{U} \mat{\Lambda} \mat{U}^\top$. The plain components are the columns of $\mat{R} = \mat{U} \mat{\Lambda}^{1/2}$. Every other choice is a rotation of them, $\mat{Z} = \mat{R} \mat{B}$ with $\mat{B}^\top \mat{B} = \mat{I}$. Put it into [](#kern-steer-eq-goal):

$$
\max_{\mat{B}} \; \operatorname{tr}\big( \mat{B}^\top \mat{C} \mat{B} \big), \qquad \mat{C} = \tfrac{1}{N} \mat{\Lambda} + \gamma \, \mat{R}^\top \mat{M} \mat{R}
$$ (kern-steer-eq-solve)

This is the problem of plain PCA with another matrix. **The answer is the top eigenvectors of $\mat{C}$.** There are no steps and no starting point, and we always find the best one.

:::{dropdown} Code: steering by hand, and with kernellib

```python
N = 400
H = jnp.eye(N) - 1 / N
K = H @ kernel(X[:N], X[:N]) @ H
M = H @ kl.RBF(lengthscale=0.5)(s[:N], s[:N]) @ H / N**2

size, U = jnp.linalg.eigh(K)
good = size > 1e-6 * size.max()
R = U[:, good] * jnp.sqrt(size[good])
C = R.T @ R / N - 100.0 * R.T @ M @ R
by_hand = R @ jnp.linalg.eigh(C)[1][:, ::-1][:, :3]

hide = kl.KernelPCA(
    kernel,
    n_components=3,
    target_weight=-100.0,
    target_kernel=kl.RBF(lengthscale=0.5),
).fit(X[:N], target=s[:N])
# a component has no sign of its own
gap = jnp.abs(jnp.abs(by_hand) - jnp.abs(hide.embedding)).max()
print("largest difference", f"{gap:.0e}")
# largest difference 9e-07
say("hide the angle", hide)
# hide the angle: angle -0.02, water 0.77
```
:::

::::{figure}
:label: fig-kern-steer-dots

:::{anywidget} figures/steer.mjs
:css: figures/start.css

{
  "figure": "dots",
  "alt": "Component 2 against component 1 for 1,000 looks. Plain: the colour of the angle runs from left to right, from straight down to the edge of the track. With the angle hidden, the colours are mixed"
}
:::

1,000 looks from later days. First colour them by their angle, then by their water vapour.
::::

(kern-steer-step-3)=
### Step 3: Turn the dial

How do we know that the angle is hidden? We try to find it again. We train a regression that gets the three components and has to say how far from the middle the look was. For kernel ridge we choose the length and the ridge anew each time, on two passes that it has not seen: a badly tuned one would find less, and we would be too happy.

::::{figure}
:label: fig-kern-steer-dial

:::{anywidget} figures/steer.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "Share of the variance that a regression finds, against the steering from minus 1000 to 1000. With 22 channels, the angle drops from 73 to 7 percent between minus 3 and minus 10, and the water vapour stays near 75, but falls to 36 when we seek the angle. With four channels, a line finds nothing of the angle at minus 100, but kernel ridge still finds 63 percent"
}
:::

The share of the variance on later days, the mean of five draws. The regression is a line or a kernel ridge.
::::

- **With 22 channels it is a switch, more than a dial.** From $\gamma = -3$ to $-10$ what a line finds of the angle falls from 73 to 7 %, and for kernel ridge from 65 to 17 %. The components compete: the one with the angle has the most variance, and up to a certain fine it still wins. Then another one takes its place.
- **The water vapour stays**: 76 % without steering, 75 % at $-100$. We only lose variance. The three components have 40 % less of it.
- **Seeking the angle** finds hardly more of it (75 % at 100), since the first component is the angle already. But the water vapour pays: it falls to 59 %, and to 36 % at 1,000.

(kern-steer-step-4)=
### Step 4: Now seek something

::::{figure}
:label: fig-kern-steer-seek

:::{anywidget} figures/steer.mjs
:css: figures/start.css

{
  "figure": "seek",
  "alt": "Share of the water vapour found by a line against the number of components. Plain: 0 with one component, 44 percent with two and 76 with three. Seeking the water vapour with 100: 66, 69 and 77"
}
:::

We name the water vapour and not the angle. Means of five draws, on later days.
::::

With **one** component, plain kernel PCA finds nothing of the water vapour, since this component is the angle. Steered with $\gamma = 100$, one component has 66 %. With two it is 44 against 69 %. With three, both have the same (76 and 77 %): the water vapour is in the largest three anyway.

**So seeking helps if you keep very few components**, for a plot with two axes for example. And if you *only* want the water vapour, take a regression. Here you get a picture.

(kern-steer-checks)=
## Does it work?

| Three components, later days, mean of five draws | Angle, line | Angle, kernel ridge | Water vapour, line |
|:--|--:|--:|--:|
| 22 channels, plain | 73 % | 66 % | 76 % |
| **22 channels, hide the angle** ($-100$) | **0 %** | **11 %** | **75 %** |
| 4 channels, plain | 59 % | 59 % | 82 % |
| 4 channels, hide the angle ($-100$) | 0 % | **63 %** | 85 % |

Look at the last row. With the four channels of [page 8.2](#kern-forget-problem), a line finds nothing, but kernel ridge finds as much as before. The angle isn't in the *mean* of the components any more, but in their shape: which *combinations* of values are possible changes with the angle. This breaks [A2](#kern-steer-a2).

:::{important} A line that finds nothing proves nothing
Always look for the hidden variable with a method that is stronger than the one that hid it. Here we hid averages, so test with a kernel ridge.
:::

With 22 channels, there is so much else to show that the three best clean directions hardly know the angle. Hardly, and not "not at all": 11 % are still there. With four channels there is little else ([A1](#kern-steer-a1)).

(kern-steer-cost)=
## What it costs

| Step | Work | Memory |
|:--|:--|:--|
| Two tables, from $D$ channels | $2 D N^2$ | $16 N^2$ bytes |
| Eigenvectors of $\tilde{\mat{K}}$ | about $10 N^3$ | $8 N^2$ bytes |
| $\mat{C}$ and its eigenvectors, with $R$ plain components | $2 N^2 R + 10 R^3$ | $8 R^2$ bytes |

**Numbers check.** 1,000 looks: about $10^{10}$ operations ✓, a fraction of a second. Steering costs one more, smaller eigenproblem. With many samples, take a feature map (`approx=`), as on [page 4.2](#kern-routes).

All numbers of this page together, 170 fits with their tests, took 34 seconds.

(kern-steer-breaks)=
## When it breaks

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#kern-steer-a1), something else to show | few inputs, and all know $t$ | the hidden variable comes back | more inputs |
| [A2](#kern-steer-a2), averages are enough | a strong method comes after you | a line finds nothing, a kernel finds it | a curved kernel and training, [page 8.4](#kern-train) |
| … | what you want goes together with $t$ | it is hidden too | as in [the trap](#kern-forget-trap) of page 8.2: more passes |

(kern-steer-which)=
## Which one to take

| You want | Take |
|:--|:--|
| the most variance, whatever it is | plain kernel PCA |
| a description without a nuisance that you can name | $\gamma < 0$, and test it with a kernel |
| a picture that shows your target | $\gamma > 0$, with one or two components |
| the target itself | a regression ([chapter 5](#kern-ch5)) |
| pairs of patterns in two fields | kernel CCA ([page 6.2](#kern-pair)) |

**How to choose $\gamma$.** Try −1, −10, −100, and so on, and on held-out looks stop where a tuned kernel ridge doesn't find less any more.

**Next.** On these two pages we were lucky that one solve gives the answer, and the price was that only averages are hidden. On [page 8.4](#kern-train) we put HSIC and CKA into the training of a network, where any kernel works.

(kern-steer-reference)=
## Words and symbols

New here is:

:::{glossary}
Steered kernel PCA
: Kernel PCA with one more term, which makes the components depend more, or less, on a given variable.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{x}_n$ | the channels of a look | $\mathbb{R}^{22}$ |
| $t_n$ | the variable that we name | scalar |
| $\gamma$ | the steering | scalar |
| $\tilde{\mat{K}}$, $\mat{K}_t$ | the centred table of the looks, and the table of $t$ | $\mathbb{R}^{N \times N}$ |
| $\mat{U}$, $\mat{\Lambda}$ | eigenvectors and eigenvalues of $\tilde{\mat{K}}$ | $\mathbb{R}^{N \times R}$, $\mathbb{R}^{R \times R}$ |
| $\mat{R}$ | all plain components | $\mathbb{R}^{N \times R}$ |
| $\mat{Z}$, $\mat{B}$ | the steered components, and the rotation | $\mathbb{R}^{N \times 3}$, $\mathbb{R}^{R \times 3}$ |
| $\mat{C}$ | the matrix of the eigenproblem | $\mathbb{R}^{R \times R}$ |
:::

The numbers, the checks and the drawing code are in GeoBench, in [`reports/kern-edge-of-track/`](https://github.com/jejjohnson/geobench/tree/main/reports/kern-edge-of-track).
